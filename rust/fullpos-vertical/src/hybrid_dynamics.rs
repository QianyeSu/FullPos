//! Pure-Rust ECMWF OpenIFS CY49R1 `arpifs/adiab` hybrid-level column dynamics
//! and vertical tracer diagnostics:
//! - `GPHPRE` extended derivatives (`rpre`, `rpp`, `ndlnpr = 0 | 1 | 2`)
//! - `GPGRXYB` horizontal gradients of `alpha` and `delta`
//! - `GPGRGEO` hydrostatic geopotential gradients + fused `diagnose_geopotential_gradient_batch`
//! - `GPGRP` cancellation-free terrain-following pressure gradient force + fused
//!   `diagnose_pressure_gradient_force_batch`
//! - `GPCTY` continuity vertical velocities (`evel`, `vvel`, `omega`, `psdiv`, `psdvbc`,
//!   `divdp`, `dps_dt`)
//! - `GPPWC` cumulative column water vapor / tracer mass
//! - `GPTCO3` total column ozone / tracer mass
//! - [`StreamingColumnTracerAccumulator`] for bounded `O(ncol)` out-of-core `GPPWC`/`GPTCO3`
//!
//! Reference upstream routines (CY49R1):
//! - `extern/fullpos/upstream/arpifs/adiab/gphpre.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpgrxyb.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpgrgeo.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpgrp.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpcty.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gppwc.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gptco3.F90`

use fullpos_core::constants::{RCVD, RD, RHYDR0};
use fullpos_core::streaming::{
    ensure_not_consumed, eval_thin_alph_over_eps, reset_vec_with, take_or_clone_vec,
    StreamingAccumulator, StreamingMemoryEstimate, STREAM_TILE_COLS,
};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::constants::{
    use_default_thermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::hydrostatic::{build_vdelb_vc, gphpre_with_laprxpk, validate_hybrid_ab};
use crate::pp_chain::should_parallelize;
use crate::stream_state::validate_hybrid_monotonicity_range;

#[cfg(test)]
#[path = "hybrid_dynamics_tests.rs"]
mod hybrid_dynamics_tests;

macro_rules! check_dims {
    ($expected:expr, $($s:expr),+ $(,)?) => {
        check_all_len($expected, &[$( (stringify!($s), $s.len()) ),+])?
    };
}

macro_rules! check_batch {
    ($expected:expr, $($s:expr),+ $(,)?) => {
        check_batch_finite($expected, &[$( (stringify!($s), $s) ),+])?
    };
}

macro_rules! with_thermo {
    ($constants:expr, $tc:ident => $body:expr) => {{
        $constants.validate()?;
        if use_default_thermo(Some($constants)) {
            let $tc = DefaultThermo;
            $body
        } else {
            let $tc = $constants.into_effective_custom()?;
            $body
        }
    }};
}

const DEFAULT_RCVD_OVER_RD: f64 = RCVD / RD;

/// Runtime configuration for CY49R1 hybrid vertical coordinate discretization (`YDCVER` / `TOPPRES`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HybridDynamicsConstants {
    /// Optional top-pressure threshold override (`TOPPRES`) \[Pa\].
    ///
    /// When `None`, resolves to `fullpos_core::runtime_config::top_pressure_pa()`.
    pub top_pressure_pa: Option<f64>,
    /// Log-pressure vertical discretization (`YDCVER%NDLNPR`):
    /// - `0` (default): hydrostatic `ln(p_{k+1/2} / p_{k-1/2})`
    /// - `1`: non-hydrostatic `(p_{k+1/2} - p_{k-1/2}) / sqrt(p_{k+1/2} * p_{k-1/2})`
    ///   with top `lnpr[0] = 2 + c_vd / R_d` when `p_{1/2} <= TOPPRES`
    /// - `2`: NHQE variant with top `lnpr[0] = 1 + lnpr[1] * (dp[0] / dp[1]) * sqrt(p_{5/2} / p_{3/2})`
    pub ndlnpr: u8,
}

impl HybridDynamicsConstants {
    /// Validate that `top_pressure_pa` (if provided) is finite and strictly positive,
    /// and that `ndlnpr` is `0`, `1`, or `2`.
    pub fn validate(&self) -> Result<()> {
        if let Some(p_top) = self.top_pressure_pa {
            if !p_top.is_finite() || p_top <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "HybridDynamicsConstants.top_pressure_pa must be finite and positive, got {p_top}"
                )));
            }
        }
        if !matches!(self.ndlnpr, 0 | 1 | 2) {
            return Err(FullposError::InvalidArgument(format!(
                "HybridDynamicsConstants.ndlnpr must be 0, 1, or 2, got {}",
                self.ndlnpr
            )));
        }
        Ok(())
    }

    /// Resolve effective top-pressure threshold \[Pa\] after validation.
    #[inline]
    pub fn effective_top_pressure(&self) -> Result<f64> {
        self.validate()?;
        let p_top = self
            .top_pressure_pa
            .unwrap_or_else(fullpos_core::runtime_config::top_pressure_pa);
        if !p_top.is_finite() || p_top <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "effective top_pressure_pa must be finite and positive, got {p_top}"
            )));
        }
        Ok(p_top)
    }

    #[inline]
    fn resolve_top_pressure_with_thermo(&self, constants: &ThermodynamicConstants) -> Result<f64> {
        self.validate()?;
        constants.validate()?;
        let p_top = match self.top_pressure_pa {
            Some(p) => p,
            None => constants.effective_top_pressure(),
        };
        if !p_top.is_finite() || p_top <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "effective top_pressure_pa must be finite and positive, got {p_top}"
            )));
        }
        Ok(p_top)
    }
}

/// Extended half/full pressures and `XYB` factors including `rpre` and `rpp` from CY49R1 `GPHPRE`.
#[derive(Debug, Clone, PartialEq)]
pub struct GphpreExtended {
    pub ncol: usize,
    pub nlev: usize,
    pub presh: Vec<f64>,
    pub presf: Vec<f64>,
    pub delp: Vec<f64>,
    pub rdelp: Vec<f64>,
    pub lnpr: Vec<f64>,
    pub alph: Vec<f64>,
    pub rtgr: Vec<f64>,
    pub rpre: Vec<f64>,
    pub rpp: Vec<f64>,
}

impl GphpreExtended {
    fn zeros(ncol: usize, nlev: usize) -> Self {
        let total_f = ncol * nlev;
        Self {
            ncol,
            nlev,
            presh: vec![0.0; ncol * (nlev + 1)],
            presf: vec![0.0; total_f],
            delp: vec![0.0; total_f],
            rdelp: vec![0.0; total_f],
            lnpr: vec![0.0; total_f],
            alph: vec![0.0; total_f],
            rtgr: vec![0.0; total_f],
            rpre: vec![0.0; total_f],
            rpp: vec![0.0; total_f],
        }
    }
}

/// Output of CY49R1 `GPGRXYB` horizontal derivatives of `alpha` and `delta`.
#[derive(Debug, Clone, PartialEq)]
pub struct GpgrxybResult<T: FullposFloat> {
    pub ncol: usize,
    pub nlev: usize,
    pub coefd: Vec<T>,
    pub lnprl_der: Vec<T>,
    pub lnprm_der: Vec<T>,
    pub coefa: Vec<T>,
    pub coefapl: Vec<T>,
    pub alphl_der: Vec<T>,
    pub alphm_der: Vec<T>,
    pub alphpll_der: Vec<T>,
    pub alphplm_der: Vec<T>,
}

/// Output of CY49R1 `GPGRGEO` half- and full-level geopotential horizontal gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct GeopotentialGradientResult<T: FullposFloat> {
    pub ncol: usize,
    pub nlev: usize,
    pub phihl: Vec<T>,
    pub phihm: Vec<T>,
    pub phifl: Vec<T>,
    pub phifm: Vec<T>,
}

/// Output of CY49R1 `GPGRP` terrain-following pressure gradient force at full levels.
#[derive(Debug, Clone, PartialEq)]
pub struct PressureGradientForceResult<T: FullposFloat> {
    pub ncol: usize,
    pub nlev: usize,
    pub psgrtl: Vec<T>,
    pub psgrtm: Vec<T>,
}

/// Fused output of `diagnose_pressure_gradient_force_batch`: both `GPGRP` and `GPGRGEO` fields.
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosedPressureGradientForce<T: FullposFloat> {
    pub ncol: usize,
    pub nlev: usize,
    pub psgrtl: Vec<T>,
    pub psgrtm: Vec<T>,
    pub phifl: Vec<T>,
    pub phifm: Vec<T>,
    pub phihl: Vec<T>,
    pub phihm: Vec<T>,
}

/// Output of CY49R1 `GPCTY` continuity vertical velocities and mass convergence.
#[derive(Debug, Clone, PartialEq)]
pub struct GpctyResult<T: FullposFloat> {
    pub ncol: usize,
    pub nlev: usize,
    pub evel: Vec<T>,
    pub vvel: Vec<T>,
    pub omega: Vec<T>,
    pub psdiv: Vec<T>,
    pub psdvbc: Vec<T>,
    pub divdp: Vec<T>,
    pub dps_dt: Vec<T>,
}

// ---------------------------------------------------------------------------
// Validation & Parallel Tile Helpers
// ---------------------------------------------------------------------------

#[inline]
fn validate_positive_dims(ncol: usize, nlev: usize, op: &str) -> Result<usize> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{op} requires ncol >= 1 and nlev >= 1, got ({ncol}, {nlev})"
        )));
    }
    ncol.checked_mul(nlev)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{op}: (ncol, nlev) overflow")))
}

fn validate_hybrid_setup(ak: &[f64], bk: &[f64], ps: &[f64], op: &str) -> Result<(usize, usize)> {
    let nlev = validate_hybrid_ab(ak, bk, 1)?;
    for (k, (&a, &b)) in ak.iter().zip(bk.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "{op}: non-finite hybrid coefficient at half level {k} (ak={a}, bk={b})"
            )));
        }
    }
    let ncol = ps.len();
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{op} requires at least one column"
        )));
    }
    let mut ps_min = f64::INFINITY;
    let mut ps_max = 0.0_f64;
    for (j, &p_s) in ps.iter().enumerate() {
        if !p_s.is_finite() || p_s <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "{op}: surface pressure must be positive and finite at column {j}, got {p_s}"
            )));
        }
        ps_min = ps_min.min(p_s);
        ps_max = ps_max.max(p_s);
    }
    if validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)? {
        return Err(FullposError::InvalidArgument(format!(
            "{op}: hybrid half-level pressures must be strictly ascending top-down"
        )));
    }
    Ok((ncol, nlev))
}

fn check_all_len(expected: usize, checks: &[(&str, usize)]) -> Result<()> {
    for &(name, actual) in checks {
        if actual != expected {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {expected}"),
                actual.to_string(),
            ));
        }
    }
    Ok(())
}

fn check_len_and_finite<T: FullposFloat>(slice: &[T], expected: usize, name: &str) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            slice.len().to_string(),
        ));
    }
    for (idx, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(FullposError::NumericalError(format!(
                "{name} must be finite at index {idx}, got {v:?}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn resolve_has_zero_top(ak0: f64, bk0: f64, ps: &[f64], top_pressure: f64) -> bool {
    ps.iter().any(|&p_s| ak0 + bk0 * p_s <= top_pressure)
}

#[inline]
fn effective_tile_cols(ncol: usize) -> usize {
    let cfg = fullpos_core::runtime_config::vertical_tile_cols();
    cfg.clamp(1, STREAM_TILE_COLS).min(ncol.max(1))
}

#[inline]
fn take_mut<'a, T>(s: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let take = len.min(s.len());
    let full = std::mem::take(s);
    let (head, tail) = full.split_at_mut(take);
    *s = tail;
    head
}

fn make_out_tiles<'a, T, const M: usize>(
    mut outs: [&'a mut [T]; M],
    strides: [usize; M],
    ncol: usize,
) -> Vec<(usize, usize, [&'a mut [T]; M])> {
    let tile_cols = effective_tile_cols(ncol);
    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    let mut col_off = 0;
    while col_off < ncol {
        let tn = tile_cols.min(ncol - col_off);
        let mut idx = 0;
        let row = outs.each_mut().map(|buf| {
            let take = tn * strides[idx];
            idx += 1;
            take_mut(buf, take)
        });
        tiles.push((col_off, tn, row));
        col_off += tn;
    }
    tiles
}

#[inline(never)]
fn try_run_indices_par(n: usize, f: &(dyn Fn(usize) -> Result<()> + Sync)) -> Result<()> {
    (0..n).into_par_iter().try_for_each(f)
}

#[inline(never)]
fn dispatch_tile_work_dyn<W: Send>(
    work_items: usize,
    tiles: Vec<W>,
    f: &(dyn Fn(W) -> Result<()> + Sync),
) -> Result<()> {
    if !should_parallelize(work_items) || tiles.len() <= 1 {
        for tile in tiles {
            f(tile)?;
        }
        return Ok(());
    }
    let slots: Vec<std::sync::Mutex<Option<W>>> = tiles
        .into_iter()
        .map(|t| std::sync::Mutex::new(Some(t)))
        .collect();
    try_run_indices_par(slots.len(), &|i| {
        if let Some(slot) = slots.get(i) {
            let tile = match slot.lock() {
                Ok(mut guard) => guard.take(),
                Err(poisoned) => poisoned.into_inner().take(),
            };
            if let Some(t) = tile {
                return f(t);
            }
        }
        Ok(())
    })
}

fn dispatch_tile_work<W: Send, F>(work_items: usize, tiles: Vec<W>, f: F) -> Result<()>
where
    F: Fn(W) -> Result<()> + Send + Sync,
{
    dispatch_tile_work_dyn(work_items, tiles, &f)
}

fn check_batch_finite<T: FullposFloat>(expected: usize, checks: &[(&str, &[T])]) -> Result<()> {
    for &(name, slice) in checks {
        check_len_and_finite(slice, expected, name)?;
    }
    Ok(())
}

#[inline]
fn check_gravity(g: f64, op: &str) -> Result<f64> {
    if !g.is_finite() || g <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{op}: gravity must be finite and positive, got {g}"
        )));
    }
    Ok(1.0 / g)
}

// ---------------------------------------------------------------------------
// GPHPRE Extended (rpre, rpp, ndlnpr = 0 | 1 | 2)
// ---------------------------------------------------------------------------

/// Compute CY49R1 `GPHPRE` half/full pressures, `XYB` factors, `rpre`, and `rpp` for one column.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gphpre_extended_col(
    ak: &[f64],
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    ps: f64,
    has_zero_top: bool,
    top_pressure: f64,
    ndlnpr: u8,
    laprxpk: bool,
    rcvd_over_rd: f64,
    presh: &mut [f64],
    presf: &mut [f64],
    delp: &mut [f64],
    rdelp: &mut [f64],
    lnpr: &mut [f64],
    alph: &mut [f64],
    rtgr: &mut [f64],
    rpre: &mut [f64],
    rpp: &mut [f64],
) -> Result<()> {
    let nlev = validate_hybrid_ab(ak, bk, 1)?;
    if !ps.is_finite() || ps <= 0.0 || !top_pressure.is_finite() || top_pressure <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "gphpre: ps ({ps}) and top_pressure ({top_pressure}) must be finite and positive"
        )));
    }
    if !matches!(ndlnpr, 0 | 1 | 2) {
        return Err(FullposError::InvalidArgument(format!(
            "gphpre: ndlnpr must be 0, 1, or 2, got {ndlnpr}"
        )));
    }
    check_dims!(nlev + 1, presh);
    check_dims!(nlev, vdelb, vc, presf, delp, rdelp, lnpr, alph, rtgr, rpre, rpp);
    let mut s = HydroColRef {
        presh,
        presf,
        delp,
        rdelp,
        lnpr,
        alph,
        rtgr,
        rpre,
        rpp,
    };
    gphpre_col_inner(
        ak,
        bk,
        vdelb,
        vc,
        ps,
        has_zero_top,
        top_pressure,
        ndlnpr,
        laprxpk,
        rcvd_over_rd,
        &mut s,
    )
}

struct HydroColRef<'a> {
    presh: &'a mut [f64],
    presf: &'a mut [f64],
    delp: &'a mut [f64],
    rdelp: &'a mut [f64],
    lnpr: &'a mut [f64],
    alph: &'a mut [f64],
    rtgr: &'a mut [f64],
    rpre: &'a mut [f64],
    rpp: &'a mut [f64],
}

#[inline]
fn validate_layer_dp(k: usize, p_top: f64, p_bot: f64) -> Result<(f64, f64)> {
    if !p_bot.is_finite() || p_bot <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive half-level pressure at level {}: {p_bot}",
            k + 1
        )));
    }
    let dp = p_bot - p_top;
    if !dp.is_finite() || dp <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive pressure thickness at layer {k}: {dp}"
        )));
    }
    Ok((dp, 1.0 / dp))
}

#[derive(Debug, Clone)]
struct HybridDynTopPrefix {
    n_pure_p: usize,
    presh: Vec<f64>,
    presf: Vec<f64>,
    delp: Vec<f64>,
    rdelp: Vec<f64>,
    lnpr: Vec<f64>,
    alph: Vec<f64>,
    rtgr: Vec<f64>,
    rpre: Vec<f64>,
    rpp: Vec<f64>,
}

impl HybridDynTopPrefix {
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
            rpre: Vec::new(),
            rpp: Vec::new(),
        }
    }

    #[inline]
    fn pure_prefix_levels(bk: &[f64], nlev: usize, has_zero_top: bool, ndlnpr: u8) -> usize {
        let mut n_pure_p = bk
            .iter()
            .take(nlev)
            .take_while(|&&b| b == 0.0)
            .count()
            .saturating_sub(1)
            .min(nlev.saturating_sub(1));
        if ndlnpr == 2 && has_zero_top && n_pure_p == 1 {
            n_pure_p = 0;
        }
        n_pure_p
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        ak: &[f64],
        bk: &[f64],
        vdelb: &[f64],
        vc: &[f64],
        has_zero_top: bool,
        top_pressure: f64,
        ndlnpr: u8,
        laprxpk: bool,
        rcvd_over_rd: f64,
    ) -> Result<Self> {
        let n_pure_p = Self::pure_prefix_levels(bk, vdelb.len(), has_zero_top, ndlnpr);
        if n_pure_p == 0 {
            return Ok(Self::empty());
        }
        let mut prefix = Self {
            n_pure_p,
            presh: vec![0.0; n_pure_p + 1],
            presf: vec![0.0; n_pure_p],
            delp: vec![0.0; n_pure_p],
            rdelp: vec![0.0; n_pure_p],
            lnpr: vec![0.0; n_pure_p],
            alph: vec![0.0; n_pure_p],
            rtgr: vec![0.0; n_pure_p],
            rpre: vec![0.0; n_pure_p],
            rpp: vec![0.0; n_pure_p],
        };
        prefix.presh.copy_from_slice(&ak[..=n_pure_p]);
        let mut s = HydroColRef {
            presh: &mut prefix.presh,
            presf: &mut prefix.presf,
            delp: &mut prefix.delp,
            rdelp: &mut prefix.rdelp,
            lnpr: &mut prefix.lnpr,
            alph: &mut prefix.alph,
            rtgr: &mut prefix.rtgr,
            rpre: &mut prefix.rpre,
            rpp: &mut prefix.rpp,
        };
        gphpre_fill_layers(
            bk,
            vdelb,
            vc,
            has_zero_top,
            top_pressure,
            ndlnpr,
            laprxpk,
            rcvd_over_rd,
            0,
            &mut s,
        )?;
        Ok(prefix)
    }

    #[inline]
    fn copy_into(&self, out: &mut HydroColRef<'_>) {
        let np = self.n_pure_p;
        if np == 0 {
            return;
        }
        out.presh[..=np].copy_from_slice(&self.presh);
        out.presf[..np].copy_from_slice(&self.presf);
        out.delp[..np].copy_from_slice(&self.delp);
        out.rdelp[..np].copy_from_slice(&self.rdelp);
        out.lnpr[..np].copy_from_slice(&self.lnpr);
        out.alph[..np].copy_from_slice(&self.alph);
        out.rtgr[..np].copy_from_slice(&self.rtgr);
        out.rpre[..np].copy_from_slice(&self.rpre);
        out.rpp[..np].copy_from_slice(&self.rpp);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gphpre_fill_layers(
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    has_zero_top: bool,
    top_pressure: f64,
    ndlnpr: u8,
    laprxpk: bool,
    rcvd_over_rd: f64,
    start_k: usize,
    out: &mut HydroColRef<'_>,
) -> Result<()> {
    let n = out.presf.len();
    if start_k == 0 {
        if has_zero_top {
            if out.presh[1] <= 0.0 || !out.presh[1].is_finite() {
                return Err(FullposError::NumericalError(format!(
                    "gphpre: non-positive half-level pressure at level 1: {}",
                    out.presh[1]
                )));
            }
            if ndlnpr == 2 && n < 2 {
                return Err(FullposError::InvalidArgument(
                    "gphpre: ndlnpr=2 with IFIRST=2 requires nlev >= 2".to_string(),
                ));
            }
        } else if out.presh[0] <= 0.0 || !out.presh[0].is_finite() {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive top half-level pressure: {}",
                out.presh[0]
            )));
        }
    }

    if ndlnpr == 0 {
        if start_k == 0 && has_zero_top {
            let (dp0, rdp0) = validate_layer_dp(0, out.presh[0], out.presh[1])?;
            out.delp[0] = dp0;
            out.rdelp[0] = rdp0;
            out.lnpr[0] = (out.presh[1] / top_pressure).ln();
            out.alph[0] = RHYDR0;
            out.rtgr[0] = rdp0 * vdelb[0];
            out.rpre[0] = 1.0 / out.presh[1];
            out.rpp[0] = 1.0 / (out.presh[1] * top_pressure);
        }

        let loop_start = if start_k == 0 {
            usize::from(has_zero_top)
        } else {
            start_k
        };
        let mut inv_prev = if start_k > 0 {
            out.rpre[start_k - 1]
        } else {
            1.0 / out.presh[loop_start]
        };
        for k in loop_start..n {
            let (p_top, p_bot) = (out.presh[k], out.presh[k + 1]);
            let (dp, rdp) = validate_layer_dp(k, p_top, p_bot)?;
            let rpre_k = 1.0 / p_bot;
            out.delp[k] = dp;
            out.rdelp[k] = rdp;
            if p_top > 0.0 && dp <= 1.0e-2 * p_top {
                let eps = dp / p_top;
                let ln_ratio = eps.ln_1p();
                let alph_over_eps = eval_thin_alph_over_eps(eps);
                let a_k = eps * alph_over_eps;
                out.lnpr[k] = ln_ratio;
                out.alph[k] = a_k;
                out.rtgr[k] = (bk[k] * (1.0 - a_k) + vdelb[k] * alph_over_eps) / p_top;
            } else {
                let ln_ratio = (p_bot * inv_prev).ln();
                out.lnpr[k] = ln_ratio;
                out.alph[k] = 1.0 - p_top * rdp * ln_ratio;
                out.rtgr[k] = rdp * (vdelb[k] + vc[k] * ln_ratio * rdp);
            }
            out.rpre[k] = rpre_k;
            out.rpp[k] = rpre_k * inv_prev;
            inv_prev = rpre_k;
        }

        for k in start_k..n {
            out.presf[k] = if laprxpk {
                0.5 * (out.presh[k] + out.presh[k + 1])
            } else {
                (-out.alph[k]).exp() * out.presh[k + 1]
            };
        }
    } else {
        let loop_start = if start_k == 0 {
            usize::from(has_zero_top)
        } else {
            start_k
        };
        for k in loop_start..n {
            let (p_top, p_bot) = (out.presh[k], out.presh[k + 1]);
            let (dp, rdp) = validate_layer_dp(k, p_top, p_bot)?;
            let rpp_k = 1.0 / (p_bot * p_top);
            let rpp_sqrt = rpp_k.sqrt();
            let ln_ratio = dp * rpp_sqrt;
            out.delp[k] = dp;
            out.rdelp[k] = rdp;
            out.rpp[k] = rpp_k;
            out.lnpr[k] = ln_ratio;
            if p_top > 0.0 && dp <= 1.0e-2 * p_bot {
                let denom = p_bot * (1.0 + (p_top / p_bot).sqrt());
                out.alph[k] = dp / denom;
                out.rtgr[k] = bk[k] * rpp_sqrt + vdelb[k] / denom;
            } else {
                out.alph[k] = 1.0 - p_top * rdp * ln_ratio;
                out.rtgr[k] = rdp * (vdelb[k] + vc[k] * ln_ratio * rdp);
            }
            out.rpre[k] = 1.0 / p_bot;
            out.presf[k] = (1.0 - out.alph[k]) * p_bot;
        }

        if start_k == 0 && has_zero_top {
            let (dp0, rdp0) = validate_layer_dp(0, 0.0, out.presh[1])?;
            out.delp[0] = dp0;
            out.rdelp[0] = rdp0;
            out.lnpr[0] = if ndlnpr == 1 {
                2.0 + rcvd_over_rd
            } else {
                1.0 + out.lnpr[1] * (dp0 / out.delp[1]) * (out.presh[2] / out.presh[1]).sqrt()
            };
            out.alph[0] = 1.0;
            out.rtgr[0] = rdp0 * vdelb[0];
            out.rpre[0] = 1.0 / out.presh[1];
            let lr = out.lnpr[0] * rdp0;
            out.rpp[0] = lr * lr;
            out.presf[0] = out.presh[1] / out.lnpr[0];
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gphpre_col_with_prefix(
    ak: &[f64],
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    ps: f64,
    has_zero_top: bool,
    top_pressure: f64,
    ndlnpr: u8,
    laprxpk: bool,
    rcvd_over_rd: f64,
    prefix: &HybridDynTopPrefix,
    copy_prefix: bool,
    out: &mut HydroColRef<'_>,
) -> Result<()> {
    let nlev = out.presf.len();
    let np = prefix.n_pure_p;
    if copy_prefix && np > 0 {
        prefix.copy_into(out);
    }
    let p_start = if np == 0 { 0 } else { np + 1 };
    for k in p_start..=nlev {
        out.presh[k] = ak[k] + bk[k] * ps;
    }
    gphpre_fill_layers(
        bk,
        vdelb,
        vc,
        has_zero_top,
        top_pressure,
        ndlnpr,
        laprxpk,
        rcvd_over_rd,
        np,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gphpre_col_inner(
    ak: &[f64],
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    ps: f64,
    has_zero_top: bool,
    top_pressure: f64,
    ndlnpr: u8,
    laprxpk: bool,
    rcvd_over_rd: f64,
    out: &mut HydroColRef<'_>,
) -> Result<()> {
    let nlev = out.presf.len();
    for k in 0..=nlev {
        out.presh[k] = ak[k] + bk[k] * ps;
    }
    gphpre_fill_layers(
        bk,
        vdelb,
        vc,
        has_zero_top,
        top_pressure,
        ndlnpr,
        laprxpk,
        rcvd_over_rd,
        0,
        out,
    )
}

/// Compute extended `GPHPRE` fields (`presh`, `presf`, `delp`, `rdelp`, `lnpr`, `alph`, `rtgr`,
/// `rpre`, `rpp`) for a batch of hybrid columns.
///
/// When `hd_constants.ndlnpr == 0 && hd_constants.top_pressure_pa.is_none()`, delegates core
/// hydrostatic pressure evaluation directly to [`crate::hydrostatic::gphpre_with_laprxpk`].
pub fn gphpre_extended_with_constants(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    laprxpk: bool,
    hd_constants: &HybridDynamicsConstants,
    constants: &ThermodynamicConstants,
) -> Result<GphpreExtended> {
    let (ncol, nlev) = validate_hybrid_setup(ak, bk, ps, "gphpre_extended")?;
    let top_pressure = hd_constants.resolve_top_pressure_with_thermo(constants)?;
    let rcvd_over_rd = (constants.cp_dry - constants.rd) / constants.rd;
    let has_zero_top = resolve_has_zero_top(ak[0], bk[0], ps, top_pressure);
    let total_f = ncol * nlev;
    let nlev_h = nlev + 1;

    if hd_constants.ndlnpr == 0
        && hd_constants.top_pressure_pa.is_none()
        && top_pressure == fullpos_core::runtime_config::top_pressure_pa()
    {
        let base = gphpre_with_laprxpk(ak, bk, ps, laprxpk)?;
        let np = HybridDynTopPrefix::pure_prefix_levels(bk, nlev, has_zero_top, 0);
        let mut prefix_rpre = vec![0.0_f64; np];
        let mut prefix_rpp = vec![0.0_f64; np];
        if np > 0 {
            let ph0 = &base.presh[..=np];
            if has_zero_top {
                prefix_rpre[0] = 1.0 / ph0[1];
                prefix_rpp[0] = 1.0 / (ph0[1] * top_pressure);
            }
            let ks0 = usize::from(has_zero_top);
            let mut inv_prev = 1.0 / ph0[ks0];
            for k in ks0..np {
                let rk = 1.0 / ph0[k + 1];
                prefix_rpre[k] = rk;
                prefix_rpp[k] = rk * inv_prev;
                inv_prev = rk;
            }
        }
        let mut rpre = vec![0.0_f64; total_f];
        let mut rpp = vec![0.0_f64; total_f];
        let tiles = make_out_tiles([&mut rpre, &mut rpp], [nlev, nlev], ncol);
        dispatch_tile_work(total_f, tiles, |(col_off, tn, [rp_t, rpp_t])| {
            for lj in 0..tn {
                let ph = &base.presh[(col_off + lj) * nlev_h..(col_off + lj + 1) * nlev_h];
                let rp = &mut rp_t[lj * nlev..(lj + 1) * nlev];
                let rpp_col = &mut rpp_t[lj * nlev..(lj + 1) * nlev];
                if np > 0 {
                    rp[..np].copy_from_slice(&prefix_rpre);
                    rpp_col[..np].copy_from_slice(&prefix_rpp);
                    let mut inv_prev = prefix_rpre[np - 1];
                    for k in np..nlev {
                        let rk = 1.0 / ph[k + 1];
                        rp[k] = rk;
                        rpp_col[k] = rk * inv_prev;
                        inv_prev = rk;
                    }
                } else {
                    if has_zero_top {
                        rp[0] = 1.0 / ph[1];
                        rpp_col[0] = 1.0 / (ph[1] * top_pressure);
                    }
                    let k_start = usize::from(has_zero_top);
                    let mut inv_prev = 1.0 / ph[k_start];
                    for k in k_start..nlev {
                        let rk = 1.0 / ph[k + 1];
                        rp[k] = rk;
                        rpp_col[k] = rk * inv_prev;
                        inv_prev = rk;
                    }
                }
            }
            Ok(())
        })?;
        return Ok(GphpreExtended {
            ncol,
            nlev,
            presh: base.presh,
            presf: base.presf,
            delp: base.delp,
            rdelp: base.rdelp,
            lnpr: base.lnpr,
            alph: base.alph,
            rtgr: base.rtgr,
            rpre,
            rpp,
        });
    }

    let (vdelb, vc) = build_vdelb_vc(ak, bk);
    let ndlnpr = hd_constants.ndlnpr;
    let prefix = HybridDynTopPrefix::build(
        ak,
        bk,
        &vdelb,
        &vc,
        has_zero_top,
        top_pressure,
        ndlnpr,
        laprxpk,
        rcvd_over_rd,
    )?;
    let mut out = GphpreExtended::zeros(ncol, nlev);
    let tiles = make_out_tiles(
        [
            &mut out.presh,
            &mut out.presf,
            &mut out.delp,
            &mut out.rdelp,
            &mut out.lnpr,
            &mut out.alph,
            &mut out.rtgr,
            &mut out.rpre,
            &mut out.rpp,
        ],
        [nlev_h, nlev, nlev, nlev, nlev, nlev, nlev, nlev, nlev],
        ncol,
    );
    dispatch_tile_work(
        total_f,
        tiles,
        |(col_off, tn, [ph_t, pf_t, dp_t, rdp_t, lp_t, al_t, rt_t, rp_t, rpp_t])| {
            for lj in 0..tn {
                let (fh, ff) = (lj * nlev_h..(lj + 1) * nlev_h, lj * nlev..(lj + 1) * nlev);
                let mut s = HydroColRef {
                    presh: &mut ph_t[fh],
                    presf: &mut pf_t[ff.clone()],
                    delp: &mut dp_t[ff.clone()],
                    rdelp: &mut rdp_t[ff.clone()],
                    lnpr: &mut lp_t[ff.clone()],
                    alph: &mut al_t[ff.clone()],
                    rtgr: &mut rt_t[ff.clone()],
                    rpre: &mut rp_t[ff.clone()],
                    rpp: &mut rpp_t[ff],
                };
                gphpre_col_with_prefix(
                    ak,
                    bk,
                    &vdelb,
                    &vc,
                    ps[col_off + lj],
                    has_zero_top,
                    top_pressure,
                    ndlnpr,
                    laprxpk,
                    rcvd_over_rd,
                    &prefix,
                    true,
                    &mut s,
                )?;
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// Compute extended `GPHPRE` fields with default constants.
pub fn gphpre_extended(ak: &[f64], bk: &[f64], ps: &[f64]) -> Result<GphpreExtended> {
    gphpre_extended_with_constants(
        ak,
        bk,
        ps,
        true,
        &HybridDynamicsConstants::default(),
        &ThermodynamicConstants::default(),
    )
}

// ---------------------------------------------------------------------------
// GPGRXYB (Horizontal Gradients of alpha and delta)
// ---------------------------------------------------------------------------

/// Compute CY49R1 `GPGRXYB` derivative coefficients and gradients for a single column (`LVERTFE = false`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gpgrxyb_col(
    bk: &[f64],
    vc: &[f64],
    alph: &[f64],
    lnpr: &[f64],
    rtgr: &[f64],
    rpre: &[f64],
    rpp: &[f64],
    prel: f64,
    prem: f64,
    ndlnpr: u8,
    coefd: &mut [f64],
    lnprl_der: &mut [f64],
    lnprm_der: &mut [f64],
    coefa: &mut [f64],
    coefapl: &mut [f64],
    alphl_der: &mut [f64],
    alphm_der: &mut [f64],
    alphpll_der: &mut [f64],
    alphplm_der: &mut [f64],
) -> Result<()> {
    let nlev = vc.len();
    if nlev == 0 || !matches!(ndlnpr, 0 | 1 | 2) {
        return Err(FullposError::InvalidArgument(format!(
            "gpgrxyb_col: invalid nlev ({nlev}) or ndlnpr ({ndlnpr})"
        )));
    }
    check_dims!(nlev + 1, bk);
    check_dims!(
        nlev,
        alph,
        lnpr,
        rtgr,
        rpre,
        rpp,
        coefd,
        lnprl_der,
        lnprm_der,
        coefa,
        coefapl,
        alphl_der,
        alphm_der,
        alphpll_der,
        alphplm_der
    );
    for k in 0..nlev {
        let (cd, ca, ca_pl) = gpgrxyb_level_coefs(
            bk[k + 1],
            vc[k],
            alph[k],
            lnpr[k],
            rtgr[k],
            rpre[k],
            rpp[k],
            ndlnpr,
        );
        coefd[k] = cd;
        lnprl_der[k] = cd * prel;
        lnprm_der[k] = cd * prem;
        coefa[k] = ca;
        coefapl[k] = ca_pl;
        alphl_der[k] = ca * prel;
        alphm_der[k] = ca * prem;
        alphpll_der[k] = ca_pl * prel;
        alphplm_der[k] = ca_pl * prem;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gpgrxyb_level_coefs(
    bk_bot: f64,
    vc_k: f64,
    alph_k: f64,
    lnpr_k: f64,
    rtgr_k: f64,
    rpre_k: f64,
    rpp_k: f64,
    ndlnpr: u8,
) -> (f64, f64, f64) {
    let cd = -vc_k * rpp_k;
    let (ca, ca_pl) = if ndlnpr == 0 {
        let capl = bk_bot * rpre_k;
        (capl - rtgr_k, capl)
    } else {
        let ca = -vc_k * rpp_k * alph_k / lnpr_k;
        (ca, ca + rtgr_k)
    };
    (cd, ca, ca_pl)
}

struct HydroColScratch {
    presh: Vec<f64>,
    presf: Vec<f64>,
    delp: Vec<f64>,
    rdelp: Vec<f64>,
    lnpr: Vec<f64>,
    alph: Vec<f64>,
    rtgr: Vec<f64>,
    rpre: Vec<f64>,
    rpp: Vec<f64>,
}

impl HydroColScratch {
    fn new(nlev: usize) -> Self {
        Self {
            presh: vec![0.0; nlev + 1],
            presf: vec![0.0; nlev],
            delp: vec![0.0; nlev],
            rdelp: vec![0.0; nlev],
            lnpr: vec![0.0; nlev],
            alph: vec![0.0; nlev],
            rtgr: vec![0.0; nlev],
            rpre: vec![0.0; nlev],
            rpp: vec![0.0; nlev],
        }
    }

    #[inline]
    fn as_ref_mut(&mut self) -> HydroColRef<'_> {
        HydroColRef {
            presh: &mut self.presh,
            presf: &mut self.presf,
            delp: &mut self.delp,
            rdelp: &mut self.rdelp,
            lnpr: &mut self.lnpr,
            alph: &mut self.alph,
            rtgr: &mut self.rtgr,
            rpre: &mut self.rpre,
            rpp: &mut self.rpp,
        }
    }

    #[inline]
    fn init_prefix(&mut self, prefix: &HybridDynTopPrefix) {
        let mut s = self.as_ref_mut();
        prefix.copy_into(&mut s);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn compute_col_with_prefix(
        &mut self,
        ak: &[f64],
        bk: &[f64],
        vdelb: &[f64],
        vc: &[f64],
        ps: f64,
        has_zero_top: bool,
        top_pressure: f64,
        ndlnpr: u8,
        rcvd_over_rd: f64,
        prefix: &HybridDynTopPrefix,
    ) -> Result<()> {
        let mut s = self.as_ref_mut();
        gphpre_col_with_prefix(
            ak,
            bk,
            vdelb,
            vc,
            ps,
            has_zero_top,
            top_pressure,
            ndlnpr,
            true,
            rcvd_over_rd,
            prefix,
            false,
            &mut s,
        )
    }
}

/// Compute CY49R1 `GPGRXYB` horizontal derivative fields with explicit [`HybridDynamicsConstants`].
pub fn gpgrxyb_batch_with_constants<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    hd_constants: &HybridDynamicsConstants,
) -> Result<GpgrxybResult<T>> {
    let (ncol, nlev) = validate_hybrid_setup(ak, bk, ps, "gpgrxyb")?;
    let top_pressure = hd_constants.effective_top_pressure()?;
    check_len_and_finite(prel, ncol, "prel")?;
    check_len_and_finite(prem, ncol, "prem")?;

    let (vdelb, vc) = build_vdelb_vc(ak, bk);
    let has_zero_top = resolve_has_zero_top(ak[0], bk[0], ps, top_pressure);
    let total = ncol * nlev;
    let ndlnpr = hd_constants.ndlnpr;
    let prefix = HybridDynTopPrefix::build(
        ak,
        bk,
        &vdelb,
        &vc,
        has_zero_top,
        top_pressure,
        ndlnpr,
        true,
        DEFAULT_RCVD_OVER_RD,
    )?;

    let mut coefd = vec![T::ZERO; total];
    let mut lnprl_der = vec![T::ZERO; total];
    let mut lnprm_der = vec![T::ZERO; total];
    let mut coefa = vec![T::ZERO; total];
    let mut coefapl = vec![T::ZERO; total];
    let mut alphl_der = vec![T::ZERO; total];
    let mut alphm_der = vec![T::ZERO; total];
    let mut alphpll_der = vec![T::ZERO; total];
    let mut alphplm_der = vec![T::ZERO; total];

    let tiles = make_out_tiles(
        [
            &mut coefd,
            &mut lnprl_der,
            &mut lnprm_der,
            &mut coefa,
            &mut coefapl,
            &mut alphl_der,
            &mut alphm_der,
            &mut alphpll_der,
            &mut alphplm_der,
        ],
        [nlev; 9],
        ncol,
    );

    dispatch_tile_work(
        total,
        tiles,
        |(col_off, tn, [cd_t, ll_t, lm_t, ca_t, capl_t, al_t, am_t, apl_t, apm_t])| {
            let mut hydro = HydroColScratch::new(nlev);
            hydro.init_prefix(&prefix);
            for lj in 0..tn {
                let j = col_off + lj;
                hydro.compute_col_with_prefix(
                    ak,
                    bk,
                    &vdelb,
                    &vc,
                    ps[j],
                    has_zero_top,
                    top_pressure,
                    ndlnpr,
                    DEFAULT_RCVD_OVER_RD,
                    &prefix,
                )?;
                let (pl, pm) = (prel[j].to_f64(), prem[j].to_f64());
                let ff = lj * nlev;
                for k in 0..nlev {
                    let (cd, ca, ca_pl) = gpgrxyb_level_coefs(
                        bk[k + 1],
                        vc[k],
                        hydro.alph[k],
                        hydro.lnpr[k],
                        hydro.rtgr[k],
                        hydro.rpre[k],
                        hydro.rpp[k],
                        ndlnpr,
                    );
                    cd_t[ff + k] = T::from_f64(cd);
                    ll_t[ff + k] = T::from_f64(cd * pl);
                    lm_t[ff + k] = T::from_f64(cd * pm);
                    ca_t[ff + k] = T::from_f64(ca);
                    capl_t[ff + k] = T::from_f64(ca_pl);
                    al_t[ff + k] = T::from_f64(ca * pl);
                    am_t[ff + k] = T::from_f64(ca * pm);
                    apl_t[ff + k] = T::from_f64(ca_pl * pl);
                    apm_t[ff + k] = T::from_f64(ca_pl * pm);
                }
            }
            Ok(())
        },
    )?;

    Ok(GpgrxybResult {
        ncol,
        nlev,
        coefd,
        lnprl_der,
        lnprm_der,
        coefa,
        coefapl,
        alphl_der,
        alphm_der,
        alphpll_der,
        alphplm_der,
    })
}

/// Compute CY49R1 `GPGRXYB` horizontal derivative fields with default [`HybridDynamicsConstants`].
pub fn gpgrxyb<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
) -> Result<GpgrxybResult<T>> {
    gpgrxyb_batch_with_constants(ak, bk, ps, prel, prem, &HybridDynamicsConstants::default())
}

// ---------------------------------------------------------------------------
// GPGRGEO & GPGRP (Geopotential Gradients & Terrain-Following PGF)
// ---------------------------------------------------------------------------

/// Compute CY49R1 `GPGRGEO` hydrostatic half- and full-level geopotential gradients for one column.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gpgrgeo_col(
    rt: &[f64],
    rtl: &[f64],
    rtm: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    lnprl_der: &[f64],
    lnprm_der: &[f64],
    alphl_der: &[f64],
    alphm_der: &[f64],
    orogl: f64,
    orogm: f64,
    phihl: &mut [f64],
    phihm: &mut [f64],
    phifl: &mut [f64],
    phifm: &mut [f64],
) -> Result<()> {
    let nlev = rt.len();
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "gpgrgeo_col requires nlev >= 1".to_string(),
        ));
    }
    check_dims!(
        nlev, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, phifl, phifm
    );
    check_dims!(nlev + 1, phihl, phihm);
    phihl[nlev] = orogl;
    phihm[nlev] = orogm;
    for k in (0..nlev).rev() {
        let (phl_bot, phm_bot) = (phihl[k + 1], phihm[k + 1]);
        let (rt_k, rtl_k, rtm_k) = (rt[k], rtl[k], rtm[k]);
        phihl[k] = phl_bot + lnpr[k] * rtl_k + lnprl_der[k] * rt_k;
        phihm[k] = phm_bot + lnpr[k] * rtm_k + lnprm_der[k] * rt_k;
        phifl[k] = phl_bot + alph[k] * rtl_k + alphl_der[k] * rt_k;
        phifm[k] = phm_bot + alph[k] * rtm_k + alphm_der[k] * rt_k;
    }
    Ok(())
}

/// Compute CY49R1 `GPGRP` cancellation-free pressure gradient force at full levels for one column.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gpgrp_col(
    rt: &[f64],
    rtl: &[f64],
    rtm: &[f64],
    alph: &[f64],
    alphpll_der: &[f64],
    alphplm_der: &[f64],
    phihl: &[f64],
    phihm: &[f64],
    psgrtl: &mut [f64],
    psgrtm: &mut [f64],
) -> Result<()> {
    let nlev = rt.len();
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "gpgrp_col requires nlev >= 1".to_string(),
        ));
    }
    check_dims!(
        nlev,
        rtl,
        rtm,
        alph,
        alphpll_der,
        alphplm_der,
        psgrtl,
        psgrtm
    );
    check_dims!(nlev + 1, phihl, phihm);
    for k in 0..nlev {
        psgrtl[k] = phihl[k + 1] + (alph[k] * rtl[k] + alphpll_der[k] * rt[k]);
        psgrtm[k] = phihm[k + 1] + (alph[k] * rtm[k] + alphplm_der[k] * rt[k]);
    }
    Ok(())
}

/// Compute CY49R1 `GPGRGEO` geopotential horizontal gradients from precomputed `XYB` and `XYBDER` arrays.
#[allow(clippy::too_many_arguments)]
pub fn gpgrgeo_batch_with_constants<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    rt: &[T],
    rtl: &[T],
    rtm: &[T],
    lnpr: &[T],
    alph: &[T],
    lnprl_der: &[T],
    lnprm_der: &[T],
    alphl_der: &[T],
    alphm_der: &[T],
    orogl: &[T],
    orogm: &[T],
) -> Result<GeopotentialGradientResult<T>> {
    let total = validate_positive_dims(ncol, nlev, "gpgrgeo")?;
    let nlev_h = nlev + 1;
    check_batch!(total, rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der);
    check_batch!(ncol, orogl, orogm);

    let mut phihl = vec![T::ZERO; ncol * nlev_h];
    let mut phihm = vec![T::ZERO; ncol * nlev_h];
    let mut phifl = vec![T::ZERO; total];
    let mut phifm = vec![T::ZERO; total];
    let tiles = make_out_tiles(
        [&mut phihl, &mut phihm, &mut phifl, &mut phifm],
        [nlev_h, nlev_h, nlev, nlev],
        ncol,
    );

    dispatch_tile_work(
        total,
        tiles,
        |(col_off, tn, [phl_t, phm_t, pfl_t, pfm_t])| {
            for lj in 0..tn {
                let j = col_off + lj;
                let (fg, ff, fh) = (j * nlev, lj * nlev, lj * nlev_h);
                let mut phl_bot = orogl[j].to_f64();
                let mut phm_bot = orogm[j].to_f64();
                phl_t[fh + nlev] = orogl[j];
                phm_t[fh + nlev] = orogm[j];
                for k in (0..nlev).rev() {
                    let gi = fg + k;
                    let (rt_k, rtl_k, rtm_k) =
                        (rt[gi].to_f64(), rtl[gi].to_f64(), rtm[gi].to_f64());
                    let (lp_k, al_k) = (lnpr[gi].to_f64(), alph[gi].to_f64());
                    let next_l = phl_bot + lp_k * rtl_k + lnprl_der[gi].to_f64() * rt_k;
                    let next_m = phm_bot + lp_k * rtm_k + lnprm_der[gi].to_f64() * rt_k;
                    phl_t[fh + k] = T::from_f64(next_l);
                    phm_t[fh + k] = T::from_f64(next_m);
                    pfl_t[ff + k] =
                        T::from_f64(phl_bot + al_k * rtl_k + alphl_der[gi].to_f64() * rt_k);
                    pfm_t[ff + k] =
                        T::from_f64(phm_bot + al_k * rtm_k + alphm_der[gi].to_f64() * rt_k);
                    phl_bot = next_l;
                    phm_bot = next_m;
                }
            }
            Ok(())
        },
    )?;

    Ok(GeopotentialGradientResult {
        ncol,
        nlev,
        phihl,
        phihm,
        phifl,
        phifm,
    })
}

/// Alias for [`gpgrgeo_batch_with_constants`].
#[allow(clippy::too_many_arguments)]
pub fn gpgrgeo<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    rt: &[T],
    rtl: &[T],
    rtm: &[T],
    lnpr: &[T],
    alph: &[T],
    lnprl_der: &[T],
    lnprm_der: &[T],
    alphl_der: &[T],
    alphm_der: &[T],
    orogl: &[T],
    orogm: &[T],
) -> Result<GeopotentialGradientResult<T>> {
    gpgrgeo_batch_with_constants(
        ncol, nlev, rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, orogl,
        orogm,
    )
}

/// Compute CY49R1 `GPGRP` pressure gradient force from precomputed `alph`, `alphpll`, and half-level `grad(phi)`.
#[allow(clippy::too_many_arguments)]
pub fn gpgrp_batch_with_constants<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    rt: &[T],
    rtl: &[T],
    rtm: &[T],
    alph: &[T],
    alphpll_der: &[T],
    alphplm_der: &[T],
    phihl: &[T],
    phihm: &[T],
) -> Result<PressureGradientForceResult<T>> {
    let total = validate_positive_dims(ncol, nlev, "gpgrp")?;
    let nlev_h = nlev + 1;
    check_batch!(total, rt, rtl, rtm, alph, alphpll_der, alphplm_der);
    check_batch!(ncol * nlev_h, phihl, phihm);

    let mut psgrtl = vec![T::ZERO; total];
    let mut psgrtm = vec![T::ZERO; total];
    let tiles = make_out_tiles([&mut psgrtl, &mut psgrtm], [nlev, nlev], ncol);

    dispatch_tile_work(total, tiles, |(col_off, tn, [pgl_t, pgm_t])| {
        for lj in 0..tn {
            let j = col_off + lj;
            let (fg, fh_g, ff) = (j * nlev, j * nlev_h, lj * nlev);
            for k in 0..nlev {
                let gi = fg + k;
                let (al_k, rt_k) = (alph[gi].to_f64(), rt[gi].to_f64());
                pgl_t[ff + k] = T::from_f64(
                    phihl[fh_g + k + 1].to_f64()
                        + (al_k * rtl[gi].to_f64() + alphpll_der[gi].to_f64() * rt_k),
                );
                pgm_t[ff + k] = T::from_f64(
                    phihm[fh_g + k + 1].to_f64()
                        + (al_k * rtm[gi].to_f64() + alphplm_der[gi].to_f64() * rt_k),
                );
            }
        }
        Ok(())
    })?;

    Ok(PressureGradientForceResult {
        ncol,
        nlev,
        psgrtl,
        psgrtm,
    })
}

/// Alias for [`gpgrp_batch_with_constants`].
#[allow(clippy::too_many_arguments)]
pub fn gpgrp<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    rt: &[T],
    rtl: &[T],
    rtm: &[T],
    alph: &[T],
    alphpll_der: &[T],
    alphplm_der: &[T],
    phihl: &[T],
    phihm: &[T],
) -> Result<PressureGradientForceResult<T>> {
    gpgrp_batch_with_constants(
        ncol,
        nlev,
        rt,
        rtl,
        rtm,
        alph,
        alphpll_der,
        alphplm_der,
        phihl,
        phihm,
    )
}

fn diagnose_geo_and_pgf_impl<T: FullposFloat, C: ThermoConstSource>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    t: &[T],
    tl: &[T],
    tm: &[T],
    orogl: &[T],
    orogm: &[T],
    q: Option<&[T]>,
    ql: Option<&[T]>,
    qm: Option<&[T]>,
    tc: C,
    top_pressure: f64,
    ndlnpr: u8,
    compute_pgf: bool,
) -> Result<(
    GeopotentialGradientResult<T>,
    Option<PressureGradientForceResult<T>>,
)> {
    let (ncol, nlev) = validate_hybrid_setup(ak, bk, ps, "diagnose_pressure_gradient_force")?;
    let total = ncol * nlev;
    let nlev_h = nlev + 1;
    check_batch!(ncol, prel, prem, orogl, orogm);
    check_batch!(total, t, tl, tm);
    if q.is_none() && (ql.is_some() || qm.is_some()) {
        return Err(FullposError::InvalidArgument(
            "specific humidity q must be provided when ql or qm is provided".to_string(),
        ));
    }
    if let Some(qv) = q {
        check_len_and_finite(qv, total, "q")?;
    }
    if let Some(qlv) = ql {
        check_len_and_finite(qlv, total, "ql")?;
    }
    if let Some(qmv) = qm {
        check_len_and_finite(qmv, total, "qm")?;
    }

    let (vdelb, vc) = build_vdelb_vc(ak, bk);
    let has_zero_top = resolve_has_zero_top(ak[0], bk[0], ps, top_pressure);
    let rcvd_over_rd = (tc.cp_dry() - tc.rd()) / tc.rd();
    let prefix = HybridDynTopPrefix::build(
        ak,
        bk,
        &vdelb,
        &vc,
        has_zero_top,
        top_pressure,
        ndlnpr,
        true,
        rcvd_over_rd,
    )?;
    let dr_dq = if tc.retv_explicit() {
        tc.rd() * tc.retv()
    } else {
        tc.rv() - tc.rd()
    };

    let mut phihl = vec![T::ZERO; ncol * nlev_h];
    let mut phihm = vec![T::ZERO; ncol * nlev_h];
    let mut phifl = vec![T::ZERO; total];
    let mut phifm = vec![T::ZERO; total];
    let mut psgrtl = if compute_pgf {
        vec![T::ZERO; total]
    } else {
        Vec::new()
    };
    let mut psgrtm = if compute_pgf {
        vec![T::ZERO; total]
    } else {
        Vec::new()
    };

    let pgf_stride = usize::from(compute_pgf) * nlev;
    let tiles = make_out_tiles(
        [
            &mut phihl,
            &mut phihm,
            &mut phifl,
            &mut phifm,
            &mut psgrtl,
            &mut psgrtm,
        ],
        [nlev_h, nlev_h, nlev, nlev, pgf_stride, pgf_stride],
        ncol,
    );

    dispatch_tile_work(
        total,
        tiles,
        |(col_off, tn, [phl_t, phm_t, pfl_t, pfm_t, pgl_t, pgm_t])| {
            let mut hydro = HydroColScratch::new(nlev);
            hydro.init_prefix(&prefix);
            let rd = tc.rd();
            for lj in 0..tn {
                let j = col_off + lj;
                let (fg, ff, fh) = (j * nlev, lj * nlev, lj * nlev_h);
                hydro.compute_col_with_prefix(
                    ak,
                    bk,
                    &vdelb,
                    &vc,
                    ps[j],
                    has_zero_top,
                    top_pressure,
                    ndlnpr,
                    rcvd_over_rd,
                    &prefix,
                )?;
                let (pl, pm) = (prel[j].to_f64(), prem[j].to_f64());
                let (mut phl_bot, mut phm_bot) = (orogl[j].to_f64(), orogm[j].to_f64());
                phl_t[fh + nlev] = orogl[j];
                phm_t[fh + nlev] = orogm[j];
                for k in (0..nlev).rev() {
                    let gi = fg + k;
                    let tk = t[gi].to_f64();
                    let (rt_k, rtl_k, rtm_k) = match q {
                        Some(qv) => {
                            let rm = tc.r_moist(qv[gi].to_f64());
                            (
                                rm * tk,
                                rm * tl[gi].to_f64()
                                    + dr_dq * tk * ql.map_or(0.0, |s| s[gi].to_f64()),
                                rm * tm[gi].to_f64()
                                    + dr_dq * tk * qm.map_or(0.0, |s| s[gi].to_f64()),
                            )
                        }
                        None => (rd * tk, rd * tl[gi].to_f64(), rd * tm[gi].to_f64()),
                    };
                    let (cd, ca, ca_pl) = gpgrxyb_level_coefs(
                        bk[k + 1],
                        vc[k],
                        hydro.alph[k],
                        hydro.lnpr[k],
                        hydro.rtgr[k],
                        hydro.rpre[k],
                        hydro.rpp[k],
                        ndlnpr,
                    );
                    let (next_l, next_m) = (
                        phl_bot + hydro.lnpr[k] * rtl_k + (cd * pl) * rt_k,
                        phm_bot + hydro.lnpr[k] * rtm_k + (cd * pm) * rt_k,
                    );
                    phl_t[fh + k] = T::from_f64(next_l);
                    phm_t[fh + k] = T::from_f64(next_m);
                    pfl_t[ff + k] = T::from_f64(phl_bot + hydro.alph[k] * rtl_k + (ca * pl) * rt_k);
                    pfm_t[ff + k] = T::from_f64(phm_bot + hydro.alph[k] * rtm_k + (ca * pm) * rt_k);
                    if compute_pgf {
                        pgl_t[ff + k] =
                            T::from_f64(phl_bot + (hydro.alph[k] * rtl_k + (ca_pl * pl) * rt_k));
                        pgm_t[ff + k] =
                            T::from_f64(phm_bot + (hydro.alph[k] * rtm_k + (ca_pl * pm) * rt_k));
                    }
                    phl_bot = next_l;
                    phm_bot = next_m;
                }
            }
            Ok(())
        },
    )?;

    let geo = GeopotentialGradientResult {
        ncol,
        nlev,
        phihl,
        phihm,
        phifl,
        phifm,
    };
    let pgf = compute_pgf.then_some(PressureGradientForceResult {
        ncol,
        nlev,
        psgrtl,
        psgrtm,
    });
    Ok((geo, pgf))
}

/// Fused single-pass `GPHPRE + GPGRXYB + GPRCP + GPGRGEO` diagnostic for hybrid columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_geopotential_gradient_batch<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    t: &[T],
    tl: &[T],
    tm: &[T],
    orogl: &[T],
    orogm: &[T],
    q: Option<&[T]>,
    ql: Option<&[T]>,
    qm: Option<&[T]>,
    constants: &ThermodynamicConstants,
    hd_constants: &HybridDynamicsConstants,
) -> Result<GeopotentialGradientResult<T>> {
    let top_p = hd_constants.resolve_top_pressure_with_thermo(constants)?;
    let (geo, _) = with_thermo!(constants, tc => diagnose_geo_and_pgf_impl(
        ak, bk, ps, prel, prem, t, tl, tm, orogl, orogm, q, ql, qm, tc, top_p,
        hd_constants.ndlnpr, false,
    )?);
    Ok(geo)
}

/// Fused single-pass `GPHPRE + GPGRXYB + GPRCP + GPGRGEO + GPGRP` pressure gradient force diagnostic.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_pressure_gradient_force_batch<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    t: &[T],
    tl: &[T],
    tm: &[T],
    orogl: &[T],
    orogm: &[T],
    q: Option<&[T]>,
    ql: Option<&[T]>,
    qm: Option<&[T]>,
    constants: &ThermodynamicConstants,
    hd_constants: &HybridDynamicsConstants,
) -> Result<DiagnosedPressureGradientForce<T>> {
    let top_p = hd_constants.resolve_top_pressure_with_thermo(constants)?;
    let (geo, pgf_opt) = with_thermo!(constants, tc => diagnose_geo_and_pgf_impl(
        ak, bk, ps, prel, prem, t, tl, tm, orogl, orogm, q, ql, qm, tc, top_p,
        hd_constants.ndlnpr, true,
    )?);
    let pgf = pgf_opt.ok_or_else(|| {
        FullposError::InvalidArgument("compute_pgf = true must return PGF".to_string())
    })?;
    Ok(DiagnosedPressureGradientForce {
        ncol: geo.ncol,
        nlev: geo.nlev,
        psgrtl: pgf.psgrtl,
        psgrtm: pgf.psgrtm,
        phifl: geo.phifl,
        phifm: geo.phifm,
        phihl: geo.phihl,
        phihm: geo.phihm,
    })
}

// ---------------------------------------------------------------------------
// GPCTY (Continuity Vertical Velocities & Surface Pressure Tendency)
// ---------------------------------------------------------------------------

/// Compute CY49R1 `GPCTY` continuity vertical velocities for a single column (`LVERTFE = false`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gpcty_col(
    bk: &[f64],
    vdelb: &[f64],
    presf: &[f64],
    delp: &[f64],
    rdelp: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    rtgr: &[f64],
    u: &[f64],
    v: &[f64],
    div: &[f64],
    prel: f64,
    prem: f64,
    pevt: Option<f64>,
    dphycty: Option<&[f64]>,
    ldrubc: bool,
    evel: &mut [f64],
    vvel: &mut [f64],
    omega: &mut [f64],
    psdiv: &mut [f64],
    psdvbc: &mut [f64],
    divdp: &mut [f64],
) -> Result<f64> {
    let nlev = vdelb.len();
    if nlev == 0 || (ldrubc && pevt.is_none()) {
        return Err(FullposError::InvalidArgument(
            "gpcty_col requires nlev >= 1 and pevt when ldrubc is true".to_string(),
        ));
    }
    check_dims!(nlev + 1, bk, evel, psdiv, psdvbc);
    check_dims!(nlev, presf, delp, rdelp, lnpr, alph, rtgr, u, v, div, vvel, omega, divdp);
    if let Some(dph) = dphycty {
        check_dims!(nlev, dph);
    }

    let pevt_val = pevt.unwrap_or(0.0);
    psdiv[0] = 0.0;
    for k in 0..nlev {
        let vp_k = u[k] * prel + v[k] * prem;
        let mut dd = div[k] * delp[k] + vdelb[k] * vp_k;
        if let Some(dph) = dphycty {
            dd -= dph[k] * delp[k];
        }
        divdp[k] = dd;
        psdiv[k + 1] = psdiv[k] + dd;
    }
    if ldrubc {
        for k in 0..=nlev {
            psdvbc[k] = psdiv[k] - pevt_val;
        }
    } else {
        psdvbc.copy_from_slice(psdiv);
    }
    evel[0] = 0.0;
    let psdiv_bot = psdiv[nlev];
    for k in 1..nlev {
        evel[k] = bk[k] * psdiv_bot - psdiv[k];
    }
    evel[nlev] = 0.0;
    if ldrubc {
        for k in 0..=nlev {
            evel[k] += (1.0 - bk[k]) * pevt_val;
        }
    }
    for k in 0..nlev {
        let vp_k = u[k] * prel + v[k] * prem;
        let vv = rtgr[k] * vp_k
            - rdelp[k] * alph[k] * vdelb[k] * vp_k
            - alph[k] * div[k]
            - rdelp[k] * psdvbc[k] * lnpr[k];
        vvel[k] = vv;
        omega[k] = vv * presf[k];
    }
    Ok(-psdvbc[nlev])
}

/// Compute all 7 CY49R1 `GPCTY` continuity fields in one cache-tiled pass with explicit [`HybridDynamicsConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gpcty_batch_with_constants<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    u: &[T],
    v: &[T],
    div: &[T],
    prel: &[T],
    prem: &[T],
    pevt: Option<&[T]>,
    dphycty: Option<&[T]>,
    ldrubc: bool,
    hd_constants: &HybridDynamicsConstants,
) -> Result<GpctyResult<T>> {
    let (ncol, nlev) = validate_hybrid_setup(ak, bk, ps, "gpcty")?;
    let top_pressure = hd_constants.effective_top_pressure()?;
    let total = ncol * nlev;
    let nlev_h = nlev + 1;

    check_batch!(total, u, v, div);
    check_batch!(ncol, prel, prem);
    if ldrubc && pevt.is_none() {
        return Err(FullposError::InvalidArgument(
            "gpcty requires pevt when ldrubc is true".to_string(),
        ));
    }
    if let Some(p) = pevt {
        check_len_and_finite(p, ncol, "pevt")?;
    }
    if let Some(dph) = dphycty {
        check_len_and_finite(dph, total, "dphycty")?;
    }

    let (vdelb, vc) = build_vdelb_vc(ak, bk);
    let has_zero_top = resolve_has_zero_top(ak[0], bk[0], ps, top_pressure);
    let ndlnpr = hd_constants.ndlnpr;
    let prefix = HybridDynTopPrefix::build(
        ak,
        bk,
        &vdelb,
        &vc,
        has_zero_top,
        top_pressure,
        ndlnpr,
        true,
        DEFAULT_RCVD_OVER_RD,
    )?;

    let mut evel = vec![T::ZERO; ncol * nlev_h];
    let mut vvel = vec![T::ZERO; total];
    let mut omega = vec![T::ZERO; total];
    let mut psdiv = vec![T::ZERO; ncol * nlev_h];
    let mut psdvbc = vec![T::ZERO; ncol * nlev_h];
    let mut divdp = vec![T::ZERO; total];
    let mut dps_dt = vec![T::ZERO; ncol];

    let tiles = make_out_tiles(
        [
            &mut evel,
            &mut vvel,
            &mut omega,
            &mut psdiv,
            &mut psdvbc,
            &mut divdp,
            &mut dps_dt,
        ],
        [nlev_h, nlev, nlev, nlev_h, nlev_h, nlev, 1],
        ncol,
    );

    dispatch_tile_work(
        total,
        tiles,
        |(col_off, tn, [ev_t, vv_t, om_t, psd_t, psb_t, ddp_t, dps_t])| {
            let mut hydro = HydroColScratch::new(nlev);
            hydro.init_prefix(&prefix);
            let mut w_psd = vec![0.0_f64; nlev_h];
            for lj in 0..tn {
                let j = col_off + lj;
                let (fg, ff, fh) = (j * nlev, lj * nlev, lj * nlev_h);
                hydro.compute_col_with_prefix(
                    ak,
                    bk,
                    &vdelb,
                    &vc,
                    ps[j],
                    has_zero_top,
                    top_pressure,
                    ndlnpr,
                    DEFAULT_RCVD_OVER_RD,
                    &prefix,
                )?;
                let (pl_j, pm_j) = (prel[j].to_f64(), prem[j].to_f64());
                let pevt_val = if ldrubc {
                    pevt.map_or(0.0, |p| p[j].to_f64())
                } else {
                    0.0
                };
                w_psd[0] = 0.0;
                for k in 0..nlev {
                    let gi = fg + k;
                    let vp_k = u[gi].to_f64() * pl_j + v[gi].to_f64() * pm_j;
                    let mut dd = div[gi].to_f64() * hydro.delp[k] + vdelb[k] * vp_k;
                    if let Some(dph) = dphycty {
                        dd -= dph[gi].to_f64() * hydro.delp[k];
                    }
                    ddp_t[ff + k] = T::from_f64(dd);
                    w_psd[k + 1] = w_psd[k] + dd;
                }
                let psdiv_bot = w_psd[nlev];
                for k in 0..=nlev {
                    let psb_k = if ldrubc {
                        w_psd[k] - pevt_val
                    } else {
                        w_psd[k]
                    };
                    let base = if k == 0 || k == nlev {
                        0.0
                    } else {
                        bk[k] * psdiv_bot - w_psd[k]
                    };
                    let ev = if ldrubc {
                        base + (1.0 - bk[k]) * pevt_val
                    } else {
                        base
                    };
                    psd_t[fh + k] = T::from_f64(w_psd[k]);
                    psb_t[fh + k] = T::from_f64(psb_k);
                    ev_t[fh + k] = T::from_f64(ev);
                }
                for k in 0..nlev {
                    let gi = fg + k;
                    let vp_k = u[gi].to_f64() * pl_j + v[gi].to_f64() * pm_j;
                    let psb_k = if ldrubc {
                        w_psd[k] - pevt_val
                    } else {
                        w_psd[k]
                    };
                    let vv = hydro.rtgr[k] * vp_k
                        - hydro.rdelp[k] * hydro.alph[k] * vdelb[k] * vp_k
                        - hydro.alph[k] * div[gi].to_f64()
                        - hydro.rdelp[k] * psb_k * hydro.lnpr[k];
                    vv_t[ff + k] = T::from_f64(vv);
                    om_t[ff + k] = T::from_f64(vv * hydro.presf[k]);
                }
                dps_t[lj] = T::from_f64(-if ldrubc {
                    psdiv_bot - pevt_val
                } else {
                    psdiv_bot
                });
            }
            Ok(())
        },
    )?;

    Ok(GpctyResult {
        ncol,
        nlev,
        evel,
        vvel,
        omega,
        psdiv,
        psdvbc,
        divdp,
        dps_dt,
    })
}

/// Convenience wrapper for [`gpcty_batch_with_constants`] using default [`HybridDynamicsConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gpcty<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    u: &[T],
    v: &[T],
    div: &[T],
    prel: &[T],
    prem: &[T],
    pevt: Option<&[T]>,
    dphycty: Option<&[T]>,
    ldrubc: bool,
) -> Result<GpctyResult<T>> {
    gpcty_batch_with_constants(
        ak,
        bk,
        ps,
        u,
        v,
        div,
        prel,
        prem,
        pevt,
        dphycty,
        ldrubc,
        &HybridDynamicsConstants::default(),
    )
}

// ---------------------------------------------------------------------------
// GPPWC & GPTCO3 (Cumulative & Total Column Tracer Mass)
// ---------------------------------------------------------------------------

#[inline]
fn gppwc_col_inner(
    q: &[f64],
    coord: &[f64],
    g: f64,
    pwch: &mut [f64],
    from_presh: bool,
    op: &str,
) -> Result<()> {
    let nlev = q.len();
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{op} requires nlev >= 1"
        )));
    }
    let zrgi = check_gravity(g, op)?;
    check_dims!(nlev + 1, pwch);
    check_dims!(if from_presh { nlev + 1 } else { nlev }, coord);
    pwch[0] = 0.0;
    for k in 0..nlev {
        let dp = if from_presh {
            coord[k + 1] - coord[k]
        } else {
            coord[k]
        };
        if !dp.is_finite() || dp < 0.0 {
            return Err(FullposError::NumericalError(format!(
                "{op}: invalid layer thickness at level {k}: {dp}"
            )));
        }
        pwch[k + 1] = pwch[k] + q[k] * dp * zrgi;
    }
    Ok(())
}

/// Compute CY49R1 `GPPWC` cumulative top-down column tracer mass [kg m-2] from explicit half-level
/// pressures `presh` `(nlev + 1)` for a single column.
#[inline]
pub fn gppwc_presh_col(q: &[f64], presh: &[f64], g: f64, pwch: &mut [f64]) -> Result<()> {
    gppwc_col_inner(q, presh, g, pwch, true, "gppwc_presh_col")
}

/// Compute CY49R1 `GPPWC` cumulative top-down column tracer mass [kg m-2] from explicit layer
/// pressure thicknesses `delp` `(nlev)` for a single column.
#[inline]
pub fn gppwc_delp_col(q: &[f64], delp: &[f64], g: f64, pwch: &mut [f64]) -> Result<()> {
    gppwc_col_inner(q, delp, g, pwch, false, "gppwc_delp_col")
}

/// Compute CY49R1 `GPTCO3` total column tracer mass [kg m-2] from explicit `delp` `(nlev)` for one column.
#[inline]
pub fn gptco3_delp_col(o3: &[f64], delp: &[f64], g: f64) -> Result<f64> {
    let nlev = o3.len();
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "gptco3_delp_col requires nlev >= 1".to_string(),
        ));
    }
    let zrgi = check_gravity(g, "gptco3_delp_col")?;
    check_dims!(nlev, delp);
    let mut acc = 0.0_f64;
    for k in 0..nlev {
        let dp = delp[k];
        if !dp.is_finite() || dp < 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gptco3_delp_col: invalid delp at level {k}: {dp}"
            )));
        }
        acc += o3[k] * dp * zrgi;
    }
    Ok(acc)
}

fn tracer_explicit_impl<T: FullposFloat, C: ThermoConstSource>(
    tracer: &[T],
    coord: &[T],
    ncol: usize,
    nlev: usize,
    tc: C,
    from_presh: bool,
) -> Result<Vec<T>> {
    let op = if from_presh {
        "gppwc_presh"
    } else {
        "gptco3_delp"
    };
    let total = validate_positive_dims(ncol, nlev, op)?;
    let nlev_h = nlev + 1;
    let coord_len = if from_presh { ncol * nlev_h } else { total };
    check_len_and_finite(tracer, total, "tracer")?;
    check_len_and_finite(coord, coord_len, if from_presh { "presh" } else { "delp" })?;

    let zrgi = 1.0 / tc.g();
    let out_stride = if from_presh { nlev_h } else { 1 };
    let mut out = vec![T::ZERO; ncol * out_stride];
    let tiles = make_out_tiles([&mut out], [out_stride], ncol);

    dispatch_tile_work(total, tiles, |(col_off, tn, [out_t])| {
        for lj in 0..tn {
            let j = col_off + lj;
            let tr_col = &tracer[j * nlev..(j + 1) * nlev];
            let mut acc = 0.0_f64;
            if from_presh {
                let ph_col = &coord[j * nlev_h..(j + 1) * nlev_h];
                let out_col = &mut out_t[lj * nlev_h..(lj + 1) * nlev_h];
                out_col[0] = T::ZERO;
                for k in 0..nlev {
                    let dp = ph_col[k + 1].to_f64() - ph_col[k].to_f64();
                    if !dp.is_finite() || dp < 0.0 {
                        return Err(FullposError::NumericalError(format!(
                            "{op}: invalid dp at level {k}: {dp}"
                        )));
                    }
                    acc += tr_col[k].to_f64() * dp * zrgi;
                    out_col[k + 1] = T::from_f64(acc);
                }
            } else {
                let d_col = &coord[j * nlev..(j + 1) * nlev];
                for k in 0..nlev {
                    let dp = d_col[k].to_f64();
                    if !dp.is_finite() || dp < 0.0 {
                        return Err(FullposError::NumericalError(format!(
                            "{op}: invalid delp at level {k}: {dp}"
                        )));
                    }
                    acc += tr_col[k].to_f64() * dp * zrgi;
                }
                out_t[lj] = T::from_f64(acc);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Compute CY49R1 `GPPWC` cumulative top-down column tracer mass [kg m-2] from explicit `presh` `(ncol, nlev + 1)`.
pub fn gppwc_presh_batch_with_constants<T: FullposFloat>(
    q: &[T],
    presh: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    with_thermo!(constants, tc => tracer_explicit_impl(q, presh, ncol, nlev, tc, true))
}

/// Convenience wrapper for [`gppwc_presh_batch_with_constants`] using default constants.
pub fn gppwc_presh<T: FullposFloat>(
    q: &[T],
    presh: &[T],
    ncol: usize,
    nlev: usize,
) -> Result<Vec<T>> {
    gppwc_presh_batch_with_constants(q, presh, ncol, nlev, &ThermodynamicConstants::default())
}

fn tracer_hybrid_impl<T: FullposFloat, C: ThermoConstSource>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    tracer: &[T],
    tc: C,
    cumulative: bool,
) -> Result<Vec<T>> {
    let op = if cumulative {
        "gppwc_hybrid"
    } else {
        "gptco3_hybrid"
    };
    let (ncol, nlev) = validate_hybrid_setup(ak, bk, ps, op)?;
    let total = ncol * nlev;
    let nlev_h = nlev + 1;
    check_len_and_finite(tracer, total, "tracer")?;

    let zrgi = 1.0 / tc.g();
    let out_stride = if cumulative { nlev_h } else { 1 };
    let mut out = vec![T::ZERO; ncol * out_stride];
    let tiles = make_out_tiles([&mut out], [out_stride], ncol);

    dispatch_tile_work(total, tiles, |(col_off, tn, [out_t])| {
        for lj in 0..tn {
            let j = col_off + lj;
            let p_s = ps[j];
            let tr_col = &tracer[j * nlev..(j + 1) * nlev];
            let mut acc = 0.0_f64;
            let mut p_prev = ak[0] + bk[0] * p_s;
            let mut dst = if cumulative {
                let s = &mut out_t[lj * nlev_h..(lj + 1) * nlev_h];
                s[0] = T::ZERO;
                Some(s)
            } else {
                None
            };
            for k in 0..nlev {
                let p_next = ak[k + 1] + bk[k + 1] * p_s;
                let dp = p_next - p_prev;
                if !dp.is_finite() || dp < 0.0 {
                    return Err(FullposError::NumericalError(format!(
                        "{op}: invalid hybrid layer pressure thickness at level {k}: {dp}"
                    )));
                }
                acc += tr_col[k].to_f64() * dp * zrgi;
                if let Some(ref mut s) = dst {
                    s[k + 1] = T::from_f64(acc);
                }
                p_prev = p_next;
            }
            if !cumulative {
                out_t[lj] = T::from_f64(acc);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Compute CY49R1 `GPPWC` cumulative top-down column tracer mass [kg m-2] on hybrid `(ak, bk, ps)` levels.
pub fn gppwc_hybrid_batch_with_constants<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    q: &[T],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    with_thermo!(constants, tc => tracer_hybrid_impl(ak, bk, ps, q, tc, true))
}

/// Convenience wrapper for [`gppwc_hybrid_batch_with_constants`] using default constants.
pub fn gppwc_hybrid<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    q: &[T],
) -> Result<Vec<T>> {
    gppwc_hybrid_batch_with_constants(ak, bk, ps, q, &ThermodynamicConstants::default())
}

/// Compute CY49R1 `GPTCO3` total column ozone/tracer mass [kg m-2] from explicit `delp` `(ncol, nlev)`.
pub fn gptco3_delp_batch_with_constants<T: FullposFloat>(
    o3: &[T],
    delp: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    with_thermo!(constants, tc => tracer_explicit_impl(o3, delp, ncol, nlev, tc, false))
}

/// Convenience wrapper for [`gptco3_delp_batch_with_constants`] using default constants.
pub fn gptco3_delp<T: FullposFloat>(
    o3: &[T],
    delp: &[T],
    ncol: usize,
    nlev: usize,
) -> Result<Vec<T>> {
    gptco3_delp_batch_with_constants(o3, delp, ncol, nlev, &ThermodynamicConstants::default())
}

/// Compute CY49R1 `GPTCO3` total column ozone/tracer mass [kg m-2] on hybrid `(ak, bk, ps)` levels.
pub fn gptco3_hybrid_batch_with_constants<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    o3: &[T],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    with_thermo!(constants, tc => tracer_hybrid_impl(ak, bk, ps, o3, tc, false))
}

/// Convenience wrapper for [`gptco3_hybrid_batch_with_constants`] using default constants.
pub fn gptco3_hybrid<T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    o3: &[T],
) -> Result<Vec<T>> {
    gptco3_hybrid_batch_with_constants(ak, bk, ps, o3, &ThermodynamicConstants::default())
}

// ---------------------------------------------------------------------------
// Tier 3: O(ncol) Streaming Column Tracer Accumulator (GPPWC / GPTCO3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum TracerCoord {
    Hybrid {
        ak: Vec<f64>,
        bk: Vec<f64>,
        ps: Vec<f64>,
    },
    Delp,
}

/// Bounded-memory `O(ncol)` out-of-core streaming accumulator for CY49R1 `GPPWC` and `GPTCO3`.
#[derive(Debug, Clone)]
pub struct StreamingColumnTracerAccumulator {
    ncol: usize,
    nlev: usize,
    coord: TracerCoord,
    constants: ThermodynamicConstants,
    input_itemsize: usize,
    levels_accumulated: usize,
    acc: Vec<f64>,
    consumed: bool,
}

impl StreamingColumnTracerAccumulator {
    fn new_inner(
        ncol: usize,
        nlev: usize,
        coord: TracerCoord,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        if !matches!(input_itemsize, 4 | 8) {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingColumnTracerAccumulator input_itemsize must be 4 or 8, got {input_itemsize}"
            )));
        }
        Ok(Self {
            ncol,
            nlev,
            coord,
            constants,
            input_itemsize,
            levels_accumulated: 0,
            acc: vec![0.0; ncol],
            consumed: false,
        })
    }

    /// Construct a hybrid-coordinate [`StreamingColumnTracerAccumulator`].
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        let (ncol, nlev) = validate_hybrid_setup(ak, bk, ps, "StreamingColumnTracerAccumulator")?;
        Self::new_inner(
            ncol,
            nlev,
            TracerCoord::Hybrid {
                ak: ak.to_vec(),
                bk: bk.to_vec(),
                ps: ps.to_vec(),
            },
            constants,
            input_itemsize,
        )
    }

    /// Construct an explicit-`delp` [`StreamingColumnTracerAccumulator`].
    pub fn new_delp(
        ncol: usize,
        nlev: usize,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        validate_positive_dims(ncol, nlev, "StreamingColumnTracerAccumulator")?;
        Self::new_inner(ncol, nlev, TracerCoord::Delp, constants, input_itemsize)
    }

    #[inline]
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    #[inline]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    #[inline]
    pub fn levels_accumulated(&self) -> usize {
        self.levels_accumulated
    }

    fn run_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        tracer_chunk: &[T],
        delp_chunk: Option<&[T]>,
        emit_pwch: bool,
    ) -> Result<Vec<T>> {
        ensure_not_consumed(self.consumed)?;
        if k_start != self.levels_accumulated || k_start >= k_stop || k_stop > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid contiguous chunk [{k_start}, {k_stop}) at levels_accumulated={} (nlev={})",
                self.levels_accumulated, self.nlev
            )));
        }
        let chunk_nlev = k_stop - k_start;
        let expected = self.ncol * chunk_nlev;
        check_len_and_finite(tracer_chunk, expected, "tracer_chunk")?;
        match (&self.coord, delp_chunk) {
            (TracerCoord::Hybrid { .. }, Some(_)) => {
                return Err(FullposError::InvalidArgument(
                    "hybrid-mode StreamingColumnTracerAccumulator does not accept delp_chunk"
                        .to_string(),
                ));
            }
            (TracerCoord::Delp, None) => {
                return Err(FullposError::InvalidArgument(
                    "delp-mode StreamingColumnTracerAccumulator requires delp_chunk".to_string(),
                ));
            }
            (TracerCoord::Delp, Some(dp)) => {
                check_len_and_finite(dp, expected, "delp_chunk")?;
                for j in 0..self.ncol {
                    let dp_col = &dp[j * chunk_nlev..(j + 1) * chunk_nlev];
                    for (lk, &v) in dp_col.iter().enumerate() {
                        let d = v.to_f64();
                        if !d.is_finite() || d < 0.0 {
                            return Err(FullposError::NumericalError(format!(
                                "StreamingColumnTracerAccumulator: invalid dp at level {}: {d}",
                                k_start + lk
                            )));
                        }
                    }
                }
            }
            (TracerCoord::Hybrid { ak, bk, ps }, None) => {
                for &p_s in ps {
                    let mut p_prev = ak[k_start] + bk[k_start] * p_s;
                    for lk in 0..chunk_nlev {
                        let kg = k_start + lk;
                        let p_next = if kg + 1 == self.nlev {
                            p_s
                        } else {
                            ak[kg + 1] + bk[kg + 1] * p_s
                        };
                        let d = p_next - p_prev;
                        if !d.is_finite() || d < 0.0 {
                            return Err(FullposError::NumericalError(format!(
                                "StreamingColumnTracerAccumulator: invalid dp at level {}: {d}",
                                kg
                            )));
                        }
                        p_prev = p_next;
                    }
                }
            }
        }

        let include_top = emit_pwch && k_start == 0;
        let out_nlev = if emit_pwch {
            chunk_nlev + usize::from(include_top)
        } else {
            0
        };
        let mut out = if emit_pwch {
            vec![T::ZERO; self.ncol * out_nlev]
        } else {
            Vec::new()
        };
        let zrgi = 1.0 / self.constants.g;
        let nlev = self.nlev;
        let coord = &self.coord;
        let acc_tiles = make_out_tiles([&mut self.acc], [1], self.ncol);
        let out_tiles = make_out_tiles([&mut out], [out_nlev], self.ncol);
        let tiles: Vec<_> = acc_tiles
            .into_iter()
            .zip(out_tiles)
            .map(|((col_off, tn, [acc_t]), (_, _, [out_t]))| (col_off, tn, acc_t, out_t))
            .collect();

        dispatch_tile_work(expected, tiles, |(col_off, tn, acc_t, out_t)| {
            let offset = usize::from(include_top);
            for lj in 0..tn {
                let j = col_off + lj;
                let tr_col = &tracer_chunk[j * chunk_nlev..(j + 1) * chunk_nlev];
                let mut acc_val = acc_t[lj];
                let mut dst = if emit_pwch {
                    let s = &mut out_t[lj * out_nlev..(lj + 1) * out_nlev];
                    if include_top {
                        s[0] = T::ZERO;
                    }
                    Some(s)
                } else {
                    None
                };
                let mut step = |lk: usize, dp: f64| -> Result<()> {
                    if !dp.is_finite() || dp < 0.0 {
                        return Err(FullposError::NumericalError(format!(
                            "StreamingColumnTracerAccumulator: invalid dp at level {}: {dp}",
                            k_start + lk
                        )));
                    }
                    acc_val += tr_col[lk].to_f64() * dp * zrgi;
                    if let Some(ref mut s) = dst {
                        s[offset + lk] = T::from_f64(acc_val);
                    }
                    Ok(())
                };
                match coord {
                    TracerCoord::Hybrid { ak, bk, ps } => {
                        let p_s = ps[j];
                        let mut p_prev = ak[k_start] + bk[k_start] * p_s;
                        for lk in 0..chunk_nlev {
                            let kg = k_start + lk;
                            let p_next = if kg + 1 == nlev {
                                p_s
                            } else {
                                ak[kg + 1] + bk[kg + 1] * p_s
                            };
                            step(lk, p_next - p_prev)?;
                            p_prev = p_next;
                        }
                    }
                    TracerCoord::Delp => {
                        let dp = delp_chunk.ok_or_else(|| {
                            FullposError::InvalidArgument(
                                "StreamingColumnTracerAccumulator: missing delp_chunk for Delp mode"
                                    .to_string(),
                            )
                        })?;
                        let dp_col = &dp[j * chunk_nlev..(j + 1) * chunk_nlev];
                        for lk in 0..chunk_nlev {
                            step(lk, dp_col[lk].to_f64())?;
                        }
                    }
                }
                acc_t[lj] = acc_val;
            }
            Ok(())
        })?;

        self.levels_accumulated = k_stop;
        Ok(out)
    }

    /// Accumulate a contiguous top-down hybrid chunk `[k_start, k_stop)` `(ncol, k_stop - k_start)` in `O(ncol)` RAM.
    pub fn update_hybrid_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        tracer_chunk: &[T],
    ) -> Result<()> {
        let _ = self.run_chunk(k_start, k_stop, tracer_chunk, None, false)?;
        Ok(())
    }

    /// Accumulate a contiguous top-down explicit-`delp` chunk `[k_start, k_stop)` in `O(ncol)` RAM.
    pub fn update_delp_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        tracer_chunk: &[T],
        delp_chunk: &[T],
    ) -> Result<()> {
        let _ = self.run_chunk(k_start, k_stop, tracer_chunk, Some(delp_chunk), false)?;
        Ok(())
    }

    /// Advance across hybrid chunk `[k_start, k_stop)` and return that chunk's cumulative `pwch`
    /// slab `(ncol, chunk_nlev + usize::from(k_start == 0))` [kg m-2].
    pub fn update_hybrid_chunk_pwch<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        tracer_chunk: &[T],
    ) -> Result<Vec<T>> {
        self.run_chunk(k_start, k_stop, tracer_chunk, None, true)
    }

    /// Advance across explicit-`delp` chunk `[k_start, k_stop)` and return that chunk's cumulative
    /// `pwch` slab `(ncol, chunk_nlev + usize::from(k_start == 0))` [kg m-2].
    pub fn update_delp_chunk_pwch<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        tracer_chunk: &[T],
        delp_chunk: &[T],
    ) -> Result<Vec<T>> {
        self.run_chunk(k_start, k_stop, tracer_chunk, Some(delp_chunk), true)
    }
}

impl StreamingAccumulator for StreamingColumnTracerAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let coord_bytes = match &self.coord {
            TracerCoord::Hybrid { ak, bk, ps } => {
                ((ak.len() + bk.len() + ps.len()) * std::mem::size_of::<f64>()) as u64
            }
            TracerCoord::Delp => 0,
        };
        let state_bytes = (self.ncol as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_add(coord_bytes);
        let n_inputs: u64 = match self.coord {
            TracerCoord::Hybrid { .. } => 1,
            TracerCoord::Delp => 2,
        };
        let per_level_input_bytes = n_inputs
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
        let threads = fullpos_core::active_rayon_threads().max(1) as u64;
        let tile_scratch_bytes = threads
            .saturating_mul(STREAM_TILE_COLS as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64);
        StreamingMemoryEstimate::new(
            self.ncol,
            self.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }

    fn reset(&mut self) {
        reset_vec_with(&mut self.acc, self.ncol, 0.0);
        self.levels_accumulated = 0;
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        Ok(self.acc.clone())
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if consume {
            self.consumed = true;
            Ok(take_or_clone_vec(&mut self.acc, true))
        } else {
            Ok(self.acc.clone())
        }
    }
}

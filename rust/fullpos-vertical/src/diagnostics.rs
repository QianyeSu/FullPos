//! Authentic ECMWF OpenIFS CY49R1 vertical thermodynamic & dynamic diagnostics.
//!
//! Ported verbatim from `extern/fullpos/upstream/arpifs/`:
//! - `pp_obs/seapre.F90` — `SEAPRE`: search model level matching a pressure through standard atmosphere
//! - `pp_obs/troplev.F90` — `TROPLEV`: Simmons–Bechtold thermal / humidity tropopause (+ WMO 2 K/km thermal tropopause)
//! - `pp_obs/ppvvel.F90` — `PPVVEL`: pressure vertical velocity `omega` / `etadot` interpolation (+ hydrostatic `omega <-> w`)
//! - `pp_obs/ppthpw.F90` — `PPTHPW`: Geleyn/Marquet irreversible moist-adiabatic wet-bulb potential temperature `theta_w`
//! - `fullpos/fpcincape.F90`, `fullpos/fpcica.F90` — `FPCINCAPE` / `FPCICA`: CAPE, CIN, LCL, LFC, EL, `TCVS`, `MLCAPE`
//!   (with zero-precision-loss 4-parcel lockstep SIMD acceleration for undiluted `MUCAPE`/`MU+CLS`/`MUMLCAPE`)
//! - `fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90` — `FPSTRMM` / `FPSRH`: storm motion (+ Bunkers right/left) & storm-relative helicity
//! - `fullpos/fpsaturcap.F90` — `FPSATURCAP`: cap specific humidity to `[0, q_sat(T, P)]` via `FOEEWM`
//! - `adiab/gpept.F90` — `GPEPT`: saturated equivalent potential temperature `theta_e`
//! - `adiab/gpiet.F90` — `GPIET`: isobaric equivalent potential temperature `theta_e`
//! - `adiab/ctvtot.F90` — `CTVTOT`: virtual temperature to temperature (`Tv -> T`) and inverse (`T -> Tv`)
//!
//! All batched kernels run in **256-column cache-resident tiles** (`VERTICAL_TILE_COLS = 256`),
//! support native `f32`/`f64`, release the GIL cleanly from PyO3, and parallelize via `rayon`.

use fullpos_core::constants::{RATM, RCS, RESTT, RLMLT, VP00};
use fullpos_core::error::{FullposError, Result};
use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_2, par_chunks_mut_with_scratch, par_for_each_vec_with_scratch,
    try_par_chunks_mut_3, try_par_for_each_vec,
};
use fullpos_core::{
    eval_troplev_stability_hit, troplev_stability_col, FloatSliceRef, FullposFloat,
};

use crate::col_buf::{ColBuf, FloatSliceIn};
use crate::constants::{
    default_custom_thermo, resolve_custom_thermo, CustomThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use crate::fast_math::{fast_exp_f64, fast_foew_and_fodlew_f64_with_tc, fast_ln_f64, foqs_with_tc};
use crate::hydrostatic::{
    compute_pp_pressures_col_with_prefix, gpgeo_col, gphpre_col_with_prefix, gprcp_point_with,
    prepare_gphpre_batch_tolerant, validate_hybrid_ab, HybridTopPrefix,
};
use crate::pp_chain::{
    foeewm_cy49r1_with_tc, ppflev_point, ppintp_point, should_parallelize, validate_batch_common,
    PpBracketPoint, PpColTables,
};
use crate::stream_state::{
    copy_ordered_f64, orient_hybrid_ab, prepare_hybrid_geom_tolerant_checked,
    tolerant_surface_pressure_bounds, validate_hybrid_coeffs, validate_hybrid_monotonicity_range,
    validate_surface_pressures,
};

#[inline]
fn resolve_fast_custom_thermo(constants: &ThermodynamicConstants) -> Result<CustomThermo> {
    if constants.is_default() {
        Ok(default_custom_thermo())
    } else {
        constants.into_custom()
    }
}

#[derive(Clone, Copy)]
enum PressureCoordMode<'a> {
    Pres1D(&'a [f64]),
    Pres2D(&'a [f64]),
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
    },
}

impl<'a> PressureCoordMode<'a> {
    #[inline]
    fn from_flag(pressure: &'a [f64], pressure_is_1d: bool) -> Self {
        if pressure_is_1d {
            Self::Pres1D(pressure)
        } else {
            Self::Pres2D(pressure)
        }
    }
}

#[inline]
fn validate_pressure_mode_dims(
    p_mode: PressureCoordMode<'_>,
    ncol: usize,
    nlev: usize,
    caller: &str,
    check_positive: bool,
) -> Result<()> {
    let total = ncol * nlev;
    match p_mode {
        PressureCoordMode::Pres1D(p) | PressureCoordMode::Pres2D(p) => {
            let expected_p = if matches!(p_mode, PressureCoordMode::Pres1D(_)) {
                nlev
            } else {
                total
            };
            if p.len() != expected_p {
                return Err(FullposError::dim_mismatch(
                    format!("pressure length {expected_p}"),
                    p.len().to_string(),
                ));
            }
            if check_positive {
                for &pv in p {
                    if !pv.is_finite() || pv <= 0.0 {
                        return Err(FullposError::InvalidArgument(format!(
                            "{caller}: pressure must be positive and finite, got {pv}"
                        )));
                    }
                }
            }
        }
        PressureCoordMode::Hybrid { ak, bk, ps } => {
            let ab_nlev = validate_hybrid_ab(ak, bk, 1)?;
            if ab_nlev != nlev {
                return Err(FullposError::dim_mismatch(
                    format!("ak/bk half levels = {}", nlev + 1),
                    ak.len().to_string(),
                ));
            }
            if ps.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("ps length {ncol}"),
                    ps.len().to_string(),
                ));
            }
            validate_hybrid_coeffs(ak, bk, nlev)?;
            let ((ps_min, ps_max), _) = tolerant_surface_pressure_bounds(ps, ncol)?;
            let _ = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;
        }
    }
    Ok(())
}

#[inline(always)]
fn is_f32_type<T: FullposFloat>() -> bool {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        true
    } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        false
    } else {
        unreachable!("FullposFloat is only implemented for f32 and f64")
    }
}

/// Type-erased owned output buffer (`Vec<f32>` or `Vec<f64>`), zero-copy converted back to `Vec<T>`.
enum FloatVecOut {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl FloatVecOut {
    #[inline]
    fn zeroed(len: usize, is_f32: bool) -> Self {
        if is_f32 {
            Self::F32(vec![0.0_f32; len])
        } else {
            Self::F64(vec![0.0_f64; len])
        }
    }

    #[inline]
    fn into_vec<T: FullposFloat>(self) -> Result<Vec<T>> {
        let mut out = Vec::<T>::new();
        let out_any: &mut dyn std::any::Any = &mut out;
        match self {
            Self::F32(v) => {
                let dst = out_any.downcast_mut::<Vec<f32>>().ok_or_else(|| {
                    FullposError::InvalidArgument("FloatVecOut::F32 downcast mismatch".to_string())
                })?;
                *dst = v;
            }
            Self::F64(v) => {
                let dst = out_any.downcast_mut::<Vec<f64>>().ok_or_else(|| {
                    FullposError::InvalidArgument("FloatVecOut::F64 downcast mismatch".to_string())
                })?;
                *dst = v;
            }
        }
        Ok(out)
    }

    #[inline]
    fn as_mut_slice(&mut self) -> FloatSliceOut<'_> {
        match self {
            Self::F32(v) => FloatSliceOut::F32(v.as_mut_slice()),
            Self::F64(v) => FloatSliceOut::F64(v.as_mut_slice()),
        }
    }
}

/// Type-erased mutable tile slice (`&mut [f32]` or `&mut [f64]`).
enum FloatSliceOut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl FloatSliceOut<'_> {
    #[inline(always)]
    fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline(always)]
    fn set_f64(&mut self, idx: usize, val: f64) {
        match self {
            Self::F32(s) => s[idx] = val as f32,
            Self::F64(s) => s[idx] = val,
        }
    }

    #[inline(always)]
    fn write_slice_from_f64(&mut self, start: usize, src: &[f64]) {
        match self {
            Self::F32(s) => {
                for (d, &v) in s[start..start + src.len()].iter_mut().zip(src.iter()) {
                    *d = v as f32;
                }
            }
            Self::F64(s) => {
                s[start..start + src.len()].copy_from_slice(src);
            }
        }
    }

    #[inline(always)]
    fn as_f64_out<'b>(
        &'b mut self,
        start: usize,
        len: usize,
        scratch: &'b mut ColBuf,
    ) -> &'b mut [f64] {
        match self {
            Self::F64(s) => &mut s[start..start + len],
            Self::F32(_) => scratch.as_mut_slice(len),
        }
    }

    #[inline(always)]
    fn commit_f64_out(&mut self, start: usize, len: usize, scratch: &ColBuf) {
        if let Self::F32(dst) = self {
            let src = scratch.as_slice(len);
            for (d, &v) in dst[start..start + len].iter_mut().zip(src.iter()) {
                *d = v as f32;
            }
        }
    }
}

fn dispatch_out_tiles<S: Send, F>(
    out: &mut FloatVecOut,
    parallel: bool,
    chunk_len: usize,
    tile_cols: usize,
    init_scratch: impl Fn() -> S + Sync + Send,
    run_tile: F,
) where
    F: Fn(&mut S, usize, FloatSliceOut<'_>) + Sync + Send,
{
    if parallel {
        match out {
            FloatVecOut::F32(v) => {
                par_chunks_mut_with_scratch(
                    v,
                    chunk_len,
                    true,
                    init_scratch,
                    |start, chunk, scratch| {
                        run_tile(
                            scratch,
                            (start / chunk_len) * tile_cols,
                            FloatSliceOut::F32(chunk),
                        );
                    },
                );
            }
            FloatVecOut::F64(v) => {
                par_chunks_mut_with_scratch(
                    v,
                    chunk_len,
                    true,
                    init_scratch,
                    |start, chunk, scratch| {
                        run_tile(
                            scratch,
                            (start / chunk_len) * tile_cols,
                            FloatSliceOut::F64(chunk),
                        );
                    },
                );
            }
        }
    } else {
        let mut scratch = init_scratch();
        run_tile(&mut scratch, 0, out.as_mut_slice());
    }
}

// ===========================================================================
// 0. OpenIFS CY49R1 `fcttrm.func.h` Thermodynamic Statement Functions
// ===========================================================================

/// Fortran `MAX(0.0_JPRB, SIGN(1.0_JPRB, x))` step function (`1.0` if `x >= 0.0`, else `0.0`).
#[inline]
pub(crate) fn fortran_step(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
use fullpos_core::thermo::fast_foew_f64;
pub(crate) use fullpos_core::thermo::fast_foew_f64_with_tc;
use fullpos_core::thermo::{
    fast_foew_and_fodlew_f64x4_with_tc, fast_foew_f64x4_with_tc, fodlew_with_tc, fodqs_with_tc,
    ln_foew_from_lnt_with_tc,
};
pub use fullpos_core::thermo::{
    fodlew, fodlew_with_constants, fodqs, fodqs_with_constants, foew, foew_with_constants, folh,
    folh_with_constants, foqs, foqs_with_constants, ln_foew_from_lnt,
    ln_foew_from_lnt_with_constants,
};

// ===========================================================================
// 1. `SEAPRE` (`pp_obs/seapre.F90`) — Search Pressure Level in Standard Profile
// ===========================================================================

/// Search corresponding 1-based model level index `KPARA` for target pressure `para` \[Pa\]
/// in a monotonic standard-atmosphere pressure profile `pstpre` \[Pa\] (`seapre.F90`).
///
/// Exact verbatim port of `pp_obs/seapre.F90:72-75`:
/// ```fortran
/// KPARA = KLEV
/// DO JLEV = KLEV, 1, -1
///   IF (PARA <= PSTPRE(JLEV)) KPARA = JLEV
/// ENDDO
/// ```
fn validate_strict_monotonic_positive_col(p: &[f64], caller: &str) -> Result<bool> {
    if p.is_empty() {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires at least one pressure level"
        )));
    }
    for (k, &v) in p.iter().enumerate() {
        if !v.is_finite() || v <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: pressure must be positive and finite at level {k}, got {v}"
            )));
        }
    }
    if p.len() == 1 {
        return Ok(false);
    }
    let desc = p[0] > p[p.len() - 1];
    if p[0] == p[p.len() - 1] {
        return Err(FullposError::InvalidArgument(format!(
            "{caller}: pressure levels must be strictly monotonic"
        )));
    }
    for k in 1..p.len() {
        let ok = if desc {
            p[k] < p[k - 1]
        } else {
            p[k] > p[k - 1]
        };
        if !ok {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: pressure levels must be strictly monotonic (index {k}: {} -> {})",
                p[k - 1],
                p[k]
            )));
        }
    }
    Ok(desc)
}

fn validate_monotonic_positive_pressures(
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    caller: &str,
) -> Result<Option<bool>> {
    let expected = if pressure_is_1d { nlev } else { ncol * nlev };
    if pressure.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected}"),
            pressure.len().to_string(),
        ));
    }
    if pressure_is_1d {
        Ok(Some(validate_strict_monotonic_positive_col(
            pressure, caller,
        )?))
    } else {
        for j in 0..ncol {
            let base = j * nlev;
            validate_strict_monotonic_positive_col(&pressure[base..base + nlev], caller)?;
        }
        Ok(None)
    }
}

#[inline]
fn copy_ordered_slice<'a>(src: &'a [f64], reversed: bool, buf: &'a mut Vec<f64>) -> &'a [f64] {
    if !reversed {
        return src;
    }
    buf.clear();
    buf.extend(src.iter().copied().rev());
    buf.as_slice()
}

#[inline]
fn seapre_with_order(para: f64, pstpre: &[f64], descending: bool) -> Result<usize> {
    if !para.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "seapre: target pressure must be finite, got {para}"
        )));
    }
    let klev = pstpre.len();
    if descending {
        let mut kpara = 1;
        for jlev in 1..=klev {
            if para <= pstpre[jlev - 1] {
                kpara = jlev;
            }
        }
        Ok(kpara)
    } else {
        let mut kpara = klev;
        for jlev in (1..=klev).rev() {
            if para <= pstpre[jlev - 1] {
                kpara = jlev;
            }
        }
        Ok(kpara)
    }
}

pub fn seapre(para: f64, pstpre: &[f64]) -> Result<usize> {
    let desc = validate_strict_monotonic_positive_col(pstpre, "seapre")?;
    seapre_with_order(para, pstpre, desc)
}

/// Batched `SEAPRE`: find 1-based model level indices for a slice of target pressures `para`.
pub fn seapre_batch(para: &[f64], pstpre: &[f64]) -> Result<Vec<i32>> {
    let desc = validate_strict_monotonic_positive_col(pstpre, "seapre_batch")?;
    let mut out = Vec::with_capacity(para.len());
    for &p in para {
        out.push(seapre_with_order(p, pstpre, desc)? as i32);
    }
    Ok(out)
}

/// Exact `GPHPRE` half/full-level pressure formula matching `gphpre` & `gprh_hybrid` bit-for-bit
/// (`presh[k] = ak[k] + bk[k] * ps`, `presf[k] = 0.5 * (presh[k] + presh[k + 1])`).
#[inline]
fn gphpre_presf_col(ak: &[f64], bk: &[f64], ps: f64, presh: &mut [f64], presf: &mut [f64]) {
    let nlev = presf.len();
    for k in 0..=nlev {
        presh[k] = ak[k] + bk[k] * ps;
    }
    for k in 0..nlev {
        presf[k] = 0.5 * (presh[k] + presh[k + 1]);
    }
}

/// Compute standard-atmosphere full-level pressures from hybrid `(ak, bk)` at `ps_ref`
/// (default `VP00 = 100000 Pa` or `101325 Pa`) and run `SEAPRE` on each target pressure.
pub fn seapre_hybrid(
    para: &[f64],
    ak: &[f64],
    bk: &[f64],
    ps_ref: Option<f64>,
) -> Result<Vec<i32>> {
    let nlev = validate_hybrid_ab(ak, bk, 1)?;
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let ps = ps_ref.unwrap_or(VP00);
    if !ps.is_finite() || ps <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "seapre_hybrid: reference surface pressure must be positive and finite, got {ps}"
        )));
    }
    if validate_hybrid_monotonicity_range(ak, bk, nlev, ps, ps)? {
        return Err(FullposError::InvalidArgument(
            "seapre_hybrid: hybrid half-level pressures must be strictly ascending top-down"
                .to_string(),
        ));
    }
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    gphpre_presf_col(ak, bk, ps, &mut presh, &mut presf);
    seapre_batch(para, &presf)
}

// ===========================================================================
// 2. `TROPLEV` (`pp_obs/troplev.F90`) + WMO (1957) Thermal Tropopause
// ===========================================================================

/// Verbatim single-column OpenIFS CY49R1 `TROPLEV` (`pp_obs/troplev.F90:77-104`).
///
/// Returns the 1-based model level index `KLTROP` (`1..=nlev`) closest to the tropopause
/// using either the Simmons–Bechtold lapse-rate / buoyancy-frequency (`N^2 = 2.5e-4 s-2`)
/// Configuration thresholds for OpenIFS `TROPLEV` and WMO thermal tropopause diagnosis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TropopauseConfig {
    pub wmo_lapse_rate: f64,
    pub wmo_p_min_pa: f64,
    pub wmo_p_max_pa: f64,
    pub wmo_check_depth_m: f64,
    pub troplev_n2_threshold: f64,
    pub troplev_p_min_pa: f64,
    pub troplev_p_max_pa: f64,
    pub troplev_q_min: f64,
    pub troplev_q_lower: f64,
    pub troplev_layer_depth_m: f64,
}

impl Default for TropopauseConfig {
    fn default() -> Self {
        Self {
            wmo_lapse_rate: 0.002,
            wmo_p_min_pa: 5_000.0,
            wmo_p_max_pa: 50_000.0,
            wmo_check_depth_m: 2_000.0,
            troplev_n2_threshold: 2.5e-4,
            troplev_p_min_pa: 7_000.0,
            troplev_p_max_pa: 50_000.0,
            troplev_q_min: 3.0e-6,
            troplev_q_lower: 5.0e-6,
            troplev_layer_depth_m: 600.0,
        }
    }
}

impl TropopauseConfig {
    /// Validate all tropopause lapse-rate, stability, humidity, and pressure bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.wmo_lapse_rate.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "wmo_lapse_rate must be finite, got {}",
                self.wmo_lapse_rate
            )));
        }
        if !self.wmo_p_min_pa.is_finite() || self.wmo_p_min_pa <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "wmo_p_min_pa must be positive and finite, got {}",
                self.wmo_p_min_pa
            )));
        }
        if !self.wmo_p_max_pa.is_finite() || self.wmo_p_max_pa <= self.wmo_p_min_pa {
            return Err(FullposError::InvalidArgument(format!(
                "wmo_p_max_pa ({}) must be finite and > wmo_p_min_pa ({})",
                self.wmo_p_max_pa, self.wmo_p_min_pa
            )));
        }
        if !self.wmo_check_depth_m.is_finite() || self.wmo_check_depth_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "wmo_check_depth_m must be positive and finite, got {}",
                self.wmo_check_depth_m
            )));
        }
        if !self.troplev_n2_threshold.is_finite() || self.troplev_n2_threshold <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "troplev_n2_threshold must be positive and finite, got {}",
                self.troplev_n2_threshold
            )));
        }
        if !self.troplev_p_min_pa.is_finite() || self.troplev_p_min_pa <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "troplev_p_min_pa must be positive and finite, got {}",
                self.troplev_p_min_pa
            )));
        }
        if !self.troplev_p_max_pa.is_finite() || self.troplev_p_max_pa <= self.troplev_p_min_pa {
            return Err(FullposError::InvalidArgument(format!(
                "troplev_p_max_pa ({}) must be finite and > troplev_p_min_pa ({})",
                self.troplev_p_max_pa, self.troplev_p_min_pa
            )));
        }
        if !self.troplev_q_min.is_finite() || self.troplev_q_min < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "troplev_q_min must be non-negative and finite, got {}",
                self.troplev_q_min
            )));
        }
        if !self.troplev_q_lower.is_finite() || self.troplev_q_lower < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "troplev_q_lower must be non-negative and finite, got {}",
                self.troplev_q_lower
            )));
        }
        if !self.troplev_layer_depth_m.is_finite() || self.troplev_layer_depth_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "troplev_layer_depth_m must be positive and finite, got {}",
                self.troplev_layer_depth_m
            )));
        }
        Ok(())
    }

    /// Apply legacy optional override parameters (`p_min_pa`, `p_max_pa`, `lapse_rate`) and validate.
    pub fn apply_legacy_overrides(
        &mut self,
        p_min_pa: Option<f64>,
        p_max_pa: Option<f64>,
        lapse_rate: Option<f64>,
    ) -> Result<()> {
        if let Some(p_min) = p_min_pa {
            self.wmo_p_min_pa = p_min;
        }
        if let Some(p_max) = p_max_pa {
            self.wmo_p_max_pa = p_max;
        }
        if let Some(lr) = lapse_rate {
            self.wmo_lapse_rate = lr;
        }
        self.validate()
    }
}

/// Compute `(ztm, zdtdz)` from precomputed `(zpmk, zpm)` on a `(k_up, k_lo)` layer (`KTROPTYPE = 4`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_troplev_wmo_layer_from_zpm(
    pk_up: f64,
    pk_lo: f64,
    t_up: f64,
    t_lo: f64,
    zpmk: f64,
    zpm: f64,
    rkappa: f64,
    rg: f64,
    rd: f64,
) -> (f64, f64) {
    let za = (t_up - t_lo) / (pk_up - pk_lo);
    let zb = t_lo - za * pk_lo;
    let ztm = za * zpmk + zb;
    let zdtdp = za * rkappa * if zpm > 0.0 { zpmk / zpm } else { 0.0 };
    let zdtdz = -rg * zdtdp * zpm / (rd * ztm);
    (ztm, zdtdz)
}

#[cold]
#[inline(never)]
fn pow_fallback(x: f64, e: f64) -> f64 {
    x.powf(e)
}

#[inline(always)]
fn fast_pow_pos(x: f64, e: f64) -> f64 {
    if x > 0.0 && x.is_finite() {
        fast_exp_f64(e * fast_ln_f64(x))
    } else {
        pow_fallback(x, e)
    }
}

/// Evaluate one layer `(k_up, k_lo)` for CY50R1 `TROPLEV` (`KTROPTYPE = 4`) WMO tropopause.
///
/// Returns `(zpmk, zpm, ztm, zdtdz)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_troplev_wmo_layer(
    pk_up: f64,
    pk_lo: f64,
    t_up: f64,
    t_lo: f64,
    rkappa: f64,
    inv_rkappa: f64,
    rg: f64,
    rd: f64,
) -> (f64, f64, f64, f64) {
    let zpmk = 0.5 * (pk_up + pk_lo);
    let zpm = fast_pow_pos(zpmk, inv_rkappa);
    let (ztm, zdtdz) =
        eval_troplev_wmo_layer_from_zpm(pk_up, pk_lo, t_up, t_lo, zpmk, zpm, rkappa, rg, rd);
    (zpmk, zpm, ztm, zdtdz)
}

/// Compute Reichler et al. (2003) continuous WMO tropopause crossing candidate `(z_cand, p_cand, t_cand)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_wmo_crossing_candidate(
    gamma: f64,
    z_mid: f64,
    lnp_mid: f64,
    prev_gamma: f64,
    prev_z_mid: f64,
    prev_lnp_mid: f64,
    gamma_wmo: f64,
    z_upper: f64,
    z_lower: f64,
    z_below: f64,
    t_upper: f64,
    t_lower: f64,
    t_below: f64,
    p_lower: f64,
    dz: f64,
    has_below: bool,
) -> (f64, f64, f64) {
    if prev_gamma.is_finite() && prev_gamma > gamma_wmo {
        let dgamma = prev_gamma - gamma;
        let w = if dgamma > 1.0e-12 {
            ((prev_gamma - gamma_wmo) / dgamma).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let z_c = (prev_z_mid + w * (z_mid - prev_z_mid)).clamp(z_lower.min(prev_z_mid), z_upper);
        let lnp_c = prev_lnp_mid + w * (lnp_mid - prev_lnp_mid);
        let t_c = if z_c >= z_lower {
            let frac = ((z_c - z_lower) / dz).clamp(0.0, 1.0);
            t_lower + frac * (t_upper - t_lower)
        } else if has_below {
            let dz_lo = z_lower - z_below;
            let frac = if dz_lo > 0.0 {
                ((z_c - z_below) / dz_lo).clamp(0.0, 1.0)
            } else {
                1.0
            };
            t_below + frac * (t_lower - t_below)
        } else {
            t_lower
        };
        (z_c, fast_exp_f64(lnp_c), t_c)
    } else {
        (z_lower, p_lower, t_lower)
    }
}

/// criterion (`humidity_mode == false`) or the humidity criterion (`humidity_mode == true`).
#[inline]
pub fn troplev_col(pt: &[f64], pq: Option<&[f64]>, presf: &[f64], humidity_mode: bool) -> usize {
    let thermo = default_custom_thermo();
    troplev_col_with_tc(
        pt,
        pq,
        presf,
        humidity_mode,
        &TropopauseConfig::default(),
        &thermo,
    )
}

#[inline]
fn troplev_col_with_tc(
    pt: &[f64],
    pq: Option<&[f64]>,
    presf: &[f64],
    humidity_mode: bool,
    config: &TropopauseConfig,
    thermo: &CustomThermo,
) -> usize {
    if !humidity_mode {
        return troplev_stability_col(
            pt,
            presf,
            thermo.rd(),
            thermo.g(),
            thermo.rkappa(),
            config.troplev_n2_threshold,
            config.troplev_p_min_pa,
            config.troplev_p_max_pa,
        );
    }
    let nlev = pt.len();
    debug_assert!(nlev >= 3);
    let ilevm2 = nlev - 2;
    let mut kltrop = ilevm2; // 1-based Fortran index
    for jlev in 1..=ilevm2 {
        let k = jlev - 1;
        let pk = presf[k];
        if (config.troplev_p_min_pa..=config.troplev_p_max_pa).contains(&pk) {
            if let Some(q) = pq {
                if kltrop == ilevm2
                    && q[k] > config.troplev_q_min
                    && q[k + 2] > config.troplev_q_lower
                {
                    kltrop = jlev;
                }
            }
        } else if pk > config.troplev_p_max_pa && kltrop == ilevm2 {
            kltrop = (jlev - 1).max(1);
        }
    }
    kltrop
}

/// OpenIFS CY50R1 `TROPLEV` (`KTROPTYPE = 3`) tropopause layer lower boundary (`troplev.F90:199-236`).
#[inline]
fn troplev_layer_col_with_tc(
    pt: &[f64],
    pq: &[f64],
    presf: &[f64],
    config: &TropopauseConfig,
    thermo: &CustomThermo,
    p_pow_k: &mut [f64],
) -> usize {
    let nlev = pt.len();
    debug_assert!(nlev >= 3 && pq.len() >= nlev && presf.len() >= nlev && p_pow_k.len() >= nlev);
    let ilevm2 = nlev - 2;
    let mut kltrop = ilevm2;
    let rd = thermo.rd();
    let rg = thermo.g();
    let rkappa = thermo.rkappa();
    let inv_rkappa = 1.0 / rkappa;
    let stab_coeff = rd * config.troplev_n2_threshold / (rg * rg);

    let p_pow = &mut p_pow_k[..nlev];
    let mut p_pow_ready = false;

    for jlev in 1..=ilevm2 {
        let k = jlev - 1;
        let pk = presf[k];
        if (config.troplev_p_min_pa..=config.troplev_p_max_pa).contains(&pk) {
            if kltrop == ilevm2
                && pq[k] > config.troplev_q_min
                && eval_troplev_stability_hit(
                    presf[k],
                    presf[k + 1],
                    presf[k + 2],
                    pt[k],
                    pt[k + 1],
                    pt[k + 2],
                    stab_coeff,
                    rkappa,
                )
            {
                if !p_pow_ready {
                    for m in k..nlev {
                        p_pow[m] = fast_pow_pos(presf[m], rkappa);
                    }
                    p_pow_ready = true;
                }
                let pk0 = p_pow[k];
                let pk1 = p_pow[k + 1];
                let za = (pt[k + 1] - pt[k]) / (pk1 - pk0);
                let zb = pt[k] - za * pk0;
                let zpmk = 0.5 * (pk1 + pk0);
                let ztm = zpmk * za + zb;
                let mut zpm = fast_pow_pos(zpmk, inv_rkappa);
                let zp600m = zpm + config.troplev_layer_depth_m * rg * zpm / (rd * ztm);

                let mut jjlev = jlev;
                while jjlev <= ilevm2 && zpm <= zp600m {
                    let jj = jjlev - 1;
                    zpm = fast_pow_pos(0.5 * (p_pow[jj + 2] + p_pow[jj + 1]), inv_rkappa);
                    jjlev += 1;
                }
                if pq[jjlev - 1] > config.troplev_q_lower {
                    kltrop = jlev;
                }
            }
        } else if pk > config.troplev_p_max_pa && kltrop == ilevm2 {
            kltrop = (jlev - 1).max(1);
        }
    }
    kltrop
}

/// OpenIFS CY50R1 `TROPLEV` (`KTROPTYPE = 4`) discrete WMO tropopause (`troplev.F90:81-171`).
#[inline]
fn troplev_wmo_col_with_tc(
    pt: &[f64],
    presf: &[f64],
    config: &TropopauseConfig,
    thermo: &CustomThermo,
    p_pow_k: &mut [f64],
) -> usize {
    let nlev = pt.len();
    debug_assert!(nlev >= 3 && presf.len() >= nlev && p_pow_k.len() >= nlev);
    let rd = thermo.rd();
    let rg = thermo.g();
    let rkappa = thermo.rkappa();
    let inv_rkappa = 1.0 / rkappa;

    let mut kltrop = troplev_stability_col(
        pt,
        presf,
        rd,
        rg,
        rkappa,
        config.troplev_n2_threshold,
        config.troplev_p_min_pa,
        config.troplev_p_max_pa,
    );

    let p_pow = &mut p_pow_k[..nlev];
    for k in 0..nlev {
        p_pow[k] = fast_pow_pos(presf[k], rkappa);
    }

    let dt_dz_thresh = -config.wmo_lapse_rate;
    let p_min = config.troplev_p_min_pa;
    let p_max = config.troplev_p_max_pa;
    let check_depth = config.wmo_check_depth_m;

    let mut zpmk0 = 0.0_f64;
    let mut zdtdz0 = 0.0_f64;

    for jlev in (2..=nlev).rev() {
        let k_up = jlev - 2;
        let k_lo = jlev - 1;
        let (zpmk, zpm, ztm, zdtdz) = eval_troplev_wmo_layer(
            p_pow[k_up],
            p_pow[k_lo],
            pt[k_up],
            pt[k_lo],
            rkappa,
            inv_rkappa,
            rg,
            rd,
        );

        let mut accepted = false;
        if jlev != nlev && zdtdz > dt_dz_thresh && zpm <= p_max {
            let zptph = if zdtdz0 < dt_dz_thresh {
                let zag = (zdtdz - zdtdz0) / (zpmk - zpmk0);
                let zbg = zdtdz0 - zag * zpmk0;
                fast_exp_f64(fast_ln_f64((dt_dz_thresh - zbg) / zag) / rkappa)
            } else {
                zpm
            };

            if (p_min..=p_max).contains(&zptph) {
                let zp2km = zptph - check_depth * rg * zpm / (rd * ztm);
                let mut zasum = 0.0_f64;
                let mut icount = 0_u32;
                let mut valid = true;

                for jjlev in (2..=jlev).rev() {
                    let jj_up = jjlev - 2;
                    let jj_lo = jjlev - 1;
                    let zpmk2 = 0.5 * (p_pow[jj_up] + p_pow[jj_lo]);
                    let zpm2 = fast_pow_pos(zpmk2, inv_rkappa);
                    if zpm2 > zptph {
                        continue;
                    }
                    if zpm2 < zp2km {
                        break;
                    }
                    let (_, zdtdz2) = eval_troplev_wmo_layer_from_zpm(
                        p_pow[jj_up],
                        p_pow[jj_lo],
                        pt[jj_up],
                        pt[jj_lo],
                        zpmk2,
                        zpm2,
                        rkappa,
                        rg,
                        rd,
                    );
                    zasum += zdtdz2;
                    icount += 1;
                    let zaquer = zasum / f64::from(icount);
                    if !(zaquer > dt_dz_thresh) {
                        valid = false;
                        break;
                    }
                }

                if valid {
                    accepted = true;
                }
            }
        }

        if accepted {
            kltrop = jlev;
            break;
        }
        zpmk0 = zpmk;
        zdtdz0 = zdtdz;
    }

    kltrop
}

/// Output bundle of OpenIFS `TROPLEV` or WMO thermal tropopause diagnosis.
#[derive(Debug, Clone)]
pub struct TropopauseResult<T: FullposFloat> {
    /// 1-based model level index (`KLTROP`, or nearest level for WMO continuous mode) `(ncol,)`.
    pub level_index: Vec<i32>,
    /// Tropopause pressure \[Pa\] `(ncol,)`.
    pub pressure: Vec<T>,
    /// Tropopause temperature \[K\] `(ncol,)`.
    pub temperature: Vec<T>,
    /// Optional tropopause geopotential [m2 s-2] `(ncol,)` when orography is provided.
    pub geopotential: Option<Vec<T>>,
}

struct TropopauseResultErased {
    level_index: Vec<i32>,
    pressure: FloatVecOut,
    temperature: FloatVecOut,
    geopotential: Option<FloatVecOut>,
}

impl TropopauseResultErased {
    #[inline]
    fn into_typed<T: FullposFloat>(self) -> Result<TropopauseResult<T>> {
        Ok(TropopauseResult {
            level_index: self.level_index,
            pressure: self.pressure.into_vec()?,
            temperature: self.temperature.into_vec()?,
            geopotential: self.geopotential.map(FloatVecOut::into_vec).transpose()?,
        })
    }
}

/// Verbatim OpenIFS CY49R1 `TROPLEV` on explicit 1D or 2D pressures (`troplev.F90`).
///
/// Returns 1-based `KLTROP` indices `(ncol,)` matching `troplev.F90` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn troplev<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    humidity_mode: bool,
) -> Result<Vec<i32>> {
    let thermo = default_custom_thermo();
    troplev_impl(
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        humidity_mode,
        &thermo,
    )
}

/// Verbatim OpenIFS CY49R1 `TROPLEV` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn troplev_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    humidity_mode: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<i32>> {
    let thermo = constants.into_custom()?;
    troplev_impl(
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        humidity_mode,
        &thermo,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn troplev_run_tile(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    pressure: &[f64],
    nlev: usize,
    pressure_is_1d: bool,
    humidity_mode: bool,
    thermo: &CustomThermo,
    col_start: usize,
    out_chunk: &mut [i32],
) {
    let mut t_buf = ColBuf::for_slice(temperature, nlev);
    let mut q_buf = ColBuf::for_opt_slice(specific_humidity, nlev);
    let mut t_rev = Vec::with_capacity(nlev);
    let mut q_rev = Vec::with_capacity(nlev);
    let mut p_rev = Vec::with_capacity(nlev);
    let default_cfg = TropopauseConfig::default();
    for (local_j, dst) in out_chunk.iter_mut().enumerate() {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_raw = temperature.read_col_into(base, nlev, &mut t_buf);
        let q_raw = specific_humidity.map(|q| q.read_col_into(base, nlev, &mut q_buf));
        let p_raw = if pressure_is_1d {
            pressure
        } else {
            &pressure[base..base + nlev]
        };
        let is_desc = p_raw[0] > p_raw[nlev - 1];
        let t_col = copy_ordered_slice(t_raw, is_desc, &mut t_rev);
        let q_col = q_raw.map(|q| copy_ordered_slice(q, is_desc, &mut q_rev));
        let p_slice = copy_ordered_slice(p_raw, is_desc, &mut p_rev);
        let kltrop =
            troplev_col_with_tc(t_col, q_col, p_slice, humidity_mode, &default_cfg, thermo);
        *dst = if is_desc {
            (nlev + 1 - kltrop.clamp(1, nlev)) as i32
        } else {
            kltrop as i32
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn troplev_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    humidity_mode: bool,
    thermo: &CustomThermo,
) -> Result<Vec<i32>> {
    if ncol == 0 || nlev < 3 {
        return Err(FullposError::InvalidArgument(format!(
            "troplev requires ncol >= 1 and nlev >= 3, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total}"),
            temperature.len().to_string(),
        ));
    }
    if humidity_mode && specific_humidity.is_none() {
        return Err(FullposError::InvalidArgument(
            "troplev with humidity_mode=true requires specific_humidity".to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    let rev_1d =
        validate_monotonic_positive_pressures(pressure, ncol, nlev, pressure_is_1d, "troplev")?;
    let _ = rev_1d;

    let mut out = vec![0_i32; ncol];
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    par_chunks_mut(
        &mut out,
        tile_cols,
        should_parallelize(total),
        |start, chunk| {
            troplev_run_tile(
                temperature,
                specific_humidity,
                pressure,
                nlev,
                pressure_is_1d,
                humidity_mode,
                thermo,
                start,
                chunk,
            );
        },
    );
    Ok(out)
}

/// WMO (1957) 2 K/km thermal tropopause (Reichler et al. 2003 continuous crossing in `ln(p)`/`z`)
/// on a single top-to-bottom column `(pt, presf, geop_full)`.
///
/// Searches upward from `500 hPa` to `50 hPa` for the lowest level where the lapse rate
/// `Gamma = -dT/dz <= 0.002 K/m` AND the mean lapse rate between that level and every higher
/// level within `2000 m` above does not exceed `0.002 K/m`.
fn wmo_tropopause_col_with_tc(
    pt: &[f64],
    presf: &[f64],
    geop_full: &[f64],
    config: &TropopauseConfig,
    thermo: &CustomThermo,
    z_buf: &mut [f64],
) -> (usize, f64, f64, f64) {
    let nlev = pt.len();
    debug_assert!(nlev >= 3);
    let gamma_wmo = config.wmo_lapse_rate;
    let p_min_pa = config.wmo_p_min_pa;
    let p_max_pa = config.wmo_p_max_pa;
    let check_depth_m = config.wmo_check_depth_m;

    // Layer lapse rates gamma_layer[k] between level k (upper) and k+1 (lower), k in 0..nlev-1
    let z = &mut z_buf[..nlev];
    let rg = thermo.g();
    for k in 0..nlev {
        z[k] = geop_full[k] / rg;
    }

    // Helper: check WMO check_depth_m average lapse-rate criterion above (z_c, t_c) starting at upper level k_start
    let satisfies_2km_check = |k_start: usize, z_c: f64, t_c: f64| -> bool {
        let z_top = z_c + check_depth_m;
        let mut checked_any = false;
        let m_start = (k_start + 1).min(nlev - 1);
        for m in (0..=m_start).rev() {
            if !z[m].is_finite() || !pt[m].is_finite() {
                return false;
            }
            let dz = z[m] - z_c;
            if dz <= 1.0 {
                continue;
            }
            if z[m] <= z_top {
                checked_any = true;
                let mean_gamma = -(pt[m] - t_c) / dz;
                if !(mean_gamma <= gamma_wmo) {
                    return false;
                }
            } else if m + 1 < nlev {
                if !z[m + 1].is_finite() || !pt[m + 1].is_finite() {
                    return false;
                }
                // Interpolate T at exact z_top between level m+1 (below z_top) and m (above z_top)
                let denom = z[m] - z[m + 1];
                if denom > 0.0 {
                    let frac = (z_top - z[m + 1]) / denom;
                    let t_top = pt[m + 1] + frac * (pt[m] - pt[m + 1]);
                    let mean_gamma = -(t_top - t_c) / check_depth_m;
                    if !(mean_gamma <= gamma_wmo) {
                        return false;
                    }
                    checked_any = true;
                }
                break;
            } else {
                break;
            }
        }
        checked_any
    };

    // Scan upward from bottom (k = nlev-2 down to 0) testing layer (k, k+1) above level k+1
    let mut prev_gamma = f64::NAN;
    let mut prev_z_mid = f64::NAN;
    let mut prev_lnp_mid = f64::NAN;

    for k in (0..(nlev - 1)).rev() {
        let dz = z[k] - z[k + 1];
        if !(dz > 0.0) || !pt[k].is_finite() || !pt[k + 1].is_finite() {
            prev_gamma = f64::NAN;
            continue;
        }
        let gamma = -(pt[k] - pt[k + 1]) / dz;
        let z_mid = 0.5 * (z[k] + z[k + 1]);
        let lnp_mid = 0.5 * (presf[k].ln() + presf[k + 1].ln());
        let p_bot = presf[k + 1];

        if (p_min_pa..=p_max_pa).contains(&p_bot) && gamma <= gamma_wmo {
            let has_below = k + 2 < nlev;
            let (z_cand, p_cand, t_cand) = eval_wmo_crossing_candidate(
                gamma,
                z_mid,
                lnp_mid,
                prev_gamma,
                prev_z_mid,
                prev_lnp_mid,
                gamma_wmo,
                z[k],
                z[k + 1],
                if has_below { z[k + 2] } else { z[k + 1] },
                pt[k],
                pt[k + 1],
                if has_below { pt[k + 2] } else { pt[k + 1] },
                presf[k + 1],
                dz,
                has_below,
            );
            if (p_min_pa..=p_max_pa).contains(&p_cand) && satisfies_2km_check(k, z_cand, t_cand) {
                return (k + 2, p_cand, t_cand, z_cand * rg);
            }
        }

        prev_gamma = gamma;
        prev_z_mid = z_mid;
        prev_lnp_mid = lnp_mid;
    }

    // Fallback to OpenIFS TROPLEV if no WMO crossing found inside [p_min_pa, p_max_pa]
    let kltrop = troplev_col_with_tc(pt, None, presf, false, config, thermo).clamp(1, nlev);
    let idx = kltrop - 1;
    (kltrop, presf[idx], pt[idx], geop_full[idx])
}

fn dispatch_tropopause_tiles(
    total_work: usize,
    level_index: &mut [i32],
    pressure_out: &mut FloatVecOut,
    temp_out: &mut FloatVecOut,
    geop_out: &mut Option<FloatVecOut>,
    run_tile: impl Fn(
            usize,
            &mut [i32],
            FloatSliceOut<'_>,
            FloatSliceOut<'_>,
            Option<FloatSliceOut<'_>>,
        ) -> Result<()>
        + Sync
        + Send,
) -> Result<()> {
    if should_parallelize(total_work) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        match (pressure_out, temp_out, geop_out) {
            (FloatVecOut::F32(p), FloatVecOut::F32(t), Some(FloatVecOut::F32(z))) => {
                let jobs: Vec<_> = level_index
                    .chunks_mut(tile_cols)
                    .zip(p.chunks_mut(tile_cols))
                    .zip(t.chunks_mut(tile_cols))
                    .zip(z.chunks_mut(tile_cols))
                    .enumerate()
                    .collect();
                try_par_for_each_vec(jobs, true, |(ti, (((lc, pc), tc), zc))| {
                    run_tile(
                        ti * tile_cols,
                        lc,
                        FloatSliceOut::F32(pc),
                        FloatSliceOut::F32(tc),
                        Some(FloatSliceOut::F32(zc)),
                    )
                })?;
            }
            (FloatVecOut::F32(p), FloatVecOut::F32(t), None) => {
                try_par_chunks_mut_3(level_index, p, t, tile_cols, true, |start, lc, pc, tc| {
                    run_tile(
                        start,
                        lc,
                        FloatSliceOut::F32(pc),
                        FloatSliceOut::F32(tc),
                        None,
                    )
                })?;
            }
            (FloatVecOut::F64(p), FloatVecOut::F64(t), Some(FloatVecOut::F64(z))) => {
                let jobs: Vec<_> = level_index
                    .chunks_mut(tile_cols)
                    .zip(p.chunks_mut(tile_cols))
                    .zip(t.chunks_mut(tile_cols))
                    .zip(z.chunks_mut(tile_cols))
                    .enumerate()
                    .collect();
                try_par_for_each_vec(jobs, true, |(ti, (((lc, pc), tc), zc))| {
                    run_tile(
                        ti * tile_cols,
                        lc,
                        FloatSliceOut::F64(pc),
                        FloatSliceOut::F64(tc),
                        Some(FloatSliceOut::F64(zc)),
                    )
                })?;
            }
            (FloatVecOut::F64(p), FloatVecOut::F64(t), None) => {
                try_par_chunks_mut_3(level_index, p, t, tile_cols, true, |start, lc, pc, tc| {
                    run_tile(
                        start,
                        lc,
                        FloatSliceOut::F64(pc),
                        FloatSliceOut::F64(tc),
                        None,
                    )
                })?;
            }
            _ => unreachable!("mismatched TropopauseResult output precisions"),
        }
    } else {
        run_tile(
            0,
            level_index,
            pressure_out.as_mut_slice(),
            temp_out.as_mut_slice(),
            geop_out.as_mut().map(FloatVecOut::as_mut_slice),
        )?;
    }
    Ok(())
}

/// Diagnose tropopause on hybrid model levels (`troplev`, `humidity`, `wmo`, `troplev_layer`, or `troplev_wmo`)
/// in cache-resident 256-column tiles.
///
/// - `mode == 0`: verbatim OpenIFS CY49R1/50R1 `TROPLEV` lapse-rate / $N^2$ (`KTROPTYPE = 1`)
/// - `mode == 1`: verbatim OpenIFS CY49R1/50R1 `TROPLEV` humidity (`KTROPTYPE = 2`, requires `q`)
/// - `mode == 2`: WMO (1957) 2 K/km thermal tropopause with continuous `ln(p)` interpolation
/// - `mode == 3`: verbatim OpenIFS CY50R1 `TROPLEV` tropopause layer lower boundary (`KTROPTYPE = 3`, requires `q`)
/// - `mode == 4`: verbatim OpenIFS CY50R1 `TROPLEV` discrete WMO tropopause (`KTROPTYPE = 4`)
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_hybrid<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: Option<&[f64]>,
    mode: u8,
) -> Result<TropopauseResult<T>> {
    diagnose_tropopause_hybrid_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        mode,
        None,
        &TropopauseConfig::default(),
    )
}

/// Diagnose tropopause on hybrid model levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: Option<&[f64]>,
    mode: u8,
    constants: &ThermodynamicConstants,
) -> Result<TropopauseResult<T>> {
    diagnose_tropopause_hybrid_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        mode,
        Some(constants),
        &TropopauseConfig::default(),
    )
}

/// Diagnose tropopause on hybrid model levels with optional custom [`ThermodynamicConstants`]
/// and explicit [`TropopauseConfig`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_hybrid_with_config<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: Option<&[f64]>,
    mode: u8,
    constants: Option<&ThermodynamicConstants>,
    config: &TropopauseConfig,
) -> Result<TropopauseResult<T>> {
    let thermo = resolve_custom_thermo(constants)?;
    let erased = diagnose_tropopause_hybrid_impl(
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        mode,
        config,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

struct TropopauseHybridCtx<'a> {
    temperature: FloatSliceIn<'a>,
    specific_humidity: Option<FloatSliceIn<'a>>,
    nlev: usize,
    ak: &'a [f64],
    bk: &'a [f64],
    vdelb: &'a [f64],
    vc: &'a [f64],
    ps: &'a [f64],
    orography_geopotential: Option<&'a [f64]>,
    has_zero_top: bool,
    has_invalid_ps: bool,
    reversed: bool,
    top_pressure: f64,
    prefix: &'a HybridTopPrefix,
    need_gpgeo: bool,
    mode: u8,
    config: &'a TropopauseConfig,
    thermo: &'a CustomThermo,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_tropopause_col_into(
    t_col: &[f64],
    q_col: Option<&[f64]>,
    p_col: &[f64],
    phi_col: &[f64],
    mode: u8,
    config: &TropopauseConfig,
    thermo: &CustomThermo,
    z_buf: &mut [f64],
    local_j: usize,
    lvl_c: &mut [i32],
    p_c: &mut FloatSliceOut<'_>,
    t_c: &mut FloatSliceOut<'_>,
    z_c: &mut Option<FloatSliceOut<'_>>,
) -> Result<()> {
    let nlev = t_col.len();
    let all_t_nonfinite = t_col.iter().all(|v| !v.is_finite());
    let all_p_nonfinite = p_col.iter().all(|v| !v.is_finite());
    let all_q_nonfinite =
        (mode == 1 || mode == 3) && q_col.is_some_and(|q| q.iter().all(|v| !v.is_finite()));
    if all_t_nonfinite || all_p_nonfinite || all_q_nonfinite {
        lvl_c[local_j] = -1;
        p_c.set_f64(local_j, f64::NAN);
        t_c.set_f64(local_j, f64::NAN);
        if let Some(ref mut zc) = z_c {
            zc.set_f64(local_j, f64::NAN);
        }
        return Ok(());
    }
    match mode {
        2 => {
            let (k_idx, p_tr, t_tr, z_tr) =
                wmo_tropopause_col_with_tc(t_col, p_col, phi_col, config, thermo, z_buf);
            lvl_c[local_j] = k_idx as i32;
            p_c.set_f64(local_j, p_tr);
            t_c.set_f64(local_j, t_tr);
            if let Some(ref mut zc) = z_c {
                zc.set_f64(local_j, z_tr);
            }
        }
        _ => {
            let kltrop = match mode {
                0 | 1 => troplev_col_with_tc(t_col, q_col, p_col, mode == 1, config, thermo),
                3 => {
                    let q_req = q_col.ok_or_else(|| {
                        FullposError::InvalidArgument(
                            "tropopause layer lower boundary (mode=3) requires specific_humidity"
                                .to_string(),
                        )
                    })?;
                    troplev_layer_col_with_tc(t_col, q_req, p_col, config, thermo, z_buf)
                }
                4 => troplev_wmo_col_with_tc(t_col, p_col, config, thermo, z_buf),
                _ => {
                    return Err(FullposError::InvalidArgument(format!(
                        "unsupported tropopause mode {mode}"
                    )));
                }
            }
            .clamp(1, nlev);
            let idx = kltrop - 1;
            lvl_c[local_j] = kltrop as i32;
            p_c.set_f64(local_j, p_col[idx]);
            t_c.set_f64(local_j, t_col[idx]);
            if let Some(ref mut zc) = z_c {
                zc.set_f64(local_j, phi_col[idx]);
            }
        }
    }
    Ok(())
}

fn validate_tropopause_common(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    mode: u8,
    config: &TropopauseConfig,
    caller: &str,
) -> Result<usize> {
    config.validate()?;
    if ncol == 0 || nlev < 3 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires ncol >= 1 and nlev >= 3, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total}"),
            temperature.len().to_string(),
        ));
    }
    if (mode == 1 || mode == 3) && specific_humidity.is_none() {
        let label = if mode == 1 {
            "humidity tropopause (mode=1)"
        } else {
            "tropopause layer lower boundary (mode=3)"
        };
        return Err(FullposError::InvalidArgument(format!(
            "{label} requires specific_humidity"
        )));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    if mode > 4 {
        return Err(FullposError::InvalidArgument(format!(
            "unsupported tropopause mode {mode} (expected 0=troplev, 1=humidity, 2=wmo, 3=troplev_layer, 4=troplev_wmo)"
        )));
    }
    Ok(total)
}

#[inline(never)]
fn diagnose_tropopause_hybrid_tile(
    ctx: &TropopauseHybridCtx<'_>,
    col_start: usize,
    lvl_c: &mut [i32],
    mut p_c: FloatSliceOut<'_>,
    mut t_c: FloatSliceOut<'_>,
    mut z_c: Option<FloatSliceOut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut delp = vec![0.0_f64; nlev];
    let mut rdelp = vec![0.0_f64; nlev];
    let mut lnpr = vec![0.0_f64; nlev];
    let mut alph = vec![0.0_f64; nlev];
    let mut rtgr = vec![0.0_f64; nlev];
    let mut t_buf = ColBuf::for_slice(ctx.temperature, nlev);
    let mut q_buf = ColBuf::for_opt_slice(ctx.specific_humidity, nlev);
    let mut t_rev = Vec::with_capacity(if ctx.reversed { nlev } else { 0 });
    let mut q_rev = Vec::with_capacity(if ctx.reversed && ctx.specific_humidity.is_some() {
        nlev
    } else {
        0
    });
    let mut z_buf = if matches!(ctx.mode, 2..=4) {
        ColBuf::for_f64(nlev)
    } else {
        ColBuf::Empty
    };
    let mut r_col = vec![ctx.thermo.rd(); nlev];
    let mut phi_h = vec![0.0_f64; nlev + 1];
    let mut phi_f = vec![0.0_f64; nlev];

    for local_j in 0..lvl_c.len() {
        let j = col_start + local_j;
        let ps_j = ctx.ps[j];
        if ctx.has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
            lvl_c[local_j] = -1;
            p_c.set_f64(local_j, f64::NAN);
            t_c.set_f64(local_j, f64::NAN);
            if let Some(ref mut zc) = z_c {
                zc.set_f64(local_j, f64::NAN);
            }
            continue;
        }
        gphpre_col_with_prefix(
            ctx.ak,
            ctx.bk,
            ctx.vdelb,
            ctx.vc,
            ps_j,
            ctx.has_zero_top,
            ctx.top_pressure,
            true,
            ctx.prefix,
            &mut presh,
            &mut presf,
            &mut delp,
            &mut rdelp,
            &mut lnpr,
            &mut alph,
            &mut rtgr,
        )?;
        let base = j * nlev;
        let t_col = copy_ordered_slice(
            ctx.temperature.read_col_into(base, nlev, &mut t_buf),
            ctx.reversed,
            &mut t_rev,
        );
        let q_col = ctx.specific_humidity.map(|q| {
            copy_ordered_slice(
                q.read_col_into(base, nlev, &mut q_buf),
                ctx.reversed,
                &mut q_rev,
            )
        });
        if let Some(qc) = q_col {
            if ctx.need_gpgeo {
                for k in 0..nlev {
                    r_col[k] = gprcp_point_with(qc[k], *ctx.thermo).0;
                }
            }
        }
        let orog_j = ctx.orography_geopotential.map_or(0.0, |o| o[j]);
        if ctx.need_gpgeo {
            gpgeo_col(t_col, &r_col, &lnpr, &alph, orog_j, &mut phi_h, &mut phi_f);
        }

        eval_tropopause_col_into(
            t_col,
            q_col,
            &presf,
            &phi_f,
            ctx.mode,
            ctx.config,
            ctx.thermo,
            z_buf.as_mut_slice(nlev),
            local_j,
            lvl_c,
            &mut p_c,
            &mut t_c,
            &mut z_c,
        )?;
        if ctx.reversed && lvl_c[local_j] >= 1 {
            lvl_c[local_j] = nlev as i32 + 1 - lvl_c[local_j];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn diagnose_tropopause_hybrid_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: Option<&[f64]>,
    mode: u8,
    config: &TropopauseConfig,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<TropopauseResultErased> {
    let total = validate_tropopause_common(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        mode,
        config,
        "diagnose_tropopause_hybrid",
    )?;
    let ab_nlev = validate_hybrid_ab(ak, bk, 3)?;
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
    if let Some(orog) = orography_geopotential {
        if orog.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("orography_geopotential length {ncol}"),
                orog.len().to_string(),
            ));
        }
    }

    let (core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let (ak_rev_buf, bk_rev_buf): (Vec<f64>, Vec<f64>) = if core.reversed {
        (
            ak.iter().copied().rev().collect(),
            bk.iter().copied().rev().collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let (ak_eff, bk_eff): (&[f64], &[f64]) = if core.reversed {
        (&ak_rev_buf, &bk_rev_buf)
    } else {
        (ak, bk)
    };

    let top_pressure = thermo.top_pressure();
    let (vdelb, vc, has_zero_top, prefix) =
        prepare_gphpre_batch_tolerant(ak_eff, bk_eff, ps, true, top_pressure)?;
    let want_geop = orography_geopotential.is_some();
    let need_gpgeo = want_geop || mode == 2;

    let mut level_index = vec![0_i32; ncol];
    let mut pressure_out = FloatVecOut::zeroed(ncol, is_f32);
    let mut temp_out = FloatVecOut::zeroed(ncol, is_f32);
    let mut geop_out = want_geop.then(|| FloatVecOut::zeroed(ncol, is_f32));

    let ctx = TropopauseHybridCtx {
        temperature,
        specific_humidity,
        nlev,
        ak: ak_eff,
        bk: bk_eff,
        vdelb: &vdelb,
        vc: &vc,
        ps,
        orography_geopotential,
        has_zero_top,
        has_invalid_ps,
        reversed: core.reversed,
        top_pressure,
        prefix: &prefix,
        need_gpgeo,
        mode,
        config,
        thermo,
    };

    dispatch_tropopause_tiles(
        total,
        &mut level_index,
        &mut pressure_out,
        &mut temp_out,
        &mut geop_out,
        |col_start, lc, pc, tc, zc| {
            diagnose_tropopause_hybrid_tile(&ctx, col_start, lc, pc, tc, zc)
        },
    )?;

    Ok(TropopauseResultErased {
        level_index,
        pressure: pressure_out,
        temperature: temp_out,
        geopotential: geop_out,
    })
}

/// Diagnose tropopause on explicit 1D or 2D pressures (`mode = 0` troplev, `1` humidity, `2` WMO, `3` troplev_layer, `4` troplev_wmo).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_pressure<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    geopotential: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
) -> Result<TropopauseResult<T>> {
    diagnose_tropopause_pressure_with_config(
        temperature,
        specific_humidity,
        pressure,
        geopotential,
        ncol,
        nlev,
        pressure_is_1d,
        mode,
        None,
        &TropopauseConfig::default(),
    )
}

/// Diagnose tropopause on explicit 1D or 2D pressures with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_pressure_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    geopotential: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
    constants: &ThermodynamicConstants,
) -> Result<TropopauseResult<T>> {
    diagnose_tropopause_pressure_with_config(
        temperature,
        specific_humidity,
        pressure,
        geopotential,
        ncol,
        nlev,
        pressure_is_1d,
        mode,
        Some(constants),
        &TropopauseConfig::default(),
    )
}

/// Diagnose tropopause on explicit 1D or 2D pressures with optional custom
/// [`ThermodynamicConstants`] and explicit [`TropopauseConfig`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_pressure_with_config<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    geopotential: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
    constants: Option<&ThermodynamicConstants>,
    config: &TropopauseConfig,
) -> Result<TropopauseResult<T>> {
    let thermo = resolve_custom_thermo(constants)?;
    let erased = diagnose_tropopause_pressure_impl(
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        pressure,
        geopotential.map(FloatSliceIn::F64),
        ncol,
        nlev,
        pressure_is_1d,
        mode,
        config,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

/// Diagnose tropopause on explicit 1D or 2D pressures accepting independent `f32`/`f64`
/// 3D input slices via [`FloatSliceRef`] and widening columns in thread-local scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_pressure_slices<T: FullposFloat>(
    temperature: FloatSliceRef<'_>,
    specific_humidity: Option<FloatSliceRef<'_>>,
    pressure: &[f64],
    geopotential: Option<FloatSliceRef<'_>>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
    constants: Option<&ThermodynamicConstants>,
    config: &TropopauseConfig,
) -> Result<TropopauseResult<T>> {
    let thermo = resolve_custom_thermo(constants)?;
    let erased = diagnose_tropopause_pressure_impl(
        FloatSliceIn::from_ref(temperature),
        specific_humidity.map(FloatSliceIn::from_ref),
        pressure,
        geopotential.map(FloatSliceIn::from_ref),
        ncol,
        nlev,
        pressure_is_1d,
        mode,
        config,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

struct TropopausePressureCtx<'a> {
    temperature: FloatSliceIn<'a>,
    specific_humidity: Option<FloatSliceIn<'a>>,
    pressure: &'a [f64],
    geopotential: Option<FloatSliceIn<'a>>,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
    config: &'a TropopauseConfig,
    thermo: &'a CustomThermo,
}

#[inline(never)]
fn diagnose_tropopause_pressure_tile(
    ctx: &TropopausePressureCtx<'_>,
    col_start: usize,
    lvl_c: &mut [i32],
    mut p_c: FloatSliceOut<'_>,
    mut t_c: FloatSliceOut<'_>,
    mut z_c: Option<FloatSliceOut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let mut t_buf = ColBuf::for_slice(ctx.temperature, nlev);
    let mut q_buf = ColBuf::for_opt_slice(ctx.specific_humidity, nlev);
    let mut g_buf = ColBuf::for_opt_slice(ctx.geopotential, nlev);
    let mut t_rev = Vec::with_capacity(nlev);
    let mut q_rev = Vec::with_capacity(nlev);
    let mut p_rev = Vec::with_capacity(nlev);
    let mut z_rev = Vec::with_capacity(nlev);
    let mut z_buf = if matches!(ctx.mode, 2..=4) {
        ColBuf::for_f64(nlev)
    } else {
        ColBuf::Empty
    };
    let mut phi_buf = if ctx.geopotential.is_none() && ctx.mode == 2 {
        ColBuf::for_f64(nlev)
    } else {
        ColBuf::Empty
    };

    for local_j in 0..lvl_c.len() {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_raw = ctx.temperature.read_col_into(base, nlev, &mut t_buf);
        let q_raw = ctx
            .specific_humidity
            .map(|q| q.read_col_into(base, nlev, &mut q_buf));
        let p_raw = if ctx.pressure_is_1d {
            ctx.pressure
        } else {
            &ctx.pressure[base..base + nlev]
        };
        let is_desc = p_raw[0] > p_raw[nlev - 1];
        let t_col = copy_ordered_slice(t_raw, is_desc, &mut t_rev);
        let q_col = q_raw.map(|q| copy_ordered_slice(q, is_desc, &mut q_rev));
        let p_slice = copy_ordered_slice(p_raw, is_desc, &mut p_rev);

        let phi_col: &[f64] = if let Some(g) = ctx.geopotential {
            let g_raw = g.read_col_into(base, nlev, &mut g_buf);
            copy_ordered_slice(g_raw, is_desc, &mut z_rev)
        } else if ctx.mode == 2 {
            // Hydrostatic hypsometric reconstruction upward from lowest level
            let phi_mut = phi_buf.as_mut_slice(nlev);
            phi_mut[nlev - 1] = 0.0;
            for k in (0..(nlev - 1)).rev() {
                let t_mean = 0.5 * (t_col[k] + t_col[k + 1]);
                let r_mean = if let Some(qc) = q_col {
                    gprcp_point_with(0.5 * (qc[k] + qc[k + 1]), *ctx.thermo).0
                } else {
                    ctx.thermo.rd()
                };
                phi_mut[k] = phi_mut[k + 1] + r_mean * t_mean * (p_slice[k + 1] / p_slice[k]).ln();
            }
            phi_mut
        } else {
            &[]
        };

        eval_tropopause_col_into(
            t_col,
            q_col,
            p_slice,
            phi_col,
            ctx.mode,
            ctx.config,
            ctx.thermo,
            z_buf.as_mut_slice(nlev),
            local_j,
            lvl_c,
            &mut p_c,
            &mut t_c,
            &mut z_c,
        )?;
        if is_desc && lvl_c[local_j] >= 1 {
            lvl_c[local_j] = nlev as i32 + 1 - lvl_c[local_j];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn diagnose_tropopause_pressure_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    pressure: &[f64],
    geopotential: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
    config: &TropopauseConfig,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<TropopauseResultErased> {
    let total = validate_tropopause_common(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        mode,
        config,
        "diagnose_tropopause_pressure",
    )?;
    let _ = validate_monotonic_positive_pressures(
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        "diagnose_tropopause_pressure",
    )?;
    if let Some(g) = geopotential {
        if g.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("geopotential length {total}"),
                g.len().to_string(),
            ));
        }
    }

    let want_geop = geopotential.is_some();
    let mut level_index = vec![0_i32; ncol];
    let mut pressure_out = FloatVecOut::zeroed(ncol, is_f32);
    let mut temp_out = FloatVecOut::zeroed(ncol, is_f32);
    let mut geop_out = want_geop.then(|| FloatVecOut::zeroed(ncol, is_f32));

    let ctx = TropopausePressureCtx {
        temperature,
        specific_humidity,
        pressure,
        geopotential,
        nlev,
        pressure_is_1d,
        mode,
        config,
        thermo,
    };

    dispatch_tropopause_tiles(
        total,
        &mut level_index,
        &mut pressure_out,
        &mut temp_out,
        &mut geop_out,
        |col_start, lc, pc, tc, zc| {
            diagnose_tropopause_pressure_tile(&ctx, col_start, lc, pc, tc, zc)
        },
    )?;

    Ok(TropopauseResultErased {
        level_index,
        pressure: pressure_out,
        temperature: temp_out,
        geopotential: geop_out,
    })
}

// ===========================================================================
// 3. `PPVVEL` (`pp_obs/ppvvel.F90`) + Hydrostatic `omega <-> w`
// ===========================================================================

/// Single-column OpenIFS CY49R1 `PPVVEL` (`pp_obs/ppvvel.F90:164-191`).
///
/// Key distinction from `PPQ`:
/// - Sets top-of-atmosphere boundary `ZVVEL(0) = 0.0` (rather than copying level 1),
/// - Interpolates linearly in `P` (`ISLCT = 2`) via `PPINTP`,
/// - Uses constant extrapolation `ZVVEL(KFLEV)` below the lowest full model level.
#[inline]
fn ppvvel_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    vvel_col: &[f64],
    omega_over_p: bool,
    out: &mut [f64],
    zvvel: &mut [f64],
) {
    let nlev = tables.nlev;
    zvvel[0] = 0.0;
    if omega_over_p {
        for k in 0..nlev {
            zvvel[k + 1] = tables.presf_ext[k + 1] * vvel_col[k];
        }
    } else {
        zvvel[1..=nlev].copy_from_slice(vvel_col);
    }
    for (lev, (&b, &p)) in brackets.iter().zip(target_p.iter()).enumerate() {
        out[lev] = if !p.is_finite() {
            f64::NAN
        } else if b.ldbelo {
            zvvel[nlev]
        } else {
            ppintp_point(tables, b, 2, p, zvvel)
        };
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ppvvel_run_tile(
    vvel: FloatSliceIn<'_>,
    ncol_nlev: (usize, usize),
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    has_invalid_ps: bool,
    reversed: bool,
    targets: FloatSliceIn<'_>,
    targets_are_1d: bool,
    omega_over_p: bool,
    prefix: &HybridTopPrefix,
    col_start: usize,
    mut out_chunk: FloatSliceOut<'_>,
) {
    let (nlev, nout) = ncol_nlev;
    let tile_cols = out_chunk.len() / nout;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut tables = PpColTables::new(nlev);
    let mut brackets = Vec::with_capacity(nout);
    let mut v_buf = ColBuf::for_slice(vvel, nlev);
    let mut tgt_buf = ColBuf::for_slice(targets, nout);
    let mut v_rev = if reversed {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut col_out_buf = ColBuf::for_f64(nout);
    let mut zvvel = vec![0.0_f64; nlev + 1];

    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let ps_j = ps[j];
        if has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
            let col_out = col_out_buf.as_mut_slice(nout);
            col_out.fill(f64::NAN);
            out_chunk.write_slice_from_f64(local_j * nout, col_out);
            continue;
        }
        compute_pp_pressures_col_with_prefix(ak, bk, ps_j, prefix, &mut presh, &mut presf);
        tables.fill_linear_p_with_prefix(&presh, &presf, prefix);
        let tgt_p = if targets_are_1d {
            targets.read_col_into(0, nout, &mut tgt_buf)
        } else {
            targets.read_col_into(j * nout, nout, &mut tgt_buf)
        };
        brackets.clear();
        for &p in tgt_p {
            brackets.push(ppflev_point(&presh, &presf, p));
        }
        let base = j * nlev;
        let v_raw = vvel.read_col_into(base, nlev, &mut v_buf);
        let v_col = copy_ordered_f64(v_raw, reversed, &mut v_rev);
        let col_out = col_out_buf.as_mut_slice(nout);
        ppvvel_col(
            &tables,
            &brackets,
            tgt_p,
            v_col,
            omega_over_p,
            col_out,
            &mut zvvel,
        );
        out_chunk.write_slice_from_f64(local_j * nout, col_out);
    }
}

#[allow(clippy::too_many_arguments)]
fn ppvvel_tiled_impl(
    vvel: FloatSliceIn<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: FloatSliceIn<'_>,
    targets_are_1d: bool,
    omega_over_p: bool,
    is_f32: bool,
) -> Result<FloatVecOut> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    let total_in = ncol * nlev;
    if vvel.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("vvel length {total_in} ({ncol}x{nlev})"),
            vvel.len().to_string(),
        ));
    }
    let expected_tgt = if targets_are_1d { nout } else { ncol * nout };
    if targets.len() != expected_tgt {
        return Err(FullposError::dim_mismatch(
            format!("targets length {expected_tgt}"),
            targets.len().to_string(),
        ));
    }
    // Constant levels must be finite and positive; per-column targets may carry `NaN`
    // (propagated to `NaN` outputs) but still reject `+/-inf` and non-positive values.
    match targets {
        FloatSliceIn::F64(s) => {
            for &p in s {
                let bad = if targets_are_1d {
                    !p.is_finite() || p <= 0.0
                } else {
                    p.is_infinite() || p <= 0.0
                };
                if bad {
                    return Err(FullposError::InvalidArgument(format!(
                        "ppvvel: target pressure must be positive and finite, got {p}"
                    )));
                }
            }
        }
        FloatSliceIn::F32(s) => {
            for &v in s {
                let p = f64::from(v);
                let bad = if targets_are_1d {
                    !p.is_finite() || p <= 0.0
                } else {
                    p.is_infinite() || p <= 0.0
                };
                if bad {
                    return Err(FullposError::InvalidArgument(format!(
                        "ppvvel: target pressure must be positive and finite, got {p}"
                    )));
                }
            }
        }
    }

    let (core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let reversed = core.reversed;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    let prefix = HybridTopPrefix::build_pp(ak_eff, bk_eff);
    let mut out = FloatVecOut::zeroed(ncol * nout, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(ncol * nlev.max(nout)),
        tile_cols * nout,
        tile_cols,
        || (),
        |(), col_start, chunk| {
            ppvvel_run_tile(
                vvel,
                (nlev, nout),
                ak_eff,
                bk_eff,
                ps,
                has_invalid_ps,
                reversed,
                targets,
                targets_are_1d,
                omega_over_p,
                &prefix,
                col_start,
                chunk,
            );
        },
    );
    Ok(out)
}

/// Interpolate pressure vertical velocity `omega` (`dp/dt` [Pa s-1], or `omega/p` when
/// `omega_over_p = true`) to constant pressure levels with OpenIFS CY49R1 `PPVVEL`.
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppvvel<T: FullposFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    omega_over_p: bool,
) -> Result<Vec<T>> {
    ppvvel_tiled_impl(
        FloatSliceIn::from_slice(vvel),
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        FloatSliceIn::F64(levels),
        true,
        omega_over_p,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Interpolate pressure vertical velocity `omega` to per-column target pressures `(ncol, nout)`
/// with OpenIFS CY49R1 `PPVVEL`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppvvel<T: FullposFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    omega_over_p: bool,
) -> Result<Vec<T>> {
    ppvvel_tiled_impl(
        FloatSliceIn::from_slice(vvel),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSliceIn::F64(targets),
        false,
        omega_over_p,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Interpolate pressure vertical velocity `omega` to `f32`/`f64` per-column target pressures via
/// [`fullpos_core::FloatSliceRef`] with OpenIFS CY49R1 `PPVVEL`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppvvel_slices<T: FullposFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: fullpos_core::FloatSliceRef<'_>,
    omega_over_p: bool,
) -> Result<Vec<T>> {
    ppvvel_tiled_impl(
        FloatSliceIn::from_slice(vvel),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSliceIn::from_ref(targets),
        false,
        omega_over_p,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Convert between hydrostatic pressure vertical velocity `omega = dp/dt` [Pa s-1] and
/// geometric vertical velocity `w = dz/dt` [m s-1]:
/// `w = -omega / (rho * g) = -omega * R * T / (p * g)` (and inverse `omega = -p * g * w / (R * T)`),
/// where `R = RD` (dry) or `R = RD + (RV - RD) * q` (moist when `specific_humidity` is provided).
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity<T: FullposFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    to_geometric_w: bool,
) -> Result<Vec<T>> {
    let thermo = default_custom_thermo();
    convert_vertical_velocity_unified_impl(
        FloatSliceIn::from_slice(vvel),
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        ncol,
        nlev,
        to_geometric_w,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Convert vertical velocity (`omega <-> w`) with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_with_constants<T: FullposFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    to_geometric_w: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = constants.into_custom()?;
    convert_vertical_velocity_unified_impl(
        FloatSliceIn::from_slice(vvel),
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        ncol,
        nlev,
        to_geometric_w,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Convert `omega <-> w` directly on hybrid model levels `(ak, bk, ps)` in 256-col tiles
/// (zero 3D pressure allocation).
///
/// Note: this converts an *already-diagnosed* vertical motion field (companion to legacy
/// `PPVVEL`); to compute `omega`/`w`/`sigma_dot` from continuity divergence, use `vertical_velocity`.
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_hybrid<T: FullposFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    to_geometric_w: bool,
) -> Result<Vec<T>> {
    let thermo = default_custom_thermo();
    convert_vertical_velocity_unified_impl(
        FloatSliceIn::from_slice(vvel),
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        PressureCoordMode::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        to_geometric_w,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Convert `omega <-> w` on hybrid model levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_hybrid_with_constants<T: FullposFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    to_geometric_w: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = constants.into_custom()?;
    convert_vertical_velocity_unified_impl(
        FloatSliceIn::from_slice(vvel),
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        PressureCoordMode::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        to_geometric_w,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn convert_vertical_velocity_col(
    vv_col: &[f64],
    t_col: &[f64],
    q_col: Option<&[f64]>,
    p_slice: &[f64],
    to_geometric_w: bool,
    thermo: &CustomThermo,
    dst: &mut [f64],
) {
    let rg = thermo.g();
    let rd = thermo.rd();
    match (q_col, to_geometric_w) {
        (Some(qc), true) => {
            for k in 0..dst.len() {
                let r = gprcp_point_with(qc[k], *thermo).0;
                dst[k] = -vv_col[k] * r * t_col[k] / (p_slice[k] * rg);
            }
        }
        (Some(qc), false) => {
            for k in 0..dst.len() {
                let r = gprcp_point_with(qc[k], *thermo).0;
                dst[k] = -vv_col[k] * p_slice[k] * rg / (r * t_col[k]);
            }
        }
        (None, true) => {
            for k in 0..dst.len() {
                dst[k] = -vv_col[k] * rd * t_col[k] / (p_slice[k] * rg);
            }
        }
        (None, false) => {
            for k in 0..dst.len() {
                dst[k] = -vv_col[k] * p_slice[k] * rg / (rd * t_col[k]);
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn convert_vertical_velocity_tile(
    vvel: FloatSliceIn<'_>,
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    p_mode: PressureCoordMode<'_>,
    nlev: usize,
    to_geometric_w: bool,
    thermo: &CustomThermo,
    col_start: usize,
    mut out_chunk: FloatSliceOut<'_>,
) {
    let tile_cols = out_chunk.len() / nlev;
    let is_hybrid = matches!(p_mode, PressureCoordMode::Hybrid { .. });
    let mut presh = vec![0.0_f64; if is_hybrid { nlev + 1 } else { 0 }];
    let mut presf = vec![0.0_f64; if is_hybrid { nlev } else { 0 }];
    let mut vv_buf = ColBuf::for_slice(vvel, nlev);
    let mut t_buf = ColBuf::for_slice(temperature, nlev);
    let mut q_buf = ColBuf::for_opt_slice(specific_humidity, nlev);
    let mut out_buf = ColBuf::for_f64_out(nlev, out_chunk.is_f32());

    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let p_slice: &[f64] = match p_mode {
            PressureCoordMode::Pres1D(p) => p,
            PressureCoordMode::Pres2D(p) => &p[base..base + nlev],
            PressureCoordMode::Hybrid { ak, bk, ps } => {
                gphpre_presf_col(ak, bk, ps[j], &mut presh, &mut presf);
                &presf
            }
        };
        let vv_col = vvel.read_col_into(base, nlev, &mut vv_buf);
        let t_col = temperature.read_col_into(base, nlev, &mut t_buf);
        let q_col = specific_humidity.map(|q| q.read_col_into(base, nlev, &mut q_buf));
        let dst = out_chunk.as_f64_out(local_j * nlev, nlev, &mut out_buf);
        convert_vertical_velocity_col(vv_col, t_col, q_col, p_slice, to_geometric_w, thermo, dst);
        out_chunk.commit_f64_out(local_j * nlev, nlev, &out_buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_vertical_velocity_unified_impl(
    vvel: FloatSliceIn<'_>,
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    p_mode: PressureCoordMode<'_>,
    ncol: usize,
    nlev: usize,
    to_geometric_w: bool,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    let caller = if matches!(p_mode, PressureCoordMode::Hybrid { .. }) {
        "convert_vertical_velocity_hybrid"
    } else {
        "convert_vertical_velocity"
    };
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires non-empty (ncol, nlev), got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if vvel.len() != total || temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("vvel and temperature length {total}"),
            format!("({}, {})", vvel.len(), temperature.len()),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    validate_pressure_mode_dims(p_mode, ncol, nlev, caller, false)?;

    let mut out = FloatVecOut::zeroed(total, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(total),
        tile_cols * nlev,
        tile_cols,
        || (),
        |(), col_start, chunk| {
            convert_vertical_velocity_tile(
                vvel,
                temperature,
                specific_humidity,
                p_mode,
                nlev,
                to_geometric_w,
                thermo,
                col_start,
                chunk,
            );
        },
    );
    Ok(out)
}

// ===========================================================================
// 4. `PPTHPW` (`pp_obs/ppthpw.F90`, CY49R1) — Wet-Bulb Potential Temperature `theta_w`
// ===========================================================================

/// Numerical and physical guard configuration for OpenIFS `PPTHPW` wet-bulb potential temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpThpwConfig {
    /// Minimum pressure clamp `ZEPSP` \[Pa\] (default `10.0`).
    pub zepsp: f64,
    /// Minimum relative-humidity fraction `ZEPSRH` \[1\] (`qv >= zepsrh * qsat`, default `0.001`).
    pub zepsrh: f64,
    /// Minimum input temperature clamp `ZTMIN` \[K\] (default `155.0`).
    pub ztmin: f64,
    /// Maximum input temperature clamp `ZTMAX` \[K\] (default `355.0`).
    pub ztmax: f64,
}

impl Default for PpThpwConfig {
    #[inline]
    fn default() -> Self {
        Self {
            zepsp: 10.0,
            zepsrh: 0.001,
            ztmin: 155.0,
            ztmax: 355.0,
        }
    }
}

impl PpThpwConfig {
    /// Validate `PPTHPW` numerical guard bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.zepsp.is_finite() || self.zepsp <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PpThpwConfig::zepsp must be positive and finite, got {}",
                self.zepsp
            )));
        }
        if !self.zepsrh.is_finite() || self.zepsrh < 0.0 || self.zepsrh > 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PpThpwConfig::zepsrh must be finite and in [0, 1], got {}",
                self.zepsrh
            )));
        }
        if !self.ztmin.is_finite() || self.ztmin <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PpThpwConfig::ztmin must be positive and finite, got {}",
                self.ztmin
            )));
        }
        if !self.ztmax.is_finite() || self.ztmax <= self.ztmin {
            return Err(FullposError::InvalidArgument(format!(
                "PpThpwConfig::ztmax ({}) must be finite and > ztmin ({})",
                self.ztmax, self.ztmin
            )));
        }
        Ok(())
    }
}

/// Batch-invariant thermodynamic constants hoisted out of per-point `PPTHPW` loops.
#[derive(Debug, Clone, Copy)]
struct PpThpwConsts {
    zrdsv: f64,
    zlsttw: f64,
    zlstti: f64,
    zlhzw: f64,
    zlhzi: f64,
    zknw: f64,
    zkni: f64,
    zkdw: f64,
    zkdi: f64,
    zcplntt: f64,
    ln_rtt: f64,
    cfg: PpThpwConfig,
}

impl PpThpwConsts {
    #[inline]
    fn from_thermo(thermo: &CustomThermo, cfg: PpThpwConfig) -> Self {
        let rd = thermo.rd();
        let rv = thermo.rv();
        let t_ref = thermo.t_ref();
        let cp_dry = thermo.cp_dry();
        let c_liq = thermo.c_liquid();
        let rkappa = thermo.rkappa();
        let zrdsv = rd / rv;
        let lhw_tt = thermo.folh(t_ref, 0.0);
        let lhi_tt = thermo.folh(t_ref, 1.0);
        let zlsttw = lhw_tt / t_ref + c_liq * rv / (lhw_tt / t_ref);
        let zlstti = lhi_tt / t_ref + RCS * rv / (lhi_tt / t_ref);
        let zlhzw = thermo.folh(0.0, 0.0);
        let zlhzi = thermo.folh(0.0, 1.0);
        let zknw = RESTT * lhw_tt / (rv * t_ref);
        let zkni = RESTT * lhi_tt / (rv * t_ref);
        let zkdw = rkappa * RESTT * (lhw_tt / (rv * t_ref)).powi(2);
        let zkdi = rkappa * RESTT * (lhi_tt / (rv * t_ref)).powi(2);
        let ln_rtt = t_ref.ln();
        let zcplntt = cp_dry * ln_rtt;
        Self {
            zrdsv,
            zlsttw,
            zlstti,
            zlhzw,
            zlhzi,
            zknw,
            zkni,
            zkdw,
            zkdi,
            zcplntt,
            ln_rtt,
            cfg,
        }
    }
}

/// Core single-point `PPTHPW` kernel using precomputed [`PpThpwConsts`] and direct
/// `ln_foew_from_lnt` evaluation (eliminating redundant `ln(exp(x))` and duplicate `.ln()` calls).
#[inline]
#[allow(clippy::too_many_arguments)]
fn ppthpw_point_with_consts(
    p: f64,
    t: f64,
    qv: f64,
    ql: f64,
    qi: f64,
    lneige: bool,
    nbiter: usize,
    c: &PpThpwConsts,
    thermo: &CustomThermo,
) -> f64 {
    if p.is_nan() || t.is_nan() || qv.is_nan() || ql.is_nan() || qi.is_nan() {
        return f64::NAN;
    }
    let zepsp = c.cfg.zepsp;
    let zepsrh = c.cfg.zepsrh;
    let ztmin = c.cfg.ztmin;
    let ztmax = c.cfg.ztmax;

    // II - Saturation temperature of equal reversible moist entropy (ppthpw.F90:256-303)
    let mut zdelta = if lneige {
        fortran_step(thermo.t_ref() - t)
    } else {
        0.0
    };
    let zql = ql.max(0.0);
    let zqi = qi.max(0.0);
    let ztin = t.clamp(ztmin, ztmax);
    let zprs = p.max(zepsp);
    let ln_ztin = fast_ln_f64(ztin);
    let ew_in = fast_exp_f64(ln_foew_from_lnt_with_tc(ztin, ln_ztin, zdelta, thermo));
    let zqvsat = foqs_with_tc(ew_in / zprs, *thermo);
    let zqv = qv.max(zepsrh * zqvsat);

    let denom = (1.0 - zqv - zql - zqi).max(1.0e-12);
    let zrv = zqv / denom;
    let zrl = zql / denom;
    let zri = zqi / denom;
    let zrt = zrv + zrl + zri;
    let zcpt = thermo.cp_dry() + thermo.cp_vapor() * zrt;
    let zrrt = thermo.rd() + thermo.rv() * zrt;
    let ze = (zrv * zprs) / (zrv + c.zrdsv);
    let zs1 = zcpt * ln_ztin
        - thermo.rd() * fast_ln_f64((zprs - ze).max(1.0e-30))
        - thermo.rv() * zrt * fast_ln_f64(ze.max(1.0e-30))
        - (thermo.folh(ztin, 0.0) * zrl + thermo.folh(ztin, 1.0) * zri) / ztin;
    let zcons1 = zs1 + thermo.rd() * fast_ln_f64(c.zrdsv / zrt);
    let mut ztiter = ztin;

    for _ in 0..nbiter {
        if ztiter.is_nan() {
            return f64::NAN;
        }
        zdelta = if lneige {
            fortran_step(thermo.t_ref() - ztiter)
        } else {
            0.0
        };
        let ln_t = fast_ln_f64(ztiter.max(1.0));
        let ln_ew = ln_foew_from_lnt_with_tc(ztiter, ln_t, zdelta, thermo);
        let zdlew = fodlew_with_tc(ztiter, zdelta, thermo);
        let zf = zcons1 + zrrt * ln_ew - zcpt * ln_t;
        let zdf = zrrt * zdlew - zcpt / ztiter;
        ztiter -= zf / zdf;
    }
    if ztiter.is_nan() {
        return f64::NAN;
    }

    // III - Triple-point pressure along the irreversible moist adiabat (ppthpw.F90:336-374)
    zdelta = if lneige {
        fortran_step(thermo.t_ref() - ztiter)
    } else {
        0.0
    };
    let mut zdel = zdelta;
    let ln_t3 = fast_ln_f64(ztiter.max(1.0));
    let ln_ew3 = ln_foew_from_lnt_with_tc(ztiter, ln_t3, zdelta, thermo);
    let zlstt = c.zlsttw + zdelta * (c.zlstti - c.zlsttw);
    let zcws = thermo.c_liquid() + zdelta * (RCS - thermo.c_liquid());
    let lh_t = thermo.folh(ztiter, zdelta);
    let zlstc = lh_t / ztiter + zcws * thermo.rv() / (lh_t / ztiter);
    let zfunct = c.zrdsv * RESTT * zlstt;
    let mut zs2 = zs1 + zrt * (zlstc + thermo.rv() * ln_ew3 - thermo.cp_vapor() * ln_t3);
    let zcons2 = zs2 - c.zcplntt;
    let zkappa = thermo.rkappa() * (1.0 + zrt * lh_t / (thermo.rd() * ztiter))
        / (1.0
            + thermo.rkappa() * zrt * lh_t * lh_t / (thermo.rd() * thermo.rv() * ztiter * ztiter));
    let zpiter_raw = (c.zrdsv / zrt) * fast_exp_f64(ln_ew3 + (c.ln_rtt - ln_t3) / zkappa) - RESTT;
    if zpiter_raw.is_nan() {
        return f64::NAN;
    }
    let mut zpiter = zpiter_raw.max(zepsp);

    for _ in 0..(nbiter + 1) {
        let zf = zcons2 + thermo.rd() * fast_ln_f64(zpiter) - zfunct / zpiter;
        let zdf = (thermo.rd() * zpiter + zfunct) / (zpiter * zpiter);
        zpiter -= zf / zdf;
    }
    zpiter += RESTT;

    // IV - Temperature at standard pressure RATM = 1000 hPa along irreversible adiabat (ppthpw.F90:396-427)
    zdelta = if lneige {
        fortran_step(zpiter - RATM)
    } else {
        0.0
    };
    let zdlstt = (zdelta - zdel) * (c.zlstti - c.zlsttw);
    zdel = zdelta;
    zs2 += zdlstt * c.zrdsv * RESTT / (zpiter - RESTT);
    let zkappa2 = thermo.rkappa() * (1.0 + (c.zknw + zdelta * (c.zkni - c.zknw)) / zpiter)
        / (1.0 + (c.zkdw + zdelta * (c.zkdi - c.zkdw)) / zpiter);
    ztiter = thermo.t_ref() * fast_exp_f64(zkappa2 * fast_ln_f64(RATM / zpiter));

    let zcws2 = thermo.c_liquid() + zdel * (RCS - thermo.c_liquid());
    let zlhz = c.zlhzw + zdel * (c.zlhzi - c.zlhzw);
    for _ in 0..nbiter {
        if ztiter.is_nan() {
            return f64::NAN;
        }
        let ln_t = fast_ln_f64(ztiter.max(1.0));
        let zew2 = fast_exp_f64(ln_foew_from_lnt_with_tc(ztiter, ln_t, zdel, thermo));
        let zlh = thermo.folh(ztiter, zdel);
        let zlstc2 = zlh / ztiter + zcws2 * thermo.rv() / (zlh / ztiter);
        let zrs = c.zrdsv * zew2 / (RATM - zew2);
        let zf =
            zs2 - thermo.cp_dry() * ln_t + thermo.rd() * fast_ln_f64(RATM - zew2) - zrs * zlstc2;
        let zdf = -thermo.cp_dry() / ztiter
            - zrs
                * ((RATM / (RATM - zew2)) * zlstc2 * zlh / (thermo.rv() * ztiter * ztiter)
                    + zcws2 * thermo.rv() * zlhz / (zlh * zlh)
                    + (thermo.cp_vapor() - zcws2) / ztiter);
        ztiter -= zf / zdf;
    }

    ztiter
}

/// Single-point authentic OpenIFS CY49R1 `PPTHPW` (`pp_obs/ppthpw.F90:201-435`).
///
/// Computes the moist irreversible pseudo-adiabatic wet-bulb potential temperature
/// $\theta'_w$ \[K\] at `(p, t, qv, ql, qi)` using Geleyn/Marquet's 3-stage Newton-Raphson solver.
#[inline]
pub fn ppthpw_point(p: f64, t: f64, qv: f64, ql: f64, qi: f64, lneige: bool, nbiter: usize) -> f64 {
    let thermo = default_custom_thermo();
    let c = PpThpwConsts::from_thermo(&thermo, PpThpwConfig::default());
    ppthpw_point_with_consts(p, t, qv, ql, qi, lneige, nbiter, &c, &thermo)
}

/// Single-point OpenIFS CY49R1 `PPTHPW` with custom [`ThermodynamicConstants`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_point_with_constants(
    p: f64,
    t: f64,
    qv: f64,
    ql: f64,
    qi: f64,
    lneige: bool,
    nbiter: usize,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    ppthpw_point_with_config(
        p,
        t,
        qv,
        ql,
        qi,
        lneige,
        nbiter,
        &PpThpwConfig::default(),
        Some(constants),
    )
}

/// Single-point OpenIFS CY49R1 `PPTHPW` with explicit [`PpThpwConfig`] and optional
/// [`ThermodynamicConstants`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_point_with_config(
    p: f64,
    t: f64,
    qv: f64,
    ql: f64,
    qi: f64,
    lneige: bool,
    nbiter: usize,
    config: &PpThpwConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<f64> {
    config.validate()?;
    let tc = resolve_custom_thermo(constants)?;
    let c = PpThpwConsts::from_thermo(&tc, *config);
    Ok(ppthpw_point_with_consts(
        p, t, qv, ql, qi, lneige, nbiter, &c, &tc,
    ))
}

/// Batched OpenIFS CY49R1 `PPTHPW` on explicit 1D or 2D pressures in 256-column tiles.
#[allow(clippy::too_many_arguments)]
pub fn ppthpw<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    nbiter: usize,
) -> Result<Vec<T>> {
    ppthpw_with_config(
        temperature,
        qv,
        ql,
        qi,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        nbiter,
        &PpThpwConfig::default(),
        None,
    )
}

/// Batched OpenIFS CY49R1 `PPTHPW` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_with_constants<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    nbiter: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    ppthpw_with_config(
        temperature,
        qv,
        ql,
        qi,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        nbiter,
        &PpThpwConfig::default(),
        Some(constants),
    )
}

/// Batched OpenIFS CY49R1 `PPTHPW` with explicit [`PpThpwConfig`] and optional
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_with_config<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    nbiter: usize,
    config: &PpThpwConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    config.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    ppthpw_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(qv),
        ql.map(FloatSliceIn::from_slice),
        qi.map(FloatSliceIn::from_slice),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        ncol,
        nlev,
        lneige,
        nbiter,
        config,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `PPTHPW` directly on hybrid model levels `(ak, bk, ps)` in 256-col tiles
/// (zero 3D pressure allocation).
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_hybrid<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    nbiter: usize,
) -> Result<Vec<T>> {
    ppthpw_hybrid_with_config(
        temperature,
        qv,
        ql,
        qi,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        nbiter,
        &PpThpwConfig::default(),
        None,
    )
}

/// Batched OpenIFS CY49R1 `PPTHPW` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    nbiter: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    ppthpw_hybrid_with_config(
        temperature,
        qv,
        ql,
        qi,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        nbiter,
        &PpThpwConfig::default(),
        Some(constants),
    )
}

/// Batched OpenIFS CY49R1 `PPTHPW` on hybrid levels with explicit [`PpThpwConfig`] and optional
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_hybrid_with_config<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    nbiter: usize,
    config: &PpThpwConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    config.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    ppthpw_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(qv),
        ql.map(FloatSliceIn::from_slice),
        qi.map(FloatSliceIn::from_slice),
        PressureCoordMode::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        lneige,
        nbiter,
        config,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ppthpw_eval_col(
    p_slice: &[f64],
    t_col: &[f64],
    qv_col: &[f64],
    ql_col: Option<&[f64]>,
    qi_col: Option<&[f64]>,
    lneige: bool,
    nbiter: usize,
    consts: &PpThpwConsts,
    thermo: &CustomThermo,
    dst: &mut [f64],
) {
    for k in 0..dst.len() {
        dst[k] = ppthpw_point_with_consts(
            p_slice[k],
            t_col[k],
            qv_col[k],
            ql_col.map_or(0.0, |a| a[k]),
            qi_col.map_or(0.0, |a| a[k]),
            lneige,
            nbiter,
            consts,
            thermo,
        );
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ppthpw_tile(
    temperature: FloatSliceIn<'_>,
    qv: FloatSliceIn<'_>,
    ql: Option<FloatSliceIn<'_>>,
    qi: Option<FloatSliceIn<'_>>,
    p_mode: PressureCoordMode<'_>,
    nlev: usize,
    lneige: bool,
    nbiter: usize,
    consts: &PpThpwConsts,
    thermo: &CustomThermo,
    col_start: usize,
    mut out_chunk: FloatSliceOut<'_>,
) {
    let tile_cols = out_chunk.len() / nlev;
    let is_hybrid = matches!(p_mode, PressureCoordMode::Hybrid { .. });
    let mut presh = vec![0.0_f64; if is_hybrid { nlev + 1 } else { 0 }];
    let mut presf = vec![0.0_f64; if is_hybrid { nlev } else { 0 }];
    let mut t_buf = ColBuf::for_slice(temperature, nlev);
    let mut qv_buf = ColBuf::for_slice(qv, nlev);
    let mut ql_buf = ColBuf::for_opt_slice(ql, nlev);
    let mut qi_buf = ColBuf::for_opt_slice(qi, nlev);
    let mut out_buf = ColBuf::for_f64_out(nlev, out_chunk.is_f32());

    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let p_slice: &[f64] = match p_mode {
            PressureCoordMode::Pres1D(p) => p,
            PressureCoordMode::Pres2D(p) => &p[base..base + nlev],
            PressureCoordMode::Hybrid { ak, bk, ps } => {
                gphpre_presf_col(ak, bk, ps[j], &mut presh, &mut presf);
                &presf
            }
        };
        let t_col = temperature.read_col_into(base, nlev, &mut t_buf);
        let qv_col = qv.read_col_into(base, nlev, &mut qv_buf);
        let ql_col = ql.map(|a| a.read_col_into(base, nlev, &mut ql_buf));
        let qi_col = qi.map(|a| a.read_col_into(base, nlev, &mut qi_buf));
        let dst = out_chunk.as_f64_out(local_j * nlev, nlev, &mut out_buf);
        ppthpw_eval_col(
            p_slice, t_col, qv_col, ql_col, qi_col, lneige, nbiter, consts, thermo, dst,
        );
        out_chunk.commit_f64_out(local_j * nlev, nlev, &out_buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn ppthpw_unified_impl(
    temperature: FloatSliceIn<'_>,
    qv: FloatSliceIn<'_>,
    ql: Option<FloatSliceIn<'_>>,
    qi: Option<FloatSliceIn<'_>>,
    p_mode: PressureCoordMode<'_>,
    ncol: usize,
    nlev: usize,
    lneige: bool,
    nbiter: usize,
    config: &PpThpwConfig,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    let caller = if matches!(p_mode, PressureCoordMode::Hybrid { .. }) {
        "ppthpw_hybrid"
    } else {
        "ppthpw"
    };
    if ncol == 0 || nlev == 0 || nbiter == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires ncol >= 1, nlev >= 1, nbiter >= 1, got ({ncol}, {nlev}, {nbiter})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total || qv.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and qv length {total}"),
            format!("({}, {})", temperature.len(), qv.len()),
        ));
    }
    if let Some(c) = ql {
        if c.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("ql length {total}"),
                c.len().to_string(),
            ));
        }
    }
    if let Some(c) = qi {
        if c.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("qi length {total}"),
                c.len().to_string(),
            ));
        }
    }
    validate_pressure_mode_dims(p_mode, ncol, nlev, caller, false)?;

    let consts = PpThpwConsts::from_thermo(thermo, *config);
    let mut out = FloatVecOut::zeroed(total, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(total),
        tile_cols * nlev,
        tile_cols,
        || (),
        |(), col_start, chunk| {
            ppthpw_tile(
                temperature,
                qv,
                ql,
                qi,
                p_mode,
                nlev,
                lneige,
                nbiter,
                &consts,
                thermo,
                col_start,
                chunk,
            );
        },
    );
    Ok(out)
}

// ===========================================================================
// 5. `FPCINCAPE` & `FPCICA` (`fullpos/fpcincape.F90`, `fullpos/fpcica.F90`, CY49R1)
// ===========================================================================

/// Configuration controlling OpenIFS CY49R1 `FPCICA` / `FPCINCAPE` parcel ascent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapeConfig {
    /// OpenIFS `KCAPETYPE`:
    /// - `1`: lowest model level (surface-based SBCAPE)
    /// - `2`: most unstable parcel for `jlev >= ncapepsd` (MUCAPE)
    /// - `3`: 2m screen-level CLS parcel
    /// - `5`: maximum of CLS parcel (`3`) and upper-air MUCAPE (`2`)
    /// - `6`: mixed-layer CAPE (MLCAPE / MUMLCAPE when `ldmul == true`)
    pub cape_type: i32,
    /// If true (`LDMUL`), search most unstable parcel in `KCAPETYPE = 2 | 6`;
    /// if false with `KCAPETYPE = 6`, compute surface-based MLCAPE from lowest layer only.
    pub ldmul: bool,
    /// Entrainment rate `PENTRA` [m-1] (`0.0` = undiluted parcel ascent, `yomfpc.F90:334`).
    pub pentra: f64,
    /// Mixed-layer depth `PMLDEP` \[Pa\] for `KCAPETYPE = 6` (default `5000.0 Pa` = 50 hPa).
    pub pmldep: f64,
    /// Number of Newton-Raphson iterations `NCAPEITER` (default `5`).
    pub ncapeiter: usize,
    /// 1-based topmost model level index `NTCVIM` (`1..=nlev`, default `1`).
    pub ntcvim: usize,
    /// Fraction `GCAPEPSD` of surface pressure defining parcel launch search layer (default `0.65`).
    pub gcapepsd: f64,
    /// Optional explicit 1-based `NCAPEPSD` level overriding `gcapepsd`.
    pub ncapepsd: Option<usize>,
    /// Tiedtke–Bechtold humidity-dependent entrainment (`LADAE`, default `false`).
    pub ladae: bool,
    /// Humidity-dependent entrainment factor `(ladae_rh_factor - RH)` in `LADAE` (default `1.3`).
    pub ladae_rh_factor: f64,
    /// Minimum CAPE [J kg-1] threshold (`GCAPEMIN`) below which CIN takes `gmiscinv` (default `1.0`).
    pub gcapemin: f64,
    /// Upper clamp `GCINMAX` (<= 0) for valid CIN [J kg-1] (default `0.0`).
    pub gcinmax: f64,
    /// Missing CIN sentinel `GMISCINV` when `CAPE < gcapemin` (default `0.0`; pass `1000.0` or `f64::NAN`).
    pub gmiscinv: f64,
    /// Ice phase switch `LNEIGE` for screen-level CLS conversion in `FPCICA` (default `true`).
    pub lneige: bool,
}

impl Default for CapeConfig {
    fn default() -> Self {
        Self {
            cape_type: 2,
            ldmul: true,
            pentra: 0.0,
            pmldep: 5_000.0,
            ncapeiter: 5,
            ntcvim: 1,
            gcapepsd: 0.65,
            ncapepsd: None,
            ladae: false,
            ladae_rh_factor: 1.3,
            gcapemin: 1.0,
            gcinmax: 0.0,
            gmiscinv: 0.0,
            lneige: true,
        }
    }
}

/// Output bundle of OpenIFS CY49R1 `FPCICA` / `FPCINCAPE`.
#[derive(Debug, Clone)]
pub struct CapeCinResult<T: FullposFloat> {
    /// CAPE [J kg-1] `(ncol,)`.
    pub cape: Vec<T>,
    /// CIN [J kg-1] (negative when inhibition present, `gmiscinv` if no LFC) `(ncol,)`.
    pub cin: Vec<T>,
    /// 1-based LCL level index (`-1` if not found) `(ncol,)`.
    pub lcl_level: Vec<i32>,
    /// 1-based LFC level index (`-1` if not found) `(ncol,)`.
    pub lfc_level: Vec<i32>,
    /// 1-based EL / LNB level index (`-1` if not found) `(ncol,)`.
    pub el_level: Vec<i32>,
    /// LCL pressure \[Pa\] (`NaN` if `lcl_level == -1`) `(ncol,)`.
    pub lcl_pressure: Vec<T>,
    /// LFC pressure \[Pa\] (`NaN` if `lfc_level == -1`) `(ncol,)`.
    pub lfc_pressure: Vec<T>,
    /// EL / LNB pressure \[Pa\] (`NaN` if `el_level == -1`) `(ncol,)`.
    pub el_pressure: Vec<T>,
    /// Screen-level convective temperature `TCVS` \[K\] (`0.0` if CLS inputs not given / not reached) `(ncol,)`.
    pub tcvs: Vec<T>,
    /// Lowest-layer mixed-layer CAPE `MLCAPE` [J kg-1] (populated when `cape_type == 6`) `(ncol,)`.
    pub mlcape: Vec<T>,
}

/// Numerical and physical guard bounds for OpenIFS `FPCINCAPE` / `FPCICA` parcel ascent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapeBounds {
    pub t_min: f64,
    pub t_max: f64,
    pub q_min: f64,
    pub q_max: f64,
    pub min_deriv: f64,
}

impl Default for CapeBounds {
    fn default() -> Self {
        Self {
            t_min: 150.0,
            t_max: 400.0,
            q_min: 1.0e-7,
            q_max: 1.0 - 1.0e-7,
            min_deriv: 1000.0,
        }
    }
}

impl CapeBounds {
    /// Construct bounds from the active process-wide [`fullpos_core::runtime_config`].
    pub fn from_runtime_config() -> Self {
        Self {
            t_min: fullpos_core::runtime_config::cape_t_min(),
            t_max: fullpos_core::runtime_config::cape_t_max(),
            q_min: fullpos_core::runtime_config::cape_q_min(),
            q_max: fullpos_core::runtime_config::cape_q_max(),
            min_deriv: fullpos_core::runtime_config::cape_min_deriv(),
        }
    }

    /// Validate parcel ascent numerical and physical guard bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.t_min.is_finite() || self.t_min <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CapeBounds::t_min must be positive and finite, got {}",
                self.t_min
            )));
        }
        if !self.t_max.is_finite() || self.t_max <= self.t_min {
            return Err(FullposError::InvalidArgument(format!(
                "CapeBounds::t_max ({}) must be finite and > t_min ({})",
                self.t_max, self.t_min
            )));
        }
        if !self.q_min.is_finite() || self.q_min <= 0.0 || self.q_min >= 0.5 {
            return Err(FullposError::InvalidArgument(format!(
                "CapeBounds::q_min must be in (0.0, 0.5), got {}",
                self.q_min
            )));
        }
        if !self.q_max.is_finite() || self.q_max <= self.q_min || self.q_max > 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CapeBounds::q_max ({}) must be in (q_min={}, 1.0]",
                self.q_max, self.q_min
            )));
        }
        if !self.min_deriv.is_finite() || self.min_deriv <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CapeBounds::min_deriv must be positive and finite, got {}",
                self.min_deriv
            )));
        }
        Ok(())
    }
}

struct CapeCinResultErased {
    cape: FloatVecOut,
    cin: FloatVecOut,
    lcl_level: Vec<i32>,
    lfc_level: Vec<i32>,
    el_level: Vec<i32>,
    lcl_pressure: FloatVecOut,
    lfc_pressure: FloatVecOut,
    el_pressure: FloatVecOut,
    tcvs: FloatVecOut,
    mlcape: FloatVecOut,
}

impl CapeCinResultErased {
    #[inline]
    fn into_typed<T: FullposFloat>(self) -> Result<CapeCinResult<T>> {
        Ok(CapeCinResult {
            cape: self.cape.into_vec()?,
            cin: self.cin.into_vec()?,
            lcl_level: self.lcl_level,
            lfc_level: self.lfc_level,
            el_level: self.el_level,
            lcl_pressure: self.lcl_pressure.into_vec()?,
            lfc_pressure: self.lfc_pressure.into_vec()?,
            el_pressure: self.el_pressure.into_vec()?,
            tcvs: self.tcvs.into_vec()?,
            mlcape: self.mlcape.into_vec()?,
        })
    }
}

/// Precomputed column-invariant top-prefix reciprocals and `ln(p_{k-1}/p_k)` for pure-pressure
/// upper levels of hybrid grids (`n_pure_p`) or 1D constant-pressure grids (`nlev`), eliminating
/// redundant `1/p` and `ln` calls in [`prepare_cape_col_env`].
struct CapeTopPrefix {
    n_pure_p: usize,
    inv_p_top: Vec<f64>,
    zlog_top: Vec<f64>,
}

impl CapeTopPrefix {
    fn from_pressures(p_top: &[f64]) -> Self {
        let n = p_top.len();
        let mut inv_p_top = vec![0.0_f64; n];
        let mut zlog_top = vec![0.0_f64; n];
        for k in 0..n {
            inv_p_top[k] = 1.0 / p_top[k];
        }
        for k in 1..n {
            zlog_top[k] = fast_ln_f64(p_top[k - 1] / p_top[k]);
        }
        Self {
            n_pure_p: n,
            inv_p_top,
            zlog_top,
        }
    }
}

/// Single-column scratch buffers reused across all launch levels inside a Rayon worker.
///
/// Populated once per column via [`prepare_cape_col_env`] so `MUCAPE` / `MUMLCAPE` / `MU+CLS`
/// (`cape_type = 2, 5, 6`) hoist all column-invariant environmental saturation, virtual temperature,
/// reciprocal pressures, `ln(p)` ratios, layer depth, and potential-temperature computations out
/// of the ~50 launch-level `FPCINCAPE` iterations per column.
struct CapeColScratch {
    ztin: Vec<f64>,
    zqvin: Vec<f64>,
    zqsenv: Vec<f64>,
    inv_prp: Vec<f64>,
    ztv2: Vec<f64>,
    zrt_env_zdlog: Vec<f64>,
    zlog_up: Vec<f64>,
    zbin: Vec<f64>,
    zdz: Vec<f64>,
    rh_env: Vec<f64>,
    ztheta_env: Vec<f64>,
    foew_tmin: f64,
    zbin_dirty: bool,
}

impl CapeColScratch {
    #[cfg(test)]
    fn for_config(max_lev: usize, has_entrainment: bool, ladae: bool, need_theta: bool) -> Self {
        let bounds = CapeBounds::default();
        let thermo = default_custom_thermo();
        Self::for_config_with_tc(
            max_lev,
            has_entrainment,
            ladae,
            need_theta,
            &bounds,
            &thermo,
        )
    }

    fn for_config_with_tc(
        max_lev: usize,
        has_entrainment: bool,
        ladae: bool,
        need_theta: bool,
        bounds: &CapeBounds,
        thermo: &CustomThermo,
    ) -> Self {
        Self {
            ztin: vec![0.0; max_lev],
            zqvin: vec![0.0; max_lev],
            zqsenv: vec![0.0; max_lev],
            inv_prp: vec![0.0; max_lev],
            ztv2: vec![0.0; max_lev],
            zrt_env_zdlog: vec![0.0; max_lev],
            zlog_up: vec![0.0; max_lev],
            zbin: if has_entrainment {
                vec![0.0; max_lev]
            } else {
                Vec::new()
            },
            zdz: if has_entrainment {
                vec![0.0; max_lev]
            } else {
                Vec::new()
            },
            rh_env: if has_entrainment && ladae {
                vec![0.0; max_lev]
            } else {
                Vec::new()
            },
            ztheta_env: if need_theta {
                vec![0.0; max_lev]
            } else {
                Vec::new()
            },
            foew_tmin: fast_foew_f64_with_tc(
                bounds.t_min,
                fortran_step(thermo.t_ref() - bounds.t_min),
                thermo,
            ),
            zbin_dirty: false,
        }
    }

    #[cfg(test)]
    fn new(max_lev: usize) -> Self {
        Self::for_config(max_lev, true, true, true)
    }
}

/// Precompute all column-invariant environmental profiles for `FPCINCAPE` / `FPCICA` ONCE per
/// column (called fresh on `(ext_t, ext_p, ext_q)` for `cape_type == 3 | 5`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn prepare_cape_col_env(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    cfg: &CapeConfig,
    need_theta: bool,
    top_prefix: Option<&CapeTopPrefix>,
    scratch: &mut CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    let klev = pt.len();
    let has_entrainment = cfg.pentra > 0.0;
    let m = top_prefix.map_or(0, |tp| tp.n_pure_p.min(klev));

    if let Some(tp) = top_prefix {
        scratch.inv_prp[..m].copy_from_slice(&tp.inv_p_top[..m]);
        for k in 0..m {
            let tk = pt[k].clamp(bounds.t_min, bounds.t_max);
            let qk = pqv[k].clamp(bounds.q_min, bounds.q_max);
            let qsk = foqs_with_tc(
                fast_foew_f64_with_tc(tk, fortran_step(thermo.t_ref() - tk), thermo)
                    * scratch.inv_prp[k],
                *thermo,
            );
            scratch.ztin[k] = tk;
            scratch.zqvin[k] = qk;
            scratch.zqsenv[k] = qsk;
            scratch.ztv2[k] = tk * (1.0 + thermo.retv() * qk);
            if has_entrainment {
                scratch.zbin[k] = 0.0;
            }
        }
    }

    for k in m..klev {
        let tk = pt[k].clamp(bounds.t_min, bounds.t_max);
        let qk = pqv[k].clamp(bounds.q_min, bounds.q_max);
        let inv_p = 1.0 / prp[k];
        let qsk = foqs_with_tc(
            fast_foew_f64_with_tc(tk, fortran_step(thermo.t_ref() - tk), thermo) * inv_p,
            *thermo,
        );
        scratch.ztin[k] = tk;
        scratch.zqvin[k] = qk;
        scratch.zqsenv[k] = qsk;
        scratch.inv_prp[k] = inv_p;
        scratch.ztv2[k] = tk * (1.0 + thermo.retv() * qk);
        if has_entrainment {
            scratch.zbin[k] = 0.0;
        }
    }
    scratch.zbin_dirty = false;

    if let Some(tp) = top_prefix {
        if m > 1 {
            scratch.zlog_up[1..m].copy_from_slice(&tp.zlog_top[1..m]);
            for k in 1..m {
                let zrt_env = thermo.r_moist(scratch.zqvin[k - 1]) * scratch.ztin[k - 1];
                scratch.zrt_env_zdlog[k - 1] = zrt_env * (-scratch.zlog_up[k]);
            }
        }
    }
    for k in m.max(1)..klev {
        let zlog = fast_ln_f64(prp[k - 1] / prp[k]);
        scratch.zlog_up[k] = zlog;
        let zrt_env = thermo.r_moist(scratch.zqvin[k - 1]) * scratch.ztin[k - 1];
        scratch.zrt_env_zdlog[k - 1] = zrt_env * (-zlog);
    }
    scratch.zrt_env_zdlog[klev - 1] = 0.0;

    if has_entrainment {
        for k in 1..klev {
            scratch.zdz[k] = (prp[k] - prp[k - 1]) / (0.5 * (prp[k] + prp[k - 1]))
                * thermo.r_moist(0.5 * (scratch.zqvin[k] + scratch.zqvin[k - 1]))
                * 0.5
                * (scratch.ztin[k] + scratch.ztin[k - 1])
                / thermo.g();
        }
        if cfg.ladae {
            for k in 0..klev {
                scratch.rh_env[k] = (scratch.zqvin[k] / scratch.zqsenv[k]).min(1.0);
            }
        }
    }
    if need_theta {
        let rkappa = thermo.rkappa();
        for k in 0..klev {
            scratch.ztheta_env[k] = scratch.ztin[k] * (RATM / prp[k]).powf(rkappa);
        }
    }
}

/// Mutable state of an ascending parcel in `FPCINCAPE`.
#[derive(Clone, Copy)]
pub(crate) struct CapeParcelState {
    pub(crate) zt: f64,
    pub(crate) zqv: f64,
    /// Exact saturation specific humidity `foqs(foew(zt) / prp[k])` carried from the previous
    /// level's converged ascent step (or `zqsenv[ilevst-1]` at launch), eliminating redundant
    /// `FOEW` evaluations with zero precision loss.
    pub(crate) cached_zqs: Option<f64>,
    pub(crate) pcape: f64,
    pub(crate) pcin: f64,
    pub(crate) klcl: i32,
    pub(crate) kfcl: i32,
    pub(crate) klnb: i32,
    pub(crate) iprevious_null_zrt: i32,
    pub(crate) zqscl: f64,
}

impl CapeParcelState {
    #[inline(always)]
    pub(crate) fn new(zt: f64, zqv: f64, cached_zqs: Option<f64>, zqscl: f64) -> Self {
        Self {
            zt,
            zqv,
            cached_zqs,
            pcape: 0.0,
            pcin: 0.0,
            klcl: -1,
            kfcl: -1,
            klnb: -1,
            iprevious_null_zrt: 999_999,
            zqscl,
        }
    }

    #[inline(always)]
    pub(crate) fn finalize(self, cfg: &CapeConfig) -> (f64, f64, i32, i32, i32) {
        if !self.pcape.is_finite() || !self.pcin.is_finite() {
            return (f64::NAN, f64::NAN, -1, -1, -1);
        }
        let pcin = if self.pcape >= cfg.gcapemin {
            cfg.gcinmax.min(self.pcin)
        } else {
            cfg.gmiscinv
        };
        (self.pcape, pcin, self.klcl, self.kfcl, self.klnb)
    }
}

/// Scalar isobaric supersaturation removal via Newton-Raphson (`fpcincape.F90:256-291`).
///
/// Only called when strictly `st.zqv > zqs`: when `st.zqv == zqs`, `zf == 0.0` at iteration 0
/// so `ztrs` and `zqvrs` are an exact IEEE-754 fixed point (`0` ULP change).
#[cold]
#[inline(never)]
fn fpcincape_supersat_newton_scalar(
    st: &mut CapeParcelState,
    inv_p: f64,
    ncapeiter: usize,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    let mut ztrs = st.zt;
    let zdelarg0 = fortran_step(thermo.t_ref() - st.zt);
    let zl0 = thermo.folh(st.zt, zdelarg0);
    let zderl0 = -thermo.rv() * (thermo.rgamw() + zdelarg0 * thermo.rgamd());
    let mut zqvrs = st.zqv;

    for _ in 0..ncapeiter {
        let d_rs = fortran_step(thermo.t_ref() - ztrs);
        let (zzfoew, dlew) = fast_foew_and_fodlew_f64_with_tc(ztrs, d_rs, *thermo);
        let pesp = zzfoew * inv_p;
        zqvrs = foqs_with_tc(pesp, *thermo);
        let zcp = thermo.cp_dry() * (1.0 - zqvrs) + thermo.cp_vapor() * zqvrs;
        let zfderqs = fodqs_with_tc(zqvrs, pesp, dlew, thermo);
        let zf = zcp * (ztrs - st.zt) + zl0 * (zqvrs - st.zqv);
        let zderi = zcp
            + ((thermo.cp_vapor() - thermo.cp_dry()) * (ztrs - st.zt) + zl0) * zfderqs
            + zderl0 * (zqvrs - st.zqv);
        let ztrs_new = (ztrs - zf / zderi.max(bounds.min_deriv)).clamp(bounds.t_min, bounds.t_max);
        if ztrs_new == ztrs {
            break;
        }
        ztrs = ztrs_new;
    }

    st.zt = ztrs;
    st.zqv = zqvrs;
}

/// 4-lane lockstep isobaric supersaturation removal via Newton-Raphson (`fpcincape.F90:256-291`).
///
/// Invoked when all 4 lanes are simultaneously supersaturated (`st.zqv > zqs[i]`), which occurs
/// across ~45 cold upper-tropospheric / stratospheric levels on L137 where `q_sat < q_min`,
/// keeping all 4 lanes in lockstep AVX2 SIMD (`0.0` ULP bit-exact with 4 scalar calls).
#[inline(always)]
fn fpcincape_supersat_newton_4(
    states: &mut [CapeParcelState; 4],
    inv_p: f64,
    ncapeiter: usize,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    let zt0 = [states[0].zt, states[1].zt, states[2].zt, states[3].zt];
    let zqv0 = [states[0].zqv, states[1].zqv, states[2].zqv, states[3].zqv];
    let mut ztrs = zt0;
    let mut zqvrs = zqv0;
    let mut zl0 = [0.0_f64; 4];
    let mut zderl0 = [0.0_f64; 4];
    for i in 0..4 {
        let d0 = fortran_step(thermo.t_ref() - zt0[i]);
        zl0[i] = thermo.folh(zt0[i], d0);
        zderl0[i] = -thermo.rv() * (thermo.rgamw() + d0 * thermo.rgamd());
    }
    let mut converged = [false; 4];

    for _ in 0..ncapeiter {
        let d_rs = [
            fortran_step(thermo.t_ref() - ztrs[0]),
            fortran_step(thermo.t_ref() - ztrs[1]),
            fortran_step(thermo.t_ref() - ztrs[2]),
            fortran_step(thermo.t_ref() - ztrs[3]),
        ];
        let (zzfoew, dlew) = fast_foew_and_fodlew_f64x4_with_tc(ztrs, d_rs, thermo);
        for i in 0..4 {
            let pesp = zzfoew[i] * inv_p;
            let qv_i = foqs_with_tc(pesp, *thermo);
            let zcp = thermo.cp_dry() * (1.0 - qv_i) + thermo.cp_vapor() * qv_i;
            let zfderqs = fodqs_with_tc(qv_i, pesp, dlew[i], thermo);
            let dt = ztrs[i] - zt0[i];
            let dq = qv_i - zqv0[i];
            let zf = zcp * dt + zl0[i] * dq;
            let zderi = zcp
                + ((thermo.cp_vapor() - thermo.cp_dry()) * dt + zl0[i]) * zfderqs
                + zderl0[i] * dq;
            let ztrs_new =
                (ztrs[i] - zf / zderi.max(bounds.min_deriv)).clamp(bounds.t_min, bounds.t_max);
            zqvrs[i] = qv_i;
            converged[i] = ztrs_new == ztrs[i];
            ztrs[i] = ztrs_new;
        }
        if converged[0] && converged[1] && converged[2] && converged[3] {
            break;
        }
    }

    for i in 0..4 {
        states[i].zt = ztrs[i];
        states[i].zqv = zqvrs[i];
    }
}

/// Shared point-level undiluted parcel ascent step across monolithic `FPCINCAPE` and streaming `StreamingCapeCinAccumulator`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fpcincape_ascent_point_undiluted(
    st: &mut CapeParcelState,
    is_sat: bool,
    inv_p_prev: f64,
    zlog: f64,
    foew_tmin: f64,
    ncapeiter: usize,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    let zt1 = st.zt;
    let zqv1 = st.zqv;
    if !zt1.is_finite() || !zqv1.is_finite() || !inv_p_prev.is_finite() || !zlog.is_finite() {
        st.zt = f64::NAN;
        st.zqv = f64::NAN;
        st.cached_zqs = None;
        return;
    }
    let mut zzt = zt1;

    if is_sat {
        let zdelarg = fortran_step(thermo.t_ref() - zt1);
        let zderl = -thermo.rv() * (thermo.rgamw() + zdelarg * thermo.rgamd());
        let l_base = thermo.lv() + zdelarg * RLMLT;
        let l_slope = (thermo.cp_vapor() - thermo.c_liquid()) + zdelarg * (thermo.c_liquid() - RCS);
        if zlog < 0.0 && zt1 == bounds.t_min {
            let qsat_tmin = foqs_with_tc(foew_tmin * inv_p_prev, *thermo);
            let zrdlog_tmin = thermo.r_moist(qsat_tmin) * zlog;
            let zl_tmin = l_base + l_slope * (bounds.t_min - thermo.t_ref());
            if zl_tmin * (qsat_tmin - zqv1) - bounds.t_min * zrdlog_tmin >= 0.0 {
                st.zt = bounds.t_min;
                st.zqv = qsat_tmin;
                st.cached_zqs = Some(qsat_tmin);
                return;
            }
        }
        let mut converged_qsat: Option<f64> = None;
        for _ in 0..ncapeiter {
            let d_t = fortran_step(thermo.t_ref() - zzt);
            let (zzfoew, dlew) = fast_foew_and_fodlew_f64_with_tc(zzt, d_t, *thermo);
            let pesp = zzfoew * inv_p_prev;
            let zzqv = foqs_with_tc(pesp, *thermo);
            let zl = l_base + l_slope * (zzt - thermo.t_ref());
            let zrdlog = thermo.r_moist(zzqv) * zlog;
            let zcp = thermo.cp_dry() * (1.0 - zzqv) + thermo.cp_vapor() * zzqv;
            let zfderqs = fodqs_with_tc(zzqv, pesp, dlew, thermo);
            let dt_mix = zzt - zt1;
            let dq_mix = zzqv - zqv1;
            let zf = zcp * dt_mix + zl * dq_mix - zzt * zrdlog;
            let zderi = zcp
                + ((thermo.cp_vapor() - thermo.cp_dry()) * dt_mix + zl
                    - (thermo.rv() - thermo.rd()) * zzt * zlog)
                    * zfderqs
                + dq_mix * zderl
                - zrdlog;
            let zzt_new =
                (zzt - zf / zderi.max(bounds.min_deriv)).clamp(bounds.t_min, bounds.t_max);
            if zzt_new == zzt {
                converged_qsat = Some(zzqv);
                break;
            }
            zzt = zzt_new;
            if zlog < 0.0 && zzt == bounds.t_min {
                let qsat_tmin = foqs_with_tc(foew_tmin * inv_p_prev, *thermo);
                let zrdlog_tmin = thermo.r_moist(qsat_tmin) * zlog;
                let zcp_tmin = thermo.cp_dry() * (1.0 - qsat_tmin) + thermo.cp_vapor() * qsat_tmin;
                let zl_tmin = l_base + l_slope * (bounds.t_min - thermo.t_ref());
                if zcp_tmin * (bounds.t_min - zt1) + zl_tmin * (qsat_tmin - zqv1)
                    - bounds.t_min * zrdlog_tmin
                    >= 0.0
                {
                    converged_qsat = Some(qsat_tmin);
                    break;
                }
            }
        }
        st.zt = zzt;
        let qsat_next = match converged_qsat {
            Some(q) => q,
            None => foqs_with_tc(
                fast_foew_f64_with_tc(zzt, fortran_step(thermo.t_ref() - zzt), thermo) * inv_p_prev,
                *thermo,
            ),
        };
        st.zqv = qsat_next;
        st.cached_zqs = Some(qsat_next);
    } else {
        if zlog < 0.0 && zt1 == bounds.t_min {
            let qsat_tmin = foqs_with_tc(foew_tmin * inv_p_prev, *thermo);
            st.zt = bounds.t_min;
            st.cached_zqs = Some(qsat_tmin);
            return;
        }
        let mut converged_qsat: Option<f64> = None;
        for _ in 0..ncapeiter {
            let d_t = fortran_step(thermo.t_ref() - zzt);
            let zzfoew = fast_foew_f64_with_tc(zzt, d_t, thermo);
            let zzqv = foqs_with_tc(zzfoew * inv_p_prev, *thermo);
            let zrdlog = thermo.r_moist(zzqv) * zlog;
            let zcp = thermo.cp_dry() * (1.0 - zzqv) + thermo.cp_vapor() * zzqv;
            let zf = zcp * (zzt - zt1) - zzt * zrdlog;
            let zderi = zcp - zrdlog;
            let zzt_new =
                (zzt - zf / zderi.max(bounds.min_deriv)).clamp(bounds.t_min, bounds.t_max);
            if zzt_new == zzt {
                converged_qsat = Some(zzqv);
                break;
            }
            zzt = zzt_new;
            if zlog < 0.0 && zzt == bounds.t_min {
                let qsat_tmin = foqs_with_tc(foew_tmin * inv_p_prev, *thermo);
                let zrdlog_tmin = thermo.r_moist(qsat_tmin) * zlog;
                let zcp_tmin = thermo.cp_dry() * (1.0 - qsat_tmin) + thermo.cp_vapor() * qsat_tmin;
                if zcp_tmin * (bounds.t_min - zt1) - bounds.t_min * zrdlog_tmin >= 0.0 {
                    converged_qsat = Some(qsat_tmin);
                    break;
                }
            }
        }
        st.zt = zzt;
        // st.zqv unchanged for undiluted dry ascent
        st.cached_zqs = converged_qsat;
    }
}

#[cold]
#[inline(never)]
fn fpcincape_ascent_scalar_undiluted(
    st: &mut CapeParcelState,
    is_sat: bool,
    k: usize,
    ncapeiter: usize,
    scratch: &CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    fpcincape_ascent_point_undiluted(
        st,
        is_sat,
        scratch.inv_prp[k - 1],
        scratch.zlog_up[k],
        scratch.foew_tmin,
        ncapeiter,
        bounds,
        thermo,
    );
}

/// Shared buoyancy, saturation check, supersaturation Newton, and LCL/LFC/LNB update
/// for both undiluted (`fpcincape_step_point_undiluted`) and entraining (`fpcincape_col`) ascent.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fpcincape_buoyancy_step(
    st: &mut CapeParcelState,
    jlev: usize,
    is_launch: bool,
    inv_p_k: f64,
    ztv2_k: f64,
    zrt_env_zdlog_k: f64,
    zqsenv_k: f64,
    gcapemin: f64,
    ncapeiter: usize,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> bool {
    if !st.pcape.is_finite()
        || !st.pcin.is_finite()
        || !st.zt.is_finite()
        || !st.zqv.is_finite()
        || !inv_p_k.is_finite()
        || !ztv2_k.is_finite()
        || (!is_launch && !zrt_env_zdlog_k.is_finite())
        || !zqsenv_k.is_finite()
    {
        st.pcape = f64::NAN;
        st.pcin = f64::NAN;
        st.klcl = -1;
        st.kfcl = -1;
        st.klnb = -1;
        return false;
    }
    let zt_clamped = st.zt.clamp(bounds.t_min, bounds.t_max);
    let zqs = match st.cached_zqs {
        Some(qs) if zt_clamped == st.zt => qs,
        _ => foqs_with_tc(
            fast_foew_f64_with_tc(
                zt_clamped,
                fortran_step(thermo.t_ref() - zt_clamped),
                thermo,
            ) * inv_p_k,
            *thermo,
        ),
    };
    st.zt = zt_clamped;
    st.zqv = st.zqv.clamp(bounds.q_min, bounds.q_max);
    let is_sat = st.zqv >= zqs;

    if is_sat && st.zqv > zqs {
        fpcincape_supersat_newton_scalar(st, inv_p_k, ncapeiter, bounds, thermo);
    }

    let zrt = if !is_launch {
        let ztv1 = st.zt * (1.0 + thermo.retv() * st.zqv);
        (ztv1 / ztv2_k - 1.0) * zrt_env_zdlog_k
    } else {
        0.0
    };

    if is_sat && zrt > 0.0 {
        st.pcape += zrt;
    }
    if st.pcape < gcapemin && zrt < 0.0 {
        st.pcin += zrt;
    }

    let jlev_i = jlev as i32;
    if is_sat && st.klcl == -1 {
        st.klcl = jlev_i;
        st.zqscl = zqsenv_k;
    }
    if st.pcape > 0.0 && st.kfcl == -1 {
        st.kfcl = jlev_i;
    }
    if zrt <= 0.0 {
        if jlev_i < st.kfcl && jlev_i < st.iprevious_null_zrt - 1 {
            st.klnb = jlev_i;
        }
        st.iprevious_null_zrt = jlev_i;
    }
    is_sat
}

/// Shared single-level undiluted `FPCINCAPE` buoyancy + ascent update across monolithic and streaming paths.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fpcincape_step_point_undiluted(
    st: &mut CapeParcelState,
    jlev: usize,
    is_launch: bool,
    do_ascent: bool,
    inv_p_k: f64,
    ztv2_k: f64,
    zrt_env_zdlog_k: f64,
    zqsenv_k: f64,
    inv_p_up: f64,
    zlog_up: f64,
    foew_tmin: f64,
    gcapemin: f64,
    ncapeiter: usize,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    let is_sat = fpcincape_buoyancy_step(
        st,
        jlev,
        is_launch,
        inv_p_k,
        ztv2_k,
        zrt_env_zdlog_k,
        zqsenv_k,
        gcapemin,
        ncapeiter,
        bounds,
        thermo,
    );

    if do_ascent {
        fpcincape_ascent_point_undiluted(
            st, is_sat, inv_p_up, zlog_up, foew_tmin, ncapeiter, bounds, thermo,
        );
    }
}

/// Advance one undiluted parcel across `[jlev_lo, ilevst]` (`(jlev_lo..=ilevst).rev()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpcincape_run_range_scalar_undiluted(
    st: &mut CapeParcelState,
    jlev_lo: usize,
    ilevst: usize,
    ntcvim: usize,
    cfg: &CapeConfig,
    scratch: &CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    for jlev in (jlev_lo..=ilevst).rev() {
        let do_ascent = jlev > ntcvim + 1;
        let k = jlev - 1;
        let (inv_p_up, zlog_up) = if do_ascent {
            (scratch.inv_prp[k - 1], scratch.zlog_up[k])
        } else {
            (0.0, 0.0)
        };
        fpcincape_step_point_undiluted(
            st,
            jlev,
            jlev == ilevst,
            do_ascent,
            scratch.inv_prp[k],
            scratch.ztv2[k],
            scratch.zrt_env_zdlog[k],
            scratch.zqsenv[k],
            inv_p_up,
            zlog_up,
            scratch.foew_tmin,
            cfg.gcapemin,
            cfg.ncapeiter,
            bounds,
            thermo,
        );
    }
}

/// Compute mixed-layer initial `(zt, zqv)` for `klevst < 0` (`fpcincape.F90:203-227`).
#[cold]
#[inline(never)]
fn fpcincape_init_mixed_layer(
    prp: &[f64],
    ilevst: usize,
    ntcvim: usize,
    cfg: &CapeConfig,
    record_zbin: bool,
    scratch: &mut CapeColScratch,
    thermo: &CustomThermo,
) -> (f64, f64) {
    let klev = prp.len();
    let mut zmean_theta = 0.0;
    let mut zmean_qv = 0.0;
    let mut zdeno = 0.0;
    let p_st = prp[ilevst - 1];
    for jlev in (ntcvim + 1..=klev).rev() {
        let k = jlev - 1;
        let b = fortran_step(cfg.pmldep + prp[k] - p_st) * fortran_step(p_st - prp[k]);
        if record_zbin {
            scratch.zbin[k] = b;
        }
        zmean_theta += b * scratch.ztheta_env[k];
        zmean_qv += b * scratch.zqvin[k];
        zdeno += b;
    }
    if record_zbin {
        scratch.zbin_dirty = true;
    }
    let denom = zdeno.max(1.0);
    let zt = (zmean_theta / denom) * (RATM / p_st).powf(-thermo.rkappa());
    let zqv = zmean_qv / denom;
    (zt, zqv)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpcincape_col_entraining(
    pt: &[f64],
    pqv: &[f64],
    mut st: CapeParcelState,
    ilevst: usize,
    ntcvim: usize,
    cfg: &CapeConfig,
    scratch: &CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> (f64, f64, i32, i32, i32) {
    // Entraining ascent path (`cfg.pentra > 0.0`, optional Tiedtke-Bechtold `LADAE`)
    for jlev in (ntcvim + 1..=ilevst).rev() {
        let k = jlev - 1;
        let is_sat = fpcincape_buoyancy_step(
            &mut st,
            jlev,
            jlev == ilevst,
            scratch.inv_prp[k],
            scratch.ztv2[k],
            scratch.zrt_env_zdlog[k],
            scratch.zqsenv[k],
            cfg.gcapemin,
            cfg.ncapeiter,
            bounds,
            thermo,
        );

        if !st.pcape.is_finite() || jlev == ntcvim + 1 {
            break;
        }

        let zt1 = st.zt;
        let zqv1 = st.zqv;
        let mut zzt = zt1;
        let zlog = scratch.zlog_up[k];
        let inv_p_prev = scratch.inv_prp[k - 1];
        let zentra = if cfg.ladae {
            let q_ratio = (scratch.zqsenv[k] / st.zqscl).min(1.0);
            (1.0 - scratch.zbin[k])
                * cfg.pentra
                * (cfg.ladae_rh_factor - scratch.rh_env[k])
                * q_ratio.powi(3)
        } else {
            (1.0 - scratch.zbin[k]) * cfg.pentra
        };
        let zmix = (zentra * scratch.zdz[k]).min(1.0);
        let zaugm = 1.0 + zmix;

        if is_sat {
            let zdelarg = fortran_step(thermo.t_ref() - zt1);
            let zderl = -thermo.rv() * (thermo.rgamw() + zdelarg * thermo.rgamd());
            let mut converged_qsat: Option<f64> = None;
            for _ in 0..cfg.ncapeiter {
                let d_t = fortran_step(thermo.t_ref() - zzt);
                let (zzfoew, dlew) = fast_foew_and_fodlew_f64_with_tc(zzt, d_t, *thermo);
                let pesp = zzfoew * inv_p_prev;
                let zzqv = foqs_with_tc(pesp, *thermo);
                let zl = thermo.folh(zzt, zdelarg);
                let zrdlog = thermo.r_moist(zzqv) * zlog;
                let zcp = thermo.cp_dry() * (1.0 - zzqv) + thermo.cp_vapor() * zzqv;
                let zfderqs = fodqs_with_tc(zzqv, pesp, dlew, thermo);
                let dt_mix = zzt * zaugm - zt1 - zmix * pt[k];
                let dq_mix = zzqv * zaugm - zqv1 - zmix * pqv[k];
                let zf = zcp * dt_mix + zl * dq_mix - zzt * zrdlog;
                let zderi = zcp * zaugm
                    + ((thermo.cp_vapor() - thermo.cp_dry()) * dt_mix + zl * zaugm
                        - (thermo.rv() - thermo.rd()) * zzt * zlog)
                        * zfderqs
                    + dq_mix * zderl
                    - zrdlog;
                let zzt_new =
                    (zzt - zf / zderi.max(bounds.min_deriv)).clamp(bounds.t_min, bounds.t_max);
                if zzt_new == zzt {
                    converged_qsat = Some(zzqv);
                    break;
                }
                zzt = zzt_new;
            }
            st.zt = zzt;
            let qsat_next = match converged_qsat {
                Some(q) => q,
                None => foqs_with_tc(
                    fast_foew_f64_with_tc(zzt, fortran_step(thermo.t_ref() - zzt), thermo)
                        * inv_p_prev,
                    *thermo,
                ),
            };
            st.zqv = qsat_next;
            st.cached_zqs = Some(qsat_next);
        } else {
            let mut converged_qsat: Option<f64> = None;
            for _ in 0..cfg.ncapeiter {
                let d_t = fortran_step(thermo.t_ref() - zzt);
                let zzfoew = fast_foew_f64_with_tc(zzt, d_t, thermo);
                let zzqv = foqs_with_tc(zzfoew * inv_p_prev, *thermo);
                let zrdlog = thermo.r_moist(zzqv) * zlog;
                let zcp = thermo.cp_dry() * (1.0 - zzqv) + thermo.cp_vapor() * zzqv;
                let dt_mix = zzt * zaugm - zt1 - zmix * pt[k];
                let zf = zcp * dt_mix - zzt * zrdlog;
                let zderi = zcp * zaugm - zrdlog;
                let zzt_new =
                    (zzt - zf / zderi.max(bounds.min_deriv)).clamp(bounds.t_min, bounds.t_max);
                if zzt_new == zzt {
                    converged_qsat = Some(zzqv);
                    break;
                }
                zzt = zzt_new;
            }
            st.zt = zzt;
            st.zqv = zqv1 + zmix * (scratch.zqvin[k] - zqv1);
            st.cached_zqs = converged_qsat;
        }
    }

    st.finalize(cfg)
}

/// Single-column verbatim OpenIFS CY49R1 `FPCINCAPE` (`fpcincape.F90:157-441`).
///
/// Caller MUST invoke [`prepare_cape_col_env`] once on `(pt, prp, pqv)` before calling this
/// routine (amortized across all launch levels in `FPCICA`).
/// `klevst` is 1-based Fortran starting level (`> 0` for single level, `< 0` for mixed layer
/// of depth `cfg.pmldep` Pa starting upward from level `-klevst`).
/// Returns `(cape, cin, klcl, kfcl, klnb)` with 1-based level indices (`-1` if not found).
#[allow(clippy::too_many_arguments)]
fn fpcincape_col(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    klevst: i32,
    cfg: &CapeConfig,
    scratch: &mut CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> (f64, f64, i32, i32, i32) {
    let klev = pt.len();
    let ntcvim = cfg.ntcvim.clamp(1, klev);
    let ilevst = (klevst.unsigned_abs() as usize).clamp(1, klev);
    let has_entrainment = cfg.pentra > 0.0;

    let (zt0, zqv0, cached0) = if klevst < 0 {
        let (zt, zqv) =
            fpcincape_init_mixed_layer(prp, ilevst, ntcvim, cfg, has_entrainment, scratch, thermo);
        (zt, zqv, None)
    } else {
        if has_entrainment && scratch.zbin_dirty {
            scratch.zbin[..klev].fill(0.0);
            scratch.zbin_dirty = false;
        }
        (
            scratch.ztin[ilevst - 1],
            scratch.zqvin[ilevst - 1],
            Some(scratch.zqsenv[ilevst - 1]),
        )
    };

    let mut st = CapeParcelState::new(zt0, zqv0, cached0, scratch.zqsenv[ntcvim - 1]);

    if !has_entrainment {
        fpcincape_run_range_scalar_undiluted(
            &mut st,
            ntcvim + 1,
            ilevst,
            ntcvim,
            cfg,
            scratch,
            bounds,
            thermo,
        );
        return st.finalize(cfg);
    }

    fpcincape_col_entraining(pt, pqv, st, ilevst, ntcvim, cfg, scratch, bounds, thermo)
}

#[inline(never)]
fn fpcincape_init_4_lanes(
    prp: &[f64],
    klevsts: [i32; 4],
    l0: usize,
    ntcvim: usize,
    cfg: &CapeConfig,
    scratch: &mut CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> [CapeParcelState; 4] {
    let zqscl0 = scratch.zqsenv[ntcvim - 1];
    let mut states = [CapeParcelState::new(0.0, 0.0, None, zqscl0); 4];
    for i in 0..4 {
        let klevst = klevsts[i];
        let ilevst = klevst.unsigned_abs() as usize;
        let (zt0, zqv0, cached0) = if klevst < 0 {
            let (zt, zqv) =
                fpcincape_init_mixed_layer(prp, ilevst, ntcvim, cfg, false, scratch, thermo);
            (zt, zqv, None)
        } else {
            (
                scratch.ztin[ilevst - 1],
                scratch.zqvin[ilevst - 1],
                Some(scratch.zqsenv[ilevst - 1]),
            )
        };
        states[i] = CapeParcelState::new(zt0, zqv0, cached0, zqscl0);

        fpcincape_run_range_scalar_undiluted(
            &mut states[i],
            l0,
            ilevst,
            ntcvim,
            cfg,
            scratch,
            bounds,
            thermo,
        );
    }
    states
}

#[cold]
#[inline(never)]
fn fpcincape_fill_miss_scalar(
    miss_mask: u8,
    zt_arr: [f64; 4],
    inv_p: f64,
    thermo: &CustomThermo,
    zqs: &mut [f64; 4],
) {
    for i in 0..4 {
        if (miss_mask & (1 << i)) != 0 {
            zqs[i] = foqs_with_tc(
                fast_foew_f64_with_tc(zt_arr[i], fortran_step(thermo.t_ref() - zt_arr[i]), thermo)
                    * inv_p,
                *thermo,
            );
        }
    }
}

#[cold]
#[inline(never)]
fn fpcincape_supersat_mixed_scalar(
    states: &mut [CapeParcelState; 4],
    supersat_mask: u8,
    inv_p: f64,
    ncapeiter: usize,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    for (i, st) in states.iter_mut().enumerate() {
        if (supersat_mask & (1 << i)) != 0 {
            fpcincape_supersat_newton_scalar(st, inv_p, ncapeiter, bounds, thermo);
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpcincape_mixed_ascent_4(
    states: &mut [CapeParcelState; 4],
    is_sat: [bool; 4],
    k: usize,
    ncapeiter: usize,
    scratch: &CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) {
    for i in 0..4 {
        fpcincape_ascent_scalar_undiluted(
            &mut states[i],
            is_sat[i],
            k,
            ncapeiter,
            scratch,
            bounds,
            thermo,
        );
    }
}

/// 4-parcel lockstep `[f64; 4]` SIMD-vectorizable `FPCINCAPE` for undiluted (`cfg.pentra == 0.0`)
/// consecutive launch levels `l0, l0+1, l0+2, l0+3` (`l0 > ntcvim`, `l0 + 3 <= klev`).
///
/// Warms up each lane from its launch level `l0 + i` to `l0` (10 tiny scalar steps total), then
/// ascends all 4 parcels simultaneously through `jlev in (ntcvim + 1..l0).rev()`, sharing scalar
/// environmental terms and driving branchless 4-lane [`fast_foew_f64x4`] Newton iterations whenever
/// all 4 parcels are saturated (`n_sat == 4`) or all 4 are dry (`n_sat == 0`).
///
/// Produces results bit-identical to 4 independent [`fpcincape_col`] calls and preserves exact
/// Fortran `MAXLOC` ascending launch-level tie-breaking when folded in lane order `0..4`.
fn fpcincape_col_4(
    prp: &[f64],
    klevsts: [i32; 4],
    cfg: &CapeConfig,
    scratch: &mut CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> [(f64, f64, i32, i32, i32); 4] {
    let klev = prp.len();
    let ntcvim = cfg.ntcvim.clamp(1, klev);
    let l0 = klevsts[0].unsigned_abs() as usize;
    debug_assert!(l0 > ntcvim && l0 + 3 <= klev);

    // 1–2. Initialize all 4 lanes and warm up to l0
    let mut states = fpcincape_init_4_lanes(prp, klevsts, l0, ntcvim, cfg, scratch, bounds, thermo);

    // 3. Synchronized 4-lane lockstep ascent across `jlev in (ntcvim + 1..l0).rev()`
    // All 4 lanes have `jlev < ilevst_i` (`is_launch == false`) and share identical column env!
    for jlev in (ntcvim + 1..l0).rev() {
        let k = jlev - 1;
        let inv_p = scratch.inv_prp[k];
        let ztv2 = scratch.ztv2[k];
        let zrt_env_zdlog = scratch.zrt_env_zdlog[k];
        let zqsenv_k = scratch.zqsenv[k];
        let jlev_i = jlev as i32;

        // 3a. Clamp state & resolve zqs (99% cache hit from previous level's converged ascent)
        let mut zqs = [0.0_f64; 4];
        let mut miss_mask = 0_u8;
        let mut zt_arr = [0.0_f64; 4];
        for i in 0..4 {
            let zt_c = states[i].zt.clamp(bounds.t_min, bounds.t_max);
            zt_arr[i] = zt_c;
            if let Some(qs) = states[i].cached_zqs {
                if zt_c == states[i].zt {
                    zqs[i] = qs;
                } else {
                    miss_mask |= 1 << i;
                }
            } else {
                miss_mask |= 1 << i;
            }
            states[i].zt = zt_c;
            states[i].zqv = states[i].zqv.clamp(bounds.q_min, bounds.q_max);
        }
        if miss_mask == 0b1111 {
            let d = [
                fortran_step(thermo.t_ref() - zt_arr[0]),
                fortran_step(thermo.t_ref() - zt_arr[1]),
                fortran_step(thermo.t_ref() - zt_arr[2]),
                fortran_step(thermo.t_ref() - zt_arr[3]),
            ];
            let ew = fast_foew_f64x4_with_tc(zt_arr, d, thermo);
            for i in 0..4 {
                zqs[i] = foqs_with_tc(ew[i] * inv_p, *thermo);
            }
        } else if miss_mask != 0 {
            fpcincape_fill_miss_scalar(miss_mask, zt_arr, inv_p, thermo, &mut zqs);
        }

        // 3b. Saturation test & 4-lane lockstep supersaturation removal (common in cold stratosphere
        // where q_sat < CAPE_ZMINQ = 1e-7), followed by CAPE/CIN accumulation.
        let mut is_sat = [false; 4];
        let mut n_sat = 0_usize;
        let mut supersat_mask = 0_u8;
        for i in 0..4 {
            let sat = states[i].zqv >= zqs[i];
            is_sat[i] = sat;
            n_sat += usize::from(sat);
            if sat && states[i].zqv > zqs[i] {
                supersat_mask |= 1 << i;
            }
        }
        if supersat_mask == 0b1111 {
            fpcincape_supersat_newton_4(&mut states, inv_p, cfg.ncapeiter, bounds, thermo);
        } else if supersat_mask != 0 {
            fpcincape_supersat_mixed_scalar(
                &mut states,
                supersat_mask,
                inv_p,
                cfg.ncapeiter,
                bounds,
                thermo,
            );
        }
        for i in 0..4 {
            let st = &mut states[i];
            if !st.pcape.is_finite()
                || !st.pcin.is_finite()
                || !st.zt.is_finite()
                || !st.zqv.is_finite()
                || !inv_p.is_finite()
                || !ztv2.is_finite()
                || !zrt_env_zdlog.is_finite()
                || !zqsenv_k.is_finite()
            {
                st.pcape = f64::NAN;
                st.pcin = f64::NAN;
                st.klcl = -1;
                st.kfcl = -1;
                st.klnb = -1;
                continue;
            }
            let sat = is_sat[i];
            let ztv1 = st.zt * (1.0 + thermo.retv() * st.zqv);
            let zrt = (ztv1 / ztv2 - 1.0) * zrt_env_zdlog;
            if sat && zrt > 0.0 {
                st.pcape += zrt;
            }
            if st.pcape < cfg.gcapemin && zrt < 0.0 {
                st.pcin += zrt;
            }
            if sat && st.klcl == -1 {
                st.klcl = jlev_i;
                st.zqscl = zqsenv_k;
            }
            if st.pcape > 0.0 && st.kfcl == -1 {
                st.kfcl = jlev_i;
            }
            if zrt <= 0.0 {
                if jlev_i < st.kfcl && jlev_i < st.iprevious_null_zrt - 1 {
                    st.klnb = jlev_i;
                }
                st.iprevious_null_zrt = jlev_i;
            }
        }

        if states.iter().all(|st| !st.pcape.is_finite()) || jlev == ntcvim + 1 {
            break;
        }

        // 3c. Lockstep 4-lane SIMD adiabatic ascent from level k to k - 1
        let zlog = scratch.zlog_up[k];
        let inv_p_prev = scratch.inv_prp[k - 1];

        if n_sat == 4 {
            // All 4 parcels saturated: branchless 4-wide moist Newton loop
            let zt1 = [states[0].zt, states[1].zt, states[2].zt, states[3].zt];
            let zqv1 = [states[0].zqv, states[1].zqv, states[2].zqv, states[3].zqv];
            let mut l_base = [0.0_f64; 4];
            let mut l_slope = [0.0_f64; 4];
            let mut zderl = [0.0_f64; 4];
            for i in 0..4 {
                let d = fortran_step(thermo.t_ref() - zt1[i]);
                l_base[i] = thermo.lv() + d * RLMLT;
                l_slope[i] =
                    (thermo.cp_vapor() - thermo.c_liquid()) + d * (thermo.c_liquid() - RCS);
                zderl[i] = -thermo.rv() * (thermo.rgamw() + d * thermo.rgamd());
            }

            // Exact 0-ULP short-circuit when all 4 lanes start clamped at bounds.t_min
            if zlog < 0.0
                && zt1[0] == bounds.t_min
                && zt1[1] == bounds.t_min
                && zt1[2] == bounds.t_min
                && zt1[3] == bounds.t_min
            {
                let qsat_tmin = foqs_with_tc(scratch.foew_tmin * inv_p_prev, *thermo);
                let zrdlog_tmin = thermo.r_moist(qsat_tmin) * zlog;
                let zl_tmin = l_base[0] + l_slope[0] * (bounds.t_min - thermo.t_ref());
                if (0..4)
                    .all(|i| zl_tmin * (qsat_tmin - zqv1[i]) - bounds.t_min * zrdlog_tmin >= 0.0)
                {
                    for st in &mut states {
                        st.zt = bounds.t_min;
                        st.zqv = qsat_tmin;
                        st.cached_zqs = Some(qsat_tmin);
                    }
                    continue;
                }
            }

            let mut zzt = zt1;
            let mut converged = [false; 4];
            let mut conv_qsat = [0.0_f64; 4];

            for _ in 0..cfg.ncapeiter {
                let d_t = [
                    fortran_step(thermo.t_ref() - zzt[0]),
                    fortran_step(thermo.t_ref() - zzt[1]),
                    fortran_step(thermo.t_ref() - zzt[2]),
                    fortran_step(thermo.t_ref() - zzt[3]),
                ];
                let (zzfoew, dlew) = fast_foew_and_fodlew_f64x4_with_tc(zzt, d_t, thermo);
                for i in 0..4 {
                    let pesp = zzfoew[i] * inv_p_prev;
                    let zzqv = foqs_with_tc(pesp, *thermo);
                    let zl = l_base[i] + l_slope[i] * (zzt[i] - thermo.t_ref());
                    let zrdlog = thermo.r_moist(zzqv) * zlog;
                    let zcp = thermo.cp_dry() * (1.0 - zzqv) + thermo.cp_vapor() * zzqv;
                    let zfderqs = fodqs_with_tc(zzqv, pesp, dlew[i], thermo);
                    let dt_mix = zzt[i] - zt1[i];
                    let dq_mix = zzqv - zqv1[i];
                    let zf = zcp * dt_mix + zl * dq_mix - zzt[i] * zrdlog;
                    let zderi = zcp
                        + ((thermo.cp_vapor() - thermo.cp_dry()) * dt_mix + zl
                            - (thermo.rv() - thermo.rd()) * zzt[i] * zlog)
                            * zfderqs
                        + dq_mix * zderl[i]
                        - zrdlog;
                    let zzt_new = (zzt[i] - zf / zderi.max(bounds.min_deriv))
                        .clamp(bounds.t_min, bounds.t_max);
                    converged[i] = zzt_new == zzt[i];
                    conv_qsat[i] = zzqv;
                    zzt[i] = zzt_new;
                }
                if converged[0] && converged[1] && converged[2] && converged[3] {
                    break;
                }
                if zlog < 0.0
                    && zzt[0] == bounds.t_min
                    && zzt[1] == bounds.t_min
                    && zzt[2] == bounds.t_min
                    && zzt[3] == bounds.t_min
                {
                    let qsat_tmin = foqs_with_tc(scratch.foew_tmin * inv_p_prev, *thermo);
                    let zrdlog_tmin = thermo.r_moist(qsat_tmin) * zlog;
                    let zcp_tmin =
                        thermo.cp_dry() * (1.0 - qsat_tmin) + thermo.cp_vapor() * qsat_tmin;
                    if (0..4).all(|i| {
                        let zl = l_base[i] + l_slope[i] * (bounds.t_min - thermo.t_ref());
                        zcp_tmin * (bounds.t_min - zt1[i]) + zl * (qsat_tmin - zqv1[i])
                            - bounds.t_min * zrdlog_tmin
                            >= 0.0
                    }) {
                        converged = [true; 4];
                        conv_qsat = [qsat_tmin; 4];
                        break;
                    }
                }
            }

            if converged[0] && converged[1] && converged[2] && converged[3] {
                for i in 0..4 {
                    states[i].zt = zzt[i];
                    states[i].zqv = conv_qsat[i];
                    states[i].cached_zqs = Some(conv_qsat[i]);
                }
            } else {
                let d_end = [
                    fortran_step(thermo.t_ref() - zzt[0]),
                    fortran_step(thermo.t_ref() - zzt[1]),
                    fortran_step(thermo.t_ref() - zzt[2]),
                    fortran_step(thermo.t_ref() - zzt[3]),
                ];
                let ew_end = fast_foew_f64x4_with_tc(zzt, d_end, thermo);
                for i in 0..4 {
                    let qs_next = if converged[i] {
                        conv_qsat[i]
                    } else {
                        foqs_with_tc(ew_end[i] * inv_p_prev, *thermo)
                    };
                    states[i].zt = zzt[i];
                    states[i].zqv = qs_next;
                    states[i].cached_zqs = Some(qs_next);
                }
            }
        } else if n_sat == 0 && states.iter().all(|s| s.zt.is_finite() && s.zqv.is_finite()) {
            // All 4 parcels dry: branchless 4-wide dry Newton loop
            let zt1 = [states[0].zt, states[1].zt, states[2].zt, states[3].zt];
            if zlog < 0.0
                && zt1[0] == bounds.t_min
                && zt1[1] == bounds.t_min
                && zt1[2] == bounds.t_min
                && zt1[3] == bounds.t_min
            {
                let qsat_tmin = foqs_with_tc(scratch.foew_tmin * inv_p_prev, *thermo);
                for st in &mut states {
                    st.zt = bounds.t_min;
                    st.cached_zqs = Some(qsat_tmin);
                }
                continue;
            }
            let mut zzt = zt1;
            let mut converged = [false; 4];
            let mut conv_qsat = [0.0_f64; 4];

            for _ in 0..cfg.ncapeiter {
                let d_t = [
                    fortran_step(thermo.t_ref() - zzt[0]),
                    fortran_step(thermo.t_ref() - zzt[1]),
                    fortran_step(thermo.t_ref() - zzt[2]),
                    fortran_step(thermo.t_ref() - zzt[3]),
                ];
                let zzfoew = fast_foew_f64x4_with_tc(zzt, d_t, thermo);
                for i in 0..4 {
                    let zzqv = foqs_with_tc(zzfoew[i] * inv_p_prev, *thermo);
                    let zrdlog = thermo.r_moist(zzqv) * zlog;
                    let zcp = thermo.cp_dry() * (1.0 - zzqv) + thermo.cp_vapor() * zzqv;
                    let zf = zcp * (zzt[i] - zt1[i]) - zzt[i] * zrdlog;
                    let zderi = zcp - zrdlog;
                    let zzt_new = (zzt[i] - zf / zderi.max(bounds.min_deriv))
                        .clamp(bounds.t_min, bounds.t_max);
                    converged[i] = zzt_new == zzt[i];
                    conv_qsat[i] = zzqv;
                    zzt[i] = zzt_new;
                }
                if converged[0] && converged[1] && converged[2] && converged[3] {
                    break;
                }
                if zlog < 0.0
                    && zzt[0] == bounds.t_min
                    && zzt[1] == bounds.t_min
                    && zzt[2] == bounds.t_min
                    && zzt[3] == bounds.t_min
                {
                    let qsat_tmin = foqs_with_tc(scratch.foew_tmin * inv_p_prev, *thermo);
                    let zrdlog_tmin = thermo.r_moist(qsat_tmin) * zlog;
                    let zcp_tmin =
                        thermo.cp_dry() * (1.0 - qsat_tmin) + thermo.cp_vapor() * qsat_tmin;
                    if (0..4).all(|i| {
                        zcp_tmin * (bounds.t_min - zt1[i]) - bounds.t_min * zrdlog_tmin >= 0.0
                    }) {
                        converged = [true; 4];
                        conv_qsat = [qsat_tmin; 4];
                        break;
                    }
                }
            }
            for i in 0..4 {
                states[i].zt = zzt[i];
                states[i].cached_zqs = if converged[i] {
                    Some(conv_qsat[i])
                } else {
                    None
                };
            }
        } else {
            // Mixed LCL transition (1..=3 parcels saturated): scalar per lane
            fpcincape_mixed_ascent_4(
                &mut states,
                is_sat,
                k,
                cfg.ncapeiter,
                scratch,
                bounds,
                thermo,
            );
        }
    }

    [
        states[0].finalize(cfg),
        states[1].finalize(cfg),
        states[2].finalize(cfg),
        states[3].finalize(cfg),
    ]
}

/// Resolve 1-based `NCAPEPSD` for a column's pressure profile (matching OpenIFS `SEAPRE(GCAPEPSD * ps)`).
#[inline]
fn resolve_ncapepsd_col(prp: &[f64], cfg: &CapeConfig) -> usize {
    let klev = prp.len();
    if let Some(explicit) = cfg.ncapepsd {
        return explicit.clamp(1, klev);
    }
    let p_target = cfg.gcapepsd * prp[klev - 1];
    let mut kpara = klev;
    for jlev in (1..=klev).rev() {
        if p_target <= prp[jlev - 1] {
            kpara = jlev;
        }
    }
    kpara.clamp(cfg.ntcvim.clamp(1, klev), klev)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_cls_parcel_col(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    cls_state: Option<(f64, f64, f64)>,
    cfg: &CapeConfig,
    top_prefix: Option<&CapeTopPrefix>,
    scratch: &mut CapeColScratch,
    ext_t: &mut [f64],
    ext_p: &mut [f64],
    ext_q: &mut [f64],
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> (f64, f64, i32, i32, i32) {
    let klev = pt.len();
    let (t_cls, p_cls, q_cls) = cls_state.unwrap_or((pt[klev - 1], prp[klev - 1], pqv[klev - 1]));
    ext_t[..klev].copy_from_slice(pt);
    ext_p[..klev].copy_from_slice(prp);
    ext_q[..klev].copy_from_slice(pqv);
    ext_t[klev] = t_cls;
    ext_p[klev] = p_cls;
    ext_q[klev] = q_cls;
    prepare_cape_col_env(
        &ext_t[..=klev],
        &ext_p[..=klev],
        &ext_q[..=klev],
        cfg,
        false,
        top_prefix,
        scratch,
        bounds,
        thermo,
    );
    fpcincape_col(
        &ext_t[..=klev],
        &ext_p[..=klev],
        &ext_q[..=klev],
        (klev + 1) as i32,
        cfg,
        scratch,
        bounds,
        thermo,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_cape_launch_levels(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    ilev: usize,
    ntcvim: usize,
    is_mixed_layer: bool,
    cfg: &CapeConfig,
    scratch: &mut CapeColScratch,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> (f64, f64, i32, i32, i32, f64) {
    let klev = pt.len();
    let mut best_cape = f64::NEG_INFINITY;
    let mut best_cin = 0.0;
    let mut best_lcl = -1_i32;
    let mut best_lfc = -1_i32;
    let mut best_el = -1_i32;
    let mut pmlcape = 0.0_f64;

    let gmiscinv_is_nan = cfg.gmiscinv.is_nan();
    let mut update_best = |j_lvl: usize, (c, ci, lcl, lfc, el): (f64, f64, i32, i32, i32)| {
        if is_mixed_layer && j_lvl == klev {
            pmlcape = c;
        }
        if !c.is_finite() || (!ci.is_finite() && !(c < cfg.gcapemin && gmiscinv_is_nan)) {
            best_cape = f64::NAN;
            best_cin = f64::NAN;
            best_lcl = -1;
            best_lfc = -1;
            best_el = -1;
        } else if !best_cape.is_nan() && c > best_cape {
            best_cape = c;
            best_cin = ci;
            best_lcl = lcl;
            best_lfc = lfc;
            best_el = el;
        }
    };

    // Scan top-to-bottom (jlev = ilev..=klev) so strict `>` matches Fortran MAXLOC(ZCAPE(ilev:klev))!
    let mut jlev = ilev;
    while jlev <= ntcvim && jlev <= klev {
        let klevst = if is_mixed_layer {
            -(jlev as i32)
        } else {
            jlev as i32
        };
        update_best(
            jlev,
            fpcincape_col(pt, prp, pqv, klevst, cfg, scratch, bounds, thermo),
        );
        jlev += 1;
    }
    if cfg.pentra == 0.0 {
        while jlev + 3 <= klev {
            let klevsts = if is_mixed_layer {
                [
                    -(jlev as i32),
                    -((jlev + 1) as i32),
                    -((jlev + 2) as i32),
                    -((jlev + 3) as i32),
                ]
            } else {
                [
                    jlev as i32,
                    (jlev + 1) as i32,
                    (jlev + 2) as i32,
                    (jlev + 3) as i32,
                ]
            };
            let res4 = fpcincape_col_4(prp, klevsts, cfg, scratch, bounds, thermo);
            for (offset, &r) in res4.iter().enumerate() {
                update_best(jlev + offset, r);
            }
            jlev += 4;
        }
    }
    while jlev <= klev {
        let klevst = if is_mixed_layer {
            -(jlev as i32)
        } else {
            jlev as i32
        };
        update_best(
            jlev,
            fpcincape_col(pt, prp, pqv, klevst, cfg, scratch, bounds, thermo),
        );
        jlev += 1;
    }
    (best_cape, best_cin, best_lcl, best_lfc, best_el, pmlcape)
}

/// Single-column verbatim OpenIFS CY49R1 `FPCICA` (`fpcica.F90:156-369`).
#[allow(clippy::too_many_arguments)]
fn fpcica_col(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    cls: Option<(f64, f64, f64)>, // (t_cls, p_cls, rh_cls)
    cfg: &CapeConfig,
    top_prefix: Option<&CapeTopPrefix>,
    scratch: &mut CapeColScratch,
    ext_t: &mut [f64],
    ext_p: &mut [f64],
    ext_q: &mut [f64],
    bounds: &CapeBounds,
    thermo: &CustomThermo,
) -> (f64, f64, i32, i32, i32, f64, f64, f64, f64, f64) {
    let klev = pt.len();
    let ntcvim = cfg.ntcvim.clamp(1, klev);
    let mut ptcvs = 0.0_f64;

    // Convective temperature at screen level (fpcica.F90:176-191); break once first crossing found.
    let cls_state = cls.map(|(t_raw, p_cls, rh_cls)| {
        let t_cls = if t_raw <= 0.0 { 200.0 } else { t_raw };
        let d_cls = fortran_step(thermo.t_ref() - t_cls);
        let ew_cls = fast_foew_f64_with_tc(t_cls, d_cls, thermo);
        let qv_cls =
            ew_cls * rh_cls / ((thermo.retv() + 1.0) * p_cls - thermo.retv() * ew_cls * rh_cls);
        for jlev in (1..=klev).rev() {
            let k = jlev - 1;
            let zqs = foqs_with_tc(
                fast_foew_f64_with_tc(pt[k], fortran_step(thermo.t_ref() - pt[k]), thermo) / prp[k],
                *thermo,
            );
            if zqs <= qv_cls {
                ptcvs = pt[k] * (p_cls / prp[k]).powf(thermo.rkappa());
                break;
            }
        }
        let d_cls_lneige = if cfg.lneige { d_cls } else { 0.0 };
        let ew_cls_lneige = fast_foew_f64_with_tc(t_cls, d_cls_lneige, thermo);
        let qv_cls_lneige = ew_cls_lneige * rh_cls
            / ((thermo.retv() + 1.0) * p_cls - thermo.retv() * ew_cls_lneige * rh_cls);
        (t_cls, p_cls, qv_cls_lneige)
    });

    let level_to_pressure = |lvl: i32, p_arr: &[f64]| -> f64 {
        if lvl >= 1 && (lvl as usize) <= p_arr.len() {
            p_arr[(lvl - 1) as usize]
        } else {
            f64::NAN
        }
    };
    let pack = |(c, ci, lcl, lfc, el): (f64, f64, i32, i32, i32), p_arr: &[f64], ml: f64| {
        (
            c,
            ci,
            lcl,
            lfc,
            el,
            level_to_pressure(lcl, p_arr),
            level_to_pressure(lfc, p_arr),
            level_to_pressure(el, p_arr),
            ptcvs,
            ml,
        )
    };

    match cfg.cape_type {
        1 => {
            // Surface / lowest model level (fpcica.F90:194-200)
            prepare_cape_col_env(
                pt, prp, pqv, cfg, false, top_prefix, scratch, bounds, thermo,
            );
            let res = fpcincape_col(pt, prp, pqv, klev as i32, cfg, scratch, bounds, thermo);
            pack(res, prp, 0.0)
        }
        2 | 6 => {
            // MUCAPE (2) or MLCAPE / MUMLCAPE (6) (fpcica.F90:202-248)
            prepare_cape_col_env(
                pt,
                prp,
                pqv,
                cfg,
                cfg.cape_type == 6,
                top_prefix,
                scratch,
                bounds,
                thermo,
            );
            let ilev = if cfg.ldmul {
                resolve_ncapepsd_col(prp, cfg)
            } else {
                klev
            };
            let (mut best_cape, best_cin, best_lcl, best_lfc, best_el, pmlcape) =
                scan_cape_launch_levels(
                    pt,
                    prp,
                    pqv,
                    ilev,
                    ntcvim,
                    cfg.cape_type == 6,
                    cfg,
                    scratch,
                    bounds,
                    thermo,
                );
            if !cfg.ldmul && cfg.cape_type == 6 {
                // When LDMUL=false, return the lowest-layer mixed-layer parcel directly
                best_cape = pmlcape;
            }
            pack(
                (best_cape, best_cin, best_lcl, best_lfc, best_el),
                prp,
                pmlcape,
            )
        }
        3 => {
            // CLS screen-level parcel appended at KLEV+1 (fpcica.F90:250-276)
            let res = eval_cls_parcel_col(
                pt, prp, pqv, cls_state, cfg, top_prefix, scratch, ext_t, ext_p, ext_q, bounds,
                thermo,
            );
            pack(res, &ext_p[..=klev], 0.0)
        }
        5 => {
            // Maximum of CLS parcel (3) and upper-air MUCAPE (2) (fpcica.F90:278-356)
            let cls_res = eval_cls_parcel_col(
                pt, prp, pqv, cls_state, cfg, top_prefix, scratch, ext_t, ext_p, ext_q, bounds,
                thermo,
            );

            // Prefix `0..klev` of `scratch` is already identical to `prepare_cape_col_env(pt, prp, pqv)`;
            // only clear the boundary `(klev-1, klev)` down-log slot before the upper-air MUCAPE scan.
            scratch.zrt_env_zdlog[klev - 1] = 0.0;

            let ilev = resolve_ncapepsd_col(prp, cfg);
            let (best_cape, best_cin, best_lcl, best_lfc, best_el, _) = scan_cape_launch_levels(
                pt, prp, pqv, ilev, ntcvim, false, cfg, scratch, bounds, thermo,
            );

            let fatal_nan = |c: f64, ci: f64| {
                !c.is_finite() || (!ci.is_finite() && !(c < cfg.gcapemin && cfg.gmiscinv.is_nan()))
            };
            if fatal_nan(cls_res.0, cls_res.1) || fatal_nan(best_cape, best_cin) {
                pack((f64::NAN, f64::NAN, -1, -1, -1), prp, 0.0)
            } else if cls_res.0 >= best_cape {
                pack(cls_res, &ext_p[..=klev], 0.0)
            } else {
                pack((best_cape, best_cin, best_lcl, best_lfc, best_el), prp, 0.0)
            }
        }
        _ => (
            0.0,
            0.0,
            -1,
            -1,
            -1,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            ptcvs,
            0.0,
        ),
    }
}

/// Validate `CapeConfig`.
pub(crate) fn validate_cape_config(cfg: &CapeConfig, nlev: usize) -> Result<()> {
    if !matches!(cfg.cape_type, 1 | 2 | 3 | 5 | 6) {
        return Err(FullposError::InvalidArgument(format!(
            "unsupported cape_type {} (expected 1=surface, 2=most_unstable, 3=cls, 5=most_unstable_cls, 6=mixed_layer)",
            cfg.cape_type
        )));
    }
    if cfg.ncapeiter == 0 {
        return Err(FullposError::InvalidArgument(
            "ncapeiter must be >= 1".to_string(),
        ));
    }
    if cfg.ntcvim == 0 {
        return Err(FullposError::InvalidArgument(
            "ntcvim must be >= 1".to_string(),
        ));
    }
    if !cfg.gcapepsd.is_finite() || !(0.0..=1.0).contains(&cfg.gcapepsd) {
        return Err(FullposError::InvalidArgument(format!(
            "gcapepsd must be finite and in [0, 1], got {}",
            cfg.gcapepsd
        )));
    }
    if cfg.ncapepsd == Some(0) {
        return Err(FullposError::InvalidArgument(
            "ncapepsd must be >= 1 when provided".to_string(),
        ));
    }
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "CAPE/CIN requires at least 2 vertical levels, got {nlev}"
        )));
    }
    if cfg.pentra < 0.0 || !cfg.pentra.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "pentra must be non-negative and finite, got {}",
            cfg.pentra
        )));
    }
    if cfg.pmldep < 0.0 || !cfg.pmldep.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "pmldep must be non-negative and finite, got {}",
            cfg.pmldep
        )));
    }
    if !cfg.gcapemin.is_finite() || cfg.gcapemin < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "gcapemin must be non-negative and finite, got {}",
            cfg.gcapemin
        )));
    }
    if !cfg.gcinmax.is_finite() || cfg.gcinmax > 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "gcinmax must be <= 0 and finite, got {}",
            cfg.gcinmax
        )));
    }
    if !cfg.ladae_rh_factor.is_finite() || cfg.ladae_rh_factor < 1.0 {
        return Err(FullposError::InvalidArgument(format!(
            "ladae_rh_factor must be finite and >= 1.0, got {}",
            cfg.ladae_rh_factor
        )));
    }
    if cfg.gmiscinv.is_infinite() {
        return Err(FullposError::InvalidArgument(format!(
            "gmiscinv must not be infinite, got {}",
            cfg.gmiscinv
        )));
    }
    Ok(())
}

/// Direct batched `FPCINCAPE` (`fpcincape.F90`) for a single parcel launch level `klevst`
/// (`> 0` single level, `< 0` mixed-layer depth `pmldep` upward from `-klevst`).
#[allow(clippy::too_many_arguments)]
pub fn fpcincape<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    fpcincape_with_config_and_bounds(
        temperature,
        qv,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        klevst,
        cfg,
        None,
        &CapeBounds::from_runtime_config(),
    )
}

/// Direct batched `FPCINCAPE` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpcincape_with_constants<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
    constants: &ThermodynamicConstants,
) -> Result<CapeCinResult<T>> {
    fpcincape_with_config_and_bounds(
        temperature,
        qv,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        klevst,
        cfg,
        Some(constants),
        &CapeBounds::from_runtime_config(),
    )
}

/// Direct batched `FPCINCAPE` with explicit [`CapeConfig`], optional [`ThermodynamicConstants`],
/// and explicit [`CapeBounds`].
#[allow(clippy::too_many_arguments)]
pub fn fpcincape_with_config_and_bounds<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
    constants: Option<&ThermodynamicConstants>,
    bounds: &CapeBounds,
) -> Result<CapeCinResult<T>> {
    bounds.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    let erased = fpcincape_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(qv),
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        klevst,
        cfg,
        bounds,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

struct FpcincapeWorkerScratch {
    t_buf: ColBuf,
    q_buf: ColBuf,
    t_rev: Vec<f64>,
    q_rev: Vec<f64>,
    p_rev: Vec<f64>,
    cape_scratch: CapeColScratch,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpcincape_run_tile(
    temperature: FloatSliceIn<'_>,
    qv: FloatSliceIn<'_>,
    pressure: &[f64],
    nlev: usize,
    pressure_is_1d: bool,
    rev_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
    top_prefix: Option<&CapeTopPrefix>,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
    worker: &mut FpcincapeWorkerScratch,
    col_start: usize,
    mut c_out: FloatSliceOut<'_>,
    mut ci_out: FloatSliceOut<'_>,
    ll_out: &mut [i32],
    fl_out: &mut [i32],
    el_out: &mut [i32],
    mut lp_out: FloatSliceOut<'_>,
    mut fp_out: FloatSliceOut<'_>,
    mut ep_out: FloatSliceOut<'_>,
) {
    for local_j in 0..c_out.len() {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_raw = temperature.read_col_into(base, nlev, &mut worker.t_buf);
        let q_raw = qv.read_col_into(base, nlev, &mut worker.q_buf);
        let (is_desc, p_slice): (bool, &[f64]) = if pressure_is_1d {
            (rev_1d, pressure)
        } else {
            let p_raw = &pressure[base..base + nlev];
            let d = p_raw[0] > p_raw[nlev - 1];
            (d, copy_ordered_slice(p_raw, d, &mut worker.p_rev))
        };
        let t_col = copy_ordered_slice(t_raw, is_desc, &mut worker.t_rev);
        let q_col = copy_ordered_slice(q_raw, is_desc, &mut worker.q_rev);
        prepare_cape_col_env(
            t_col,
            p_slice,
            q_col,
            cfg,
            klevst < 0,
            top_prefix,
            &mut worker.cape_scratch,
            bounds,
            thermo,
        );
        let (c, ci, lcl, lfc, el) = fpcincape_col(
            t_col,
            p_slice,
            q_col,
            klevst,
            cfg,
            &mut worker.cape_scratch,
            bounds,
            thermo,
        );
        let remap_lvl = |lvl: i32| {
            if is_desc && lvl >= 1 {
                nlev as i32 + 1 - lvl
            } else {
                lvl
            }
        };
        c_out.set_f64(local_j, c);
        ci_out.set_f64(local_j, ci);
        ll_out[local_j] = remap_lvl(lcl);
        fl_out[local_j] = remap_lvl(lfc);
        el_out[local_j] = remap_lvl(el);
        lp_out.set_f64(
            local_j,
            if lcl >= 1 {
                p_slice[(lcl - 1) as usize]
            } else {
                f64::NAN
            },
        );
        fp_out.set_f64(
            local_j,
            if lfc >= 1 {
                p_slice[(lfc - 1) as usize]
            } else {
                f64::NAN
            },
        );
        ep_out.set_f64(
            local_j,
            if el >= 1 {
                p_slice[(el - 1) as usize]
            } else {
                f64::NAN
            },
        );
    }
}

fn validate_cape_inputs(
    temperature: FloatSliceIn<'_>,
    qv: FloatSliceIn<'_>,
    ncol: usize,
    nlev: usize,
    cfg: &CapeConfig,
    caller: &str,
) -> Result<usize> {
    validate_cape_config(cfg, nlev)?;
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires ncol >= 1"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total || qv.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and qv length {total}"),
            format!("({}, {})", temperature.len(), qv.len()),
        ));
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn fpcincape_impl(
    temperature: FloatSliceIn<'_>,
    qv: FloatSliceIn<'_>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<CapeCinResultErased> {
    let total = validate_cape_inputs(temperature, qv, ncol, nlev, cfg, "fpcincape")?;
    let rev_1d =
        validate_monotonic_positive_pressures(pressure, ncol, nlev, pressure_is_1d, "fpcincape")?
            .unwrap_or(false);
    let p_1d_asc: Vec<f64> = if pressure_is_1d && rev_1d {
        pressure.iter().copied().rev().collect()
    } else {
        Vec::new()
    };
    let p_eff = if pressure_is_1d && rev_1d {
        p_1d_asc.as_slice()
    } else {
        pressure
    };

    let mut cape = FloatVecOut::zeroed(ncol, is_f32);
    let mut cin = FloatVecOut::zeroed(ncol, is_f32);
    let mut lcl_level = vec![-1_i32; ncol];
    let mut lfc_level = vec![-1_i32; ncol];
    let mut el_level = vec![-1_i32; ncol];
    let mut lcl_pressure = FloatVecOut::zeroed(ncol, is_f32);
    let mut lfc_pressure = FloatVecOut::zeroed(ncol, is_f32);
    let mut el_pressure = FloatVecOut::zeroed(ncol, is_f32);

    let top_prefix = if pressure_is_1d {
        Some(CapeTopPrefix::from_pressures(p_eff))
    } else {
        None
    };

    let make_scratch = || FpcincapeWorkerScratch {
        t_buf: ColBuf::for_slice(temperature, nlev),
        q_buf: ColBuf::for_slice(qv, nlev),
        t_rev: Vec::with_capacity(nlev),
        q_rev: Vec::with_capacity(nlev),
        p_rev: Vec::with_capacity(nlev),
        cape_scratch: CapeColScratch::for_config_with_tc(
            nlev,
            cfg.pentra > 0.0,
            cfg.ladae,
            klevst < 0,
            bounds,
            thermo,
        ),
    };

    let invoke = |worker: &mut FpcincapeWorkerScratch,
                  col_start: usize,
                  c: FloatSliceOut<'_>,
                  ci: FloatSliceOut<'_>,
                  ll: &mut [i32],
                  fl: &mut [i32],
                  el: &mut [i32],
                  lp: FloatSliceOut<'_>,
                  fp: FloatSliceOut<'_>,
                  ep: FloatSliceOut<'_>| {
        fpcincape_run_tile(
            temperature,
            qv,
            p_eff,
            nlev,
            pressure_is_1d,
            rev_1d,
            klevst,
            cfg,
            top_prefix.as_ref(),
            bounds,
            thermo,
            worker,
            col_start,
            c,
            ci,
            ll,
            fl,
            el,
            lp,
            fp,
            ep,
        );
    };

    if should_parallelize(total) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        macro_rules! run_par {
            ($var:ident, $c:expr, $ci:expr, $lp:expr, $fp:expr, $ep:expr) => {{
                let jobs: Vec<_> = $c
                    .chunks_mut(tile_cols)
                    .zip($ci.chunks_mut(tile_cols))
                    .zip(lcl_level.chunks_mut(tile_cols))
                    .zip(lfc_level.chunks_mut(tile_cols))
                    .zip(el_level.chunks_mut(tile_cols))
                    .zip($lp.chunks_mut(tile_cols))
                    .zip($fp.chunks_mut(tile_cols))
                    .zip($ep.chunks_mut(tile_cols))
                    .enumerate()
                    .collect();
                par_for_each_vec_with_scratch(
                    jobs,
                    true,
                    make_scratch,
                    |(ti, (((((((c, ci), ll), fl), el), lp), fp), ep)), worker| {
                        invoke(
                            worker,
                            ti * tile_cols,
                            FloatSliceOut::$var(c),
                            FloatSliceOut::$var(ci),
                            ll,
                            fl,
                            el,
                            FloatSliceOut::$var(lp),
                            FloatSliceOut::$var(fp),
                            FloatSliceOut::$var(ep),
                        );
                    },
                )
            }};
        }
        match (
            &mut cape,
            &mut cin,
            &mut lcl_pressure,
            &mut lfc_pressure,
            &mut el_pressure,
        ) {
            (
                FloatVecOut::F32(c),
                FloatVecOut::F32(ci),
                FloatVecOut::F32(lp),
                FloatVecOut::F32(fp),
                FloatVecOut::F32(ep),
            ) => run_par!(F32, c, ci, lp, fp, ep),
            (
                FloatVecOut::F64(c),
                FloatVecOut::F64(ci),
                FloatVecOut::F64(lp),
                FloatVecOut::F64(fp),
                FloatVecOut::F64(ep),
            ) => run_par!(F64, c, ci, lp, fp, ep),
            _ => unreachable!("mismatched fpcincape output precisions"),
        }
    } else {
        let mut worker = make_scratch();
        invoke(
            &mut worker,
            0,
            cape.as_mut_slice(),
            cin.as_mut_slice(),
            &mut lcl_level,
            &mut lfc_level,
            &mut el_level,
            lcl_pressure.as_mut_slice(),
            lfc_pressure.as_mut_slice(),
            el_pressure.as_mut_slice(),
        );
    }

    Ok(CapeCinResultErased {
        cape,
        cin,
        lcl_level,
        lfc_level,
        el_level,
        lcl_pressure,
        lfc_pressure,
        el_pressure,
        tcvs: FloatVecOut::zeroed(ncol, is_f32),
        mlcape: FloatVecOut::zeroed(ncol, is_f32),
    })
}

struct HybridPureTop {
    af_top: Vec<f64>,
    n_pure_p: usize,
}

struct FpcicaWorkerScratch {
    presf: Vec<f64>,
    t_buf: ColBuf,
    q_buf: ColBuf,
    t_rev: Vec<f64>,
    q_rev: Vec<f64>,
    p_rev: Vec<f64>,
    ext_t: Vec<f64>,
    ext_p: Vec<f64>,
    ext_q: Vec<f64>,
    cape_scratch: CapeColScratch,
}

enum FpcicaCoord<'a> {
    Pressure1D {
        p: &'a [f64],
        reversed: bool,
    },
    Pressure2D(&'a [f64]),
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
        ab: HybridPureTop,
        reversed: bool,
        has_invalid_ps: bool,
    },
}

struct FpcicaTileCtx<'a> {
    temperature: FloatSliceIn<'a>,
    qv: FloatSliceIn<'a>,
    nlev: usize,
    coord: FpcicaCoord<'a>,
    top_prefix: Option<CapeTopPrefix>,
    cls: Option<(&'a [f64], &'a [f64], &'a [f64])>,
    cfg: &'a CapeConfig,
    bounds: &'a CapeBounds,
    thermo: &'a CustomThermo,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpcica_run_tile(
    ctx: &FpcicaTileCtx<'_>,
    worker: &mut FpcicaWorkerScratch,
    col_start: usize,
    mut c_out: FloatSliceOut<'_>,
    mut ci_out: FloatSliceOut<'_>,
    ll_out: &mut [i32],
    fl_out: &mut [i32],
    el_out: &mut [i32],
    mut lp_out: FloatSliceOut<'_>,
    mut fp_out: FloatSliceOut<'_>,
    mut ep_out: FloatSliceOut<'_>,
    mut tcvs_out: FloatSliceOut<'_>,
    mut ml_out: FloatSliceOut<'_>,
) {
    let nlev = ctx.nlev;
    for local_j in 0..c_out.len() {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_raw = ctx.temperature.read_col_into(base, nlev, &mut worker.t_buf);
        let q_raw = ctx.qv.read_col_into(base, nlev, &mut worker.q_buf);
        let (is_desc, p_slice): (bool, &[f64]) = match &ctx.coord {
            FpcicaCoord::Pressure1D { p, reversed } => (*reversed, p),
            FpcicaCoord::Pressure2D(p) => {
                let p_raw = &p[base..base + nlev];
                let d = p_raw[0] > p_raw[nlev - 1];
                (d, copy_ordered_slice(p_raw, d, &mut worker.p_rev))
            }
            FpcicaCoord::Hybrid {
                ak,
                bk,
                ps,
                ab,
                reversed,
                has_invalid_ps,
            } => {
                let ps_j = ps[j];
                if *has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
                    c_out.set_f64(local_j, f64::NAN);
                    ci_out.set_f64(local_j, f64::NAN);
                    ll_out[local_j] = -1;
                    fl_out[local_j] = -1;
                    el_out[local_j] = -1;
                    lp_out.set_f64(local_j, f64::NAN);
                    fp_out.set_f64(local_j, f64::NAN);
                    ep_out.set_f64(local_j, f64::NAN);
                    tcvs_out.set_f64(local_j, if ctx.cls.is_some() { f64::NAN } else { 0.0 });
                    ml_out.set_f64(
                        local_j,
                        if ctx.cfg.cape_type == 6 {
                            f64::NAN
                        } else {
                            0.0
                        },
                    );
                    continue;
                }
                let start = ab.n_pure_p;
                if start < nlev {
                    let mut p_top = ak[start] + bk[start] * ps_j;
                    for k in start..nlev {
                        let p_bot = ak[k + 1] + bk[k + 1] * ps_j;
                        worker.presf[k] = 0.5 * (p_top + p_bot);
                        p_top = p_bot;
                    }
                }
                (*reversed, &worker.presf)
            }
        };
        let t_col = copy_ordered_slice(t_raw, is_desc, &mut worker.t_rev);
        let q_col = copy_ordered_slice(q_raw, is_desc, &mut worker.q_rev);
        let cls_j = ctx.cls.map(|(tc, pc, rhc)| (tc[j], pc[j], rhc[j]));
        let (c, ci, lcl, lfc, el, lp, fp, ep, tc, ml) = fpcica_col(
            t_col,
            p_slice,
            q_col,
            cls_j,
            ctx.cfg,
            ctx.top_prefix.as_ref(),
            &mut worker.cape_scratch,
            &mut worker.ext_t,
            &mut worker.ext_p,
            &mut worker.ext_q,
            ctx.bounds,
            ctx.thermo,
        );
        let remap_lvl = |lvl: i32| {
            if is_desc && lvl >= 1 {
                nlev as i32 + 1 - lvl
            } else {
                lvl
            }
        };
        c_out.set_f64(local_j, c);
        ci_out.set_f64(local_j, ci);
        ll_out[local_j] = remap_lvl(lcl);
        fl_out[local_j] = remap_lvl(lfc);
        el_out[local_j] = remap_lvl(el);
        lp_out.set_f64(local_j, lp);
        fp_out.set_f64(local_j, fp);
        ep_out.set_f64(local_j, ep);
        tcvs_out.set_f64(local_j, tc);
        ml_out.set_f64(local_j, ml);
    }
}

/// Batched OpenIFS CY49R1 `FPCICA` on explicit 1D/2D pressures OR hybrid `(ak, bk, ps)`
/// in 256-column cache-resident tiles.
#[allow(clippy::too_many_arguments)]
fn fpcica_tiled_impl(
    temperature: FloatSliceIn<'_>,
    qv: FloatSliceIn<'_>,
    ncol: usize,
    nlev: usize,
    pressure: Option<(&[f64], bool)>,
    hybrid: Option<(&[f64], &[f64], &[f64])>,
    cls: Option<(&[f64], &[f64], &[f64])>, // (t_cls, p_cls, rh_cls)
    cfg: &CapeConfig,
    bounds: &CapeBounds,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<CapeCinResultErased> {
    let total = validate_cape_inputs(temperature, qv, ncol, nlev, cfg, "fpcica")?;
    let p_1d_asc: Vec<f64>;
    let ak_asc: Vec<f64>;
    let bk_asc: Vec<f64>;
    let (coord, top_prefix) = match (pressure, hybrid) {
        (Some((p, is_1d)), None) => {
            let rev_1d = validate_monotonic_positive_pressures(p, ncol, nlev, is_1d, "fpcica")?
                .unwrap_or(false);
            if is_1d {
                let p_eff = if rev_1d {
                    p_1d_asc = p.iter().copied().rev().collect();
                    p_1d_asc.as_slice()
                } else {
                    p
                };
                (
                    FpcicaCoord::Pressure1D {
                        p: p_eff,
                        reversed: rev_1d,
                    },
                    Some(CapeTopPrefix::from_pressures(p_eff)),
                )
            } else {
                (FpcicaCoord::Pressure2D(p), None)
            }
        }
        (None, Some((ak, bk, ps))) => {
            if ps.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("ps length {ncol}"),
                    ps.len().to_string(),
                ));
            }
            let (af, bf, n_pure_p, reversed, has_invalid_ps) =
                prepare_hybrid_full_pressures_tolerant(ak, bk, ps, nlev, "fpcica_hybrid")?;
            let (ak_eff, bk_eff, af_top, n_pure_eff) = if reversed {
                ak_asc = ak.iter().copied().rev().collect();
                bk_asc = bk.iter().copied().rev().collect();
                let n_pure_asc = bf.iter().rev().take_while(|&&b| b == 0.0).count();
                let top_asc: Vec<f64> = af.iter().copied().rev().take(n_pure_asc).collect();
                (ak_asc.as_slice(), bk_asc.as_slice(), top_asc, n_pure_asc)
            } else {
                (ak, bk, af[..n_pure_p].to_vec(), n_pure_p)
            };
            let tp = if n_pure_eff > 0 {
                Some(CapeTopPrefix::from_pressures(&af_top))
            } else {
                None
            };
            (
                FpcicaCoord::Hybrid {
                    ak: ak_eff,
                    bk: bk_eff,
                    ps,
                    ab: HybridPureTop {
                        af_top,
                        n_pure_p: n_pure_eff,
                    },
                    reversed,
                    has_invalid_ps,
                },
                tp,
            )
        }
        _ => {
            return Err(FullposError::InvalidArgument(
                "fpcica requires either explicit pressure OR hybrid (ak, bk, ps)".to_string(),
            ));
        }
    };
    if let Some((tc, pc, rhc)) = cls {
        if tc.len() != ncol || pc.len() != ncol || rhc.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("CLS arrays length {ncol}"),
                format!("({}, {}, {})", tc.len(), pc.len(), rhc.len()),
            ));
        }
    }

    let mut cape = FloatVecOut::zeroed(ncol, is_f32);
    let mut cin = FloatVecOut::zeroed(ncol, is_f32);
    let mut lcl_level = vec![-1_i32; ncol];
    let mut lfc_level = vec![-1_i32; ncol];
    let mut el_level = vec![-1_i32; ncol];
    let mut lcl_pressure = FloatVecOut::zeroed(ncol, is_f32);
    let mut lfc_pressure = FloatVecOut::zeroed(ncol, is_f32);
    let mut el_pressure = FloatVecOut::zeroed(ncol, is_f32);
    let mut tcvs = FloatVecOut::zeroed(ncol, is_f32);
    let mut mlcape = FloatVecOut::zeroed(ncol, is_f32);

    let ctx = FpcicaTileCtx {
        temperature,
        qv,
        nlev,
        coord,
        top_prefix,
        cls,
        cfg,
        bounds,
        thermo,
    };

    let need_cls_ext = matches!(cfg.cape_type, 3 | 5);
    let make_scratch = || {
        let presf = if let FpcicaCoord::Hybrid { ref ab, .. } = ctx.coord {
            let mut buf = vec![0.0_f64; nlev];
            buf[..ab.n_pure_p].copy_from_slice(&ab.af_top);
            buf
        } else {
            Vec::new()
        };
        FpcicaWorkerScratch {
            presf,
            t_buf: ColBuf::for_slice(temperature, nlev),
            q_buf: ColBuf::for_slice(qv, nlev),
            t_rev: Vec::with_capacity(nlev),
            q_rev: Vec::with_capacity(nlev),
            p_rev: Vec::with_capacity(nlev),
            ext_t: if need_cls_ext {
                vec![0.0_f64; nlev + 1]
            } else {
                Vec::new()
            },
            ext_p: if need_cls_ext {
                vec![0.0_f64; nlev + 1]
            } else {
                Vec::new()
            },
            ext_q: if need_cls_ext {
                vec![0.0_f64; nlev + 1]
            } else {
                Vec::new()
            },
            cape_scratch: CapeColScratch::for_config_with_tc(
                if need_cls_ext { nlev + 1 } else { nlev },
                cfg.pentra > 0.0,
                cfg.ladae,
                cfg.cape_type == 6,
                bounds,
                thermo,
            ),
        }
    };

    if should_parallelize(total) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        macro_rules! run_par {
            ($var:ident, $c:expr, $ci:expr, $lp:expr, $fp:expr, $ep:expr, $tc:expr, $ml:expr) => {{
                let jobs: Vec<_> = $c
                    .chunks_mut(tile_cols)
                    .zip($ci.chunks_mut(tile_cols))
                    .zip(lcl_level.chunks_mut(tile_cols))
                    .zip(lfc_level.chunks_mut(tile_cols))
                    .zip(el_level.chunks_mut(tile_cols))
                    .zip($lp.chunks_mut(tile_cols))
                    .zip($fp.chunks_mut(tile_cols))
                    .zip($ep.chunks_mut(tile_cols))
                    .zip($tc.chunks_mut(tile_cols))
                    .zip($ml.chunks_mut(tile_cols))
                    .enumerate()
                    .collect();
                par_for_each_vec_with_scratch(
                    jobs,
                    true,
                    make_scratch,
                    |(ti, (((((((((c, ci), ll), fl), el), lp), fp), ep), tc), ml)), worker| {
                        fpcica_run_tile(
                            &ctx,
                            worker,
                            ti * tile_cols,
                            FloatSliceOut::$var(c),
                            FloatSliceOut::$var(ci),
                            ll,
                            fl,
                            el,
                            FloatSliceOut::$var(lp),
                            FloatSliceOut::$var(fp),
                            FloatSliceOut::$var(ep),
                            FloatSliceOut::$var(tc),
                            FloatSliceOut::$var(ml),
                        );
                    },
                )
            }};
        }
        match (
            &mut cape,
            &mut cin,
            &mut lcl_pressure,
            &mut lfc_pressure,
            &mut el_pressure,
            &mut tcvs,
            &mut mlcape,
        ) {
            (
                FloatVecOut::F32(c),
                FloatVecOut::F32(ci),
                FloatVecOut::F32(lp),
                FloatVecOut::F32(fp),
                FloatVecOut::F32(ep),
                FloatVecOut::F32(tc),
                FloatVecOut::F32(ml),
            ) => run_par!(F32, c, ci, lp, fp, ep, tc, ml),
            (
                FloatVecOut::F64(c),
                FloatVecOut::F64(ci),
                FloatVecOut::F64(lp),
                FloatVecOut::F64(fp),
                FloatVecOut::F64(ep),
                FloatVecOut::F64(tc),
                FloatVecOut::F64(ml),
            ) => run_par!(F64, c, ci, lp, fp, ep, tc, ml),
            _ => unreachable!("mismatched fpcica output precisions"),
        }
    } else {
        let mut worker = make_scratch();
        fpcica_run_tile(
            &ctx,
            &mut worker,
            0,
            cape.as_mut_slice(),
            cin.as_mut_slice(),
            &mut lcl_level,
            &mut lfc_level,
            &mut el_level,
            lcl_pressure.as_mut_slice(),
            lfc_pressure.as_mut_slice(),
            el_pressure.as_mut_slice(),
            tcvs.as_mut_slice(),
            mlcape.as_mut_slice(),
        );
    }

    Ok(CapeCinResultErased {
        cape,
        cin,
        lcl_level,
        lfc_level,
        el_level,
        lcl_pressure,
        lfc_pressure,
        el_pressure,
        tcvs,
        mlcape,
    })
}

/// Batched OpenIFS CY49R1 `FPCICA` on explicit 1D or 2D pressures.
#[allow(clippy::too_many_arguments)]
pub fn fpcica<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    fpcica_with_config_and_bounds(
        temperature,
        qv,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        cls,
        cfg,
        None,
        &CapeBounds::from_runtime_config(),
    )
}

/// Batched OpenIFS CY49R1 `FPCICA` on explicit pressures with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpcica_with_constants<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
    constants: &ThermodynamicConstants,
) -> Result<CapeCinResult<T>> {
    fpcica_with_config_and_bounds(
        temperature,
        qv,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        cls,
        cfg,
        Some(constants),
        &CapeBounds::from_runtime_config(),
    )
}

/// Batched OpenIFS CY49R1 `FPCICA` on explicit pressures with explicit [`CapeConfig`],
/// optional [`ThermodynamicConstants`], and explicit [`CapeBounds`].
#[allow(clippy::too_many_arguments)]
pub fn fpcica_with_config_and_bounds<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
    constants: Option<&ThermodynamicConstants>,
    bounds: &CapeBounds,
) -> Result<CapeCinResult<T>> {
    bounds.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    let erased = fpcica_tiled_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(qv),
        ncol,
        nlev,
        Some((pressure, pressure_is_1d)),
        None,
        cls,
        cfg,
        bounds,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

/// Batched OpenIFS CY49R1 `FPCICA` directly on hybrid model levels `(ak, bk, ps)`.
#[allow(clippy::too_many_arguments)]
pub fn fpcica_hybrid<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    fpcica_hybrid_with_config_and_bounds(
        temperature,
        qv,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        cls,
        cfg,
        None,
        &CapeBounds::from_runtime_config(),
    )
}

/// Batched OpenIFS CY49R1 `FPCICA` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpcica_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
    constants: &ThermodynamicConstants,
) -> Result<CapeCinResult<T>> {
    fpcica_hybrid_with_config_and_bounds(
        temperature,
        qv,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        cls,
        cfg,
        Some(constants),
        &CapeBounds::from_runtime_config(),
    )
}

/// Batched OpenIFS CY49R1 `FPCICA` on hybrid levels with explicit [`CapeConfig`],
/// optional [`ThermodynamicConstants`], and explicit [`CapeBounds`].
#[allow(clippy::too_many_arguments)]
pub fn fpcica_hybrid_with_config_and_bounds<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
    constants: Option<&ThermodynamicConstants>,
    bounds: &CapeBounds,
) -> Result<CapeCinResult<T>> {
    bounds.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    let erased = fpcica_tiled_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(qv),
        ncol,
        nlev,
        None,
        Some((ak, bk, ps)),
        cls,
        cfg,
        bounds,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

// ===========================================================================
// 6. `FPSTRMM` & `FPSRH` (`fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90`) + Bunkers
// ===========================================================================

/// Validated configuration for Bunkers et al. (2000) supercell storm motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BunkersConfig {
    /// Bottom height AGL of mean wind layer \[m\] (default `0.0`).
    pub mean_bottom_m: f64,
    /// Top height AGL of mean wind layer \[m\] (default `6000.0`).
    pub mean_top_m: f64,
    /// Bottom height AGL of lower shear wind layer \[m\] (default `0.0`).
    pub low_bottom_m: f64,
    /// Top height AGL of lower shear wind layer \[m\] (default `500.0`).
    pub low_top_m: f64,
    /// Bottom height AGL of upper shear wind layer \[m\] (default `5500.0`).
    pub high_bottom_m: f64,
    /// Top height AGL of upper shear wind layer \[m\] (default `6000.0`).
    pub high_top_m: f64,
    /// Midpoint quadrature samples for the mean wind layer (default `24`).
    pub mean_npts: usize,
    /// Midpoint quadrature samples for each shear boundary layer (default `4`).
    pub shear_npts: usize,
    /// Orthogonal Bunkers deviation magnitude [m s-1] (default `7.5`).
    pub storm_deviation: f64,
}

impl Default for BunkersConfig {
    #[inline]
    fn default() -> Self {
        Self {
            mean_bottom_m: 0.0,
            mean_top_m: 6000.0,
            low_bottom_m: 0.0,
            low_top_m: 500.0,
            high_bottom_m: 5500.0,
            high_top_m: 6000.0,
            mean_npts: 24,
            shear_npts: 4,
            storm_deviation: 7.5,
        }
    }
}

impl BunkersConfig {
    /// Validate Bunkers layer bounds, quadrature counts, and deviation speed.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("mean_bottom_m", self.mean_bottom_m),
            ("low_bottom_m", self.low_bottom_m),
            ("high_bottom_m", self.high_bottom_m),
            ("storm_deviation", self.storm_deviation),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "BunkersConfig.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        for (lo_name, lo, hi_name, hi) in [
            (
                "mean_bottom_m",
                self.mean_bottom_m,
                "mean_top_m",
                self.mean_top_m,
            ),
            (
                "low_bottom_m",
                self.low_bottom_m,
                "low_top_m",
                self.low_top_m,
            ),
            (
                "high_bottom_m",
                self.high_bottom_m,
                "high_top_m",
                self.high_top_m,
            ),
        ] {
            if !hi.is_finite() || hi <= lo {
                return Err(FullposError::InvalidArgument(format!(
                    "BunkersConfig.{hi_name} ({hi}) must be finite and > {lo_name} ({lo})"
                )));
            }
        }
        if self.mean_npts == 0 || self.shear_npts == 0 {
            return Err(FullposError::InvalidArgument(format!(
                "BunkersConfig quadrature counts must be >= 1, got mean_npts={}, shear_npts={}",
                self.mean_npts, self.shear_npts
            )));
        }
        Ok(())
    }
}

/// Storm motion selection for Storm-Relative Helicity (`FPSRH`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StormMotionMode {
    /// Verbatim OpenIFS CY49R1 `FPSTRMM`: pressure-weighted mean wind in lowest `top_height_m` AGL
    /// (default `RSTRMMH = 6000.0 m`).
    Fpstrmm { top_height_m: f64 },
    /// Bunkers et al. (2000) right-moving supercell storm motion (0–6 km mean wind + 7.5 m/s right of 0–6 km shear).
    BunkersRight,
    /// Bunkers et al. (2000) left-moving supercell storm motion (0–6 km mean wind + 7.5 m/s left of 0–6 km shear).
    BunkersLeft,
    /// User-supplied explicit storm motion `(storm_u, storm_v)`.
    Explicit,
}

/// Output bundle of Storm-Relative Helicity (`FPSRH` + `FPSTRMM` / Bunkers).
#[derive(Debug, Clone)]
pub struct SrhResult<T: FullposFloat> {
    /// Storm-relative helicity [m2 s-2] `(ncol,)`.
    pub srh: Vec<T>,
    /// Storm motion u-component [m s-1] `(ncol,)`.
    pub storm_u: Vec<T>,
    /// Storm motion v-component [m s-1] `(ncol,)`.
    pub storm_v: Vec<T>,
}

struct SrhResultErased {
    srh: FloatVecOut,
    storm_u: FloatVecOut,
    storm_v: FloatVecOut,
}

impl SrhResultErased {
    #[inline]
    fn into_typed<T: FullposFloat>(self) -> Result<SrhResult<T>> {
        Ok(SrhResult {
            srh: self.srh.into_vec()?,
            storm_u: self.storm_u.into_vec()?,
            storm_v: self.storm_v.into_vec()?,
        })
    }
}

fn dispatch_2_out_tiles(
    total_work: usize,
    a: &mut FloatVecOut,
    b: &mut FloatVecOut,
    run_tile: impl Fn(usize, FloatSliceOut<'_>, FloatSliceOut<'_>) + Sync + Send,
) {
    if should_parallelize(total_work) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        match (a, b) {
            (FloatVecOut::F32(va), FloatVecOut::F32(vb)) => {
                par_chunks_mut_2(va, vb, tile_cols, true, |start, ca, cb| {
                    run_tile(start, FloatSliceOut::F32(ca), FloatSliceOut::F32(cb));
                });
            }
            (FloatVecOut::F64(va), FloatVecOut::F64(vb)) => {
                par_chunks_mut_2(va, vb, tile_cols, true, |start, ca, cb| {
                    run_tile(start, FloatSliceOut::F64(ca), FloatSliceOut::F64(cb));
                });
            }
            _ => unreachable!("mismatched 2-way output precisions"),
        }
    } else {
        run_tile(0, a.as_mut_slice(), b.as_mut_slice());
    }
}

fn dispatch_3_out_tiles(
    total_work: usize,
    a: &mut FloatVecOut,
    b: &mut FloatVecOut,
    c: &mut FloatVecOut,
    run_tile: impl Fn(usize, FloatSliceOut<'_>, FloatSliceOut<'_>, FloatSliceOut<'_>) -> Result<()>
        + Sync
        + Send,
) -> Result<()> {
    if should_parallelize(total_work) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        match (a, b, c) {
            (FloatVecOut::F32(va), FloatVecOut::F32(vb), FloatVecOut::F32(vc)) => {
                try_par_chunks_mut_3(va, vb, vc, tile_cols, true, |start, ca, cb, cc| {
                    run_tile(
                        start,
                        FloatSliceOut::F32(ca),
                        FloatSliceOut::F32(cb),
                        FloatSliceOut::F32(cc),
                    )
                })?;
            }
            (FloatVecOut::F64(va), FloatVecOut::F64(vb), FloatVecOut::F64(vc)) => {
                try_par_chunks_mut_3(va, vb, vc, tile_cols, true, |start, ca, cb, cc| {
                    run_tile(
                        start,
                        FloatSliceOut::F64(ca),
                        FloatSliceOut::F64(cb),
                        FloatSliceOut::F64(cc),
                    )
                })?;
            }
            _ => unreachable!("mismatched 3-way output precisions"),
        }
    } else {
        run_tile(0, a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice())?;
    }
    Ok(())
}

#[inline(always)]
fn detect_bottom_up_geop(geop_full: &[f64]) -> bool {
    let mut first = None;
    for &z in geop_full {
        if z.is_finite() {
            first = Some(z);
            break;
        }
    }
    let mut last = None;
    for &z in geop_full.iter().rev() {
        if z.is_finite() {
            last = Some(z);
            break;
        }
    }
    matches!((first, last), (Some(a), Some(b)) if a < b)
}

#[inline(always)]
fn td_idx(k: usize, nlev: usize, bottom_up: bool) -> usize {
    if bottom_up {
        nlev - 1 - k
    } else {
        k
    }
}

/// Single-column verbatim OpenIFS CY49R1 `FPSTRMM` (`fpstrmm.F90:82-104`).
///
/// Expects `delp_neg[k] = presh[k] - presh[k + 1]` (< 0, matching `endpos.F90:623` / `phymfpos.F90:472`).
#[inline]
fn fpstrmm_col_with_tc(
    u: &[f64],
    v: &[f64],
    delp_neg: &[f64],
    presf: &[f64],
    orog: f64,
    geop_full: &[f64],
    rstrmmh: f64,
    thermo: &CustomThermo,
) -> (f64, f64) {
    if !orog.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let nlev = u.len();
    let bottom_up = detect_bottom_up_geop(geop_full);
    let mut su = 0.0_f64;
    let mut sv = 0.0_f64;
    let mut itlev: usize = nlev; // 1-based Fortran index
    let z_thresh = rstrmmh * thermo.g() + orog;

    for k in (0..nlev).rev() {
        let ik = td_idx(k, nlev, bottom_up);
        if !geop_full[ik].is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if geop_full[ik] <= z_thresh {
            su -= u[ik] * delp_neg[ik];
            sv -= v[ik] * delp_neg[ik];
            itlev = itlev.saturating_sub(1);
        } else {
            break;
        }
    }
    let top_idx = itlev.max(1) - 1;
    let zoverdp =
        presf[td_idx(nlev - 1, nlev, bottom_up)] - presf[td_idx(top_idx, nlev, bottom_up)];
    if zoverdp.abs() > 0.0 {
        (su / zoverdp, sv / zoverdp)
    } else {
        (0.0, 0.0)
    }
}

/// Bunkers et al. (2000) ID right-moving (`right == true`) or left-moving (`right == false`) storm motion.
fn bunkers_storm_motion_col_with_tc(
    u: &[f64],
    v: &[f64],
    orog: f64,
    geop_full: &[f64],
    right: bool,
    bunkers: &BunkersConfig,
    thermo: &CustomThermo,
) -> (f64, f64) {
    let nlev = u.len();
    let bottom_up = detect_bottom_up_geop(geop_full);
    let i_bot = td_idx(nlev - 1, nlev, bottom_up);
    let i_top = td_idx(0, nlev, bottom_up);
    if !orog.is_finite() || !geop_full[i_bot].is_finite() {
        return (f64::NAN, f64::NAN);
    }

    // Linear height-AGL wind interpolation helper
    let wind_at_z = |z_target: f64| -> (f64, f64) {
        let g_target = orog + z_target * thermo.g();
        if !g_target.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if g_target <= geop_full[i_bot] {
            return (u[i_bot], v[i_bot]);
        }
        for k in (0..(nlev - 1)).rev() {
            let ik = td_idx(k, nlev, bottom_up);
            let ik1 = td_idx(k + 1, nlev, bottom_up);
            if !geop_full[ik].is_finite() {
                return (f64::NAN, f64::NAN);
            }
            if geop_full[ik] >= g_target && g_target >= geop_full[ik1] {
                let dg = geop_full[ik] - geop_full[ik1];
                let w = if dg > 0.0 {
                    (g_target - geop_full[ik1]) / dg
                } else {
                    0.0
                };
                return (u[ik1] + w * (u[ik] - u[ik1]), v[ik1] + w * (v[ik] - v[ik1]));
            }
        }
        if geop_full[i_top].is_finite() && g_target >= geop_full[i_top] {
            (u[i_top], v[i_top])
        } else {
            (f64::NAN, f64::NAN)
        }
    };

    // Height-averaged wind over [z_lo, z_hi] AGL via 12-point midpoint rule
    let mean_wind_layer = |z_lo: f64, z_hi: f64, npts: usize| -> (f64, f64) {
        let mut su = 0.0;
        let mut sv = 0.0;
        let step = (z_hi - z_lo) / (npts as f64);
        for i in 0..npts {
            let z = z_lo + (i as f64 + 0.5) * step;
            let (uz, vz) = wind_at_z(z);
            su += uz;
            sv += vz;
        }
        (su / (npts as f64), sv / (npts as f64))
    };

    let (u_mean, v_mean) =
        mean_wind_layer(bunkers.mean_bottom_m, bunkers.mean_top_m, bunkers.mean_npts);
    let (u_lo, v_lo) = mean_wind_layer(bunkers.low_bottom_m, bunkers.low_top_m, bunkers.shear_npts);
    let (u_hi, v_hi) = mean_wind_layer(
        bunkers.high_bottom_m,
        bunkers.high_top_m,
        bunkers.shear_npts,
    );
    let du = u_hi - u_lo;
    let dv = v_hi - v_lo;
    let shear_mag = (du * du + dv * dv).sqrt();
    if shear_mag <= 1.0e-12 {
        return (u_mean, v_mean);
    }
    // Right of shear vector (du, dv) is (dv, -du); left is (-dv, du)
    let sign = if right { 1.0 } else { -1.0 };
    (
        u_mean + sign * bunkers.storm_deviation * (dv / shear_mag),
        v_mean - sign * bunkers.storm_deviation * (du / shear_mag),
    )
}

/// Single-column verbatim OpenIFS CY49R1 `FPSRH` (`fpsrh.F90:85-105`).
#[inline]
fn fpsrh_col_with_tc(
    u: &[f64],
    v: &[f64],
    orog: f64,
    geop_full: &[f64],
    strmmu: f64,
    strmmv: f64,
    rsrhh: f64,
    thermo: &CustomThermo,
) -> f64 {
    let nlev = u.len();
    let bottom_up = detect_bottom_up_geop(geop_full);
    let mut srh = 0.0_f64;
    let rg = thermo.g();
    let z_thresh = rsrhh * rg + orog;
    if !z_thresh.is_finite() {
        return f64::NAN;
    }

    for k in (1..nlev).rev() {
        let ik = td_idx(k, nlev, bottom_up);
        if !geop_full[ik].is_finite() {
            return f64::NAN;
        }
        if geop_full[ik] <= z_thresh {
            let ik_above = td_idx(k - 1, nlev, bottom_up);
            if !geop_full[ik_above].is_finite() {
                return f64::NAN;
            }
            let dz = (geop_full[ik_above] - geop_full[ik]) / rg;
            let (dudz, dvdz) = if dz.abs() > 0.0 {
                ((u[ik_above] - u[ik]) / dz, (v[ik_above] - v[ik]) / dz)
            } else {
                (0.0, 0.0)
            };
            srh += ((v[ik] - strmmv) * dudz - (u[ik] - strmmu) * dvdz) * dz;
        } else {
            break;
        }
    }
    srh
}

/// Direct batched OpenIFS CY49R1 `FPSTRMM` (`fpstrmm.F90`) from precomputed `delp_neg`, `presf`, `geop_full`.
#[allow(clippy::too_many_arguments)]
pub fn fpstrmm<T: FullposFloat>(
    u: &[T],
    v: &[T],
    delp_neg: &[f64],
    presf: &[f64],
    orog: &[f64],
    geop_full: &[f64],
    ncol: usize,
    nlev: usize,
    rstrmmh: f64,
) -> Result<(Vec<T>, Vec<T>)> {
    let thermo = default_custom_thermo();
    let (su, sv) = fpstrmm_impl(
        FloatSliceIn::from_slice(u),
        FloatSliceIn::from_slice(v),
        delp_neg,
        presf,
        orog,
        geop_full,
        ncol,
        nlev,
        rstrmmh,
        &thermo,
        is_f32_type::<T>(),
    )?;
    Ok((su.into_vec()?, sv.into_vec()?))
}

/// Direct batched `FPSTRMM` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpstrmm_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    delp_neg: &[f64],
    presf: &[f64],
    orog: &[f64],
    geop_full: &[f64],
    ncol: usize,
    nlev: usize,
    rstrmmh: f64,
    constants: &ThermodynamicConstants,
) -> Result<(Vec<T>, Vec<T>)> {
    let thermo = constants.into_custom()?;
    let (su, sv) = fpstrmm_impl(
        FloatSliceIn::from_slice(u),
        FloatSliceIn::from_slice(v),
        delp_neg,
        presf,
        orog,
        geop_full,
        ncol,
        nlev,
        rstrmmh,
        &thermo,
        is_f32_type::<T>(),
    )?;
    Ok((su.into_vec()?, sv.into_vec()?))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpstrmm_run_tile(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    delp_neg: &[f64],
    presf: &[f64],
    orog: &[f64],
    geop_full: &[f64],
    nlev: usize,
    rstrmmh: f64,
    thermo: &CustomThermo,
    col_start: usize,
    mut su_c: FloatSliceOut<'_>,
    mut sv_c: FloatSliceOut<'_>,
) {
    let mut u_buf = ColBuf::for_slice(u, nlev);
    let mut v_buf = ColBuf::for_slice(v, nlev);
    for local_j in 0..su_c.len() {
        let j = col_start + local_j;
        let base = j * nlev;
        let u_col = u.read_col_into(base, nlev, &mut u_buf);
        let v_col = v.read_col_into(base, nlev, &mut v_buf);
        let (cu, cv) = fpstrmm_col_with_tc(
            u_col,
            v_col,
            &delp_neg[base..base + nlev],
            &presf[base..base + nlev],
            orog[j],
            &geop_full[base..base + nlev],
            rstrmmh,
            thermo,
        );
        su_c.set_f64(local_j, cu);
        sv_c.set_f64(local_j, cv);
    }
}

#[allow(clippy::too_many_arguments)]
fn fpstrmm_impl(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    delp_neg: &[f64],
    presf: &[f64],
    orog: &[f64],
    geop_full: &[f64],
    ncol: usize,
    nlev: usize,
    rstrmmh: f64,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<(FloatVecOut, FloatVecOut)> {
    if ncol == 0 || nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "fpstrmm requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if u.len() != total
        || v.len() != total
        || delp_neg.len() != total
        || presf.len() != total
        || geop_full.len() != total
        || orog.len() != ncol
    {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, orog length {ncol}"),
            format!(
                "u={}, v={}, delp={}, presf={}, geop={}, orog={}",
                u.len(),
                v.len(),
                delp_neg.len(),
                presf.len(),
                geop_full.len(),
                orog.len()
            ),
        ));
    }

    let mut su = FloatVecOut::zeroed(ncol, is_f32);
    let mut sv = FloatVecOut::zeroed(ncol, is_f32);
    dispatch_2_out_tiles(total, &mut su, &mut sv, |col_start, uc, vc| {
        fpstrmm_run_tile(
            u, v, delp_neg, presf, orog, geop_full, nlev, rstrmmh, thermo, col_start, uc, vc,
        );
    });
    Ok((su, sv))
}

/// Direct batched OpenIFS CY49R1 `FPSRH` (`fpsrh.F90`) from precomputed `geop_full` and storm motion.
#[allow(clippy::too_many_arguments)]
pub fn fpsrh<T: FullposFloat>(
    u: &[T],
    v: &[T],
    orog: &[f64],
    geop_full: &[f64],
    strmmu: &[f64],
    strmmv: &[f64],
    ncol: usize,
    nlev: usize,
    rsrhh: f64,
) -> Result<Vec<T>> {
    let thermo = default_custom_thermo();
    fpsrh_impl(
        FloatSliceIn::from_slice(u),
        FloatSliceIn::from_slice(v),
        orog,
        geop_full,
        strmmu,
        strmmv,
        ncol,
        nlev,
        rsrhh,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Direct batched `FPSRH` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpsrh_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    orog: &[f64],
    geop_full: &[f64],
    strmmu: &[f64],
    strmmv: &[f64],
    ncol: usize,
    nlev: usize,
    rsrhh: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = constants.into_custom()?;
    fpsrh_impl(
        FloatSliceIn::from_slice(u),
        FloatSliceIn::from_slice(v),
        orog,
        geop_full,
        strmmu,
        strmmv,
        ncol,
        nlev,
        rsrhh,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fpsrh_run_tile(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    orog: &[f64],
    geop_full: &[f64],
    strmmu: &[f64],
    strmmv: &[f64],
    nlev: usize,
    rsrhh: f64,
    thermo: &CustomThermo,
    col_start: usize,
    mut out_c: FloatSliceOut<'_>,
) {
    let mut u_buf = ColBuf::for_slice(u, nlev);
    let mut v_buf = ColBuf::for_slice(v, nlev);
    for local_j in 0..out_c.len() {
        let j = col_start + local_j;
        let base = j * nlev;
        let u_col = u.read_col_into(base, nlev, &mut u_buf);
        let v_col = v.read_col_into(base, nlev, &mut v_buf);
        let val = fpsrh_col_with_tc(
            u_col,
            v_col,
            orog[j],
            &geop_full[base..base + nlev],
            strmmu[j],
            strmmv[j],
            rsrhh,
            thermo,
        );
        out_c.set_f64(local_j, val);
    }
}

#[allow(clippy::too_many_arguments)]
fn fpsrh_impl(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    orog: &[f64],
    geop_full: &[f64],
    strmmu: &[f64],
    strmmv: &[f64],
    ncol: usize,
    nlev: usize,
    rsrhh: f64,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    if ncol == 0 || nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "fpsrh requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if u.len() != total
        || v.len() != total
        || geop_full.len() != total
        || orog.len() != ncol
        || strmmu.len() != ncol
        || strmmv.len() != ncol
    {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, 1D arrays length {ncol}"),
            format!(
                "u={}, v={}, geop={}, orog={}, strmmu={}, strmmv={}",
                u.len(),
                v.len(),
                geop_full.len(),
                orog.len(),
                strmmu.len(),
                strmmv.len()
            ),
        ));
    }

    let mut out = FloatVecOut::zeroed(ncol, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(total),
        tile_cols,
        tile_cols,
        || (),
        |(), col_start, chunk| {
            fpsrh_run_tile(
                u, v, orog, geop_full, strmmu, strmmv, nlev, rsrhh, thermo, col_start, chunk,
            );
        },
    );
    Ok(out)
}

/// Integrated cache-resident 256-column tiled SRH diagnosis on hybrid model levels
/// (`GPHPRE` + `GPGEO` + `FPSTRMM`/Bunkers/explicit storm motion + `FPSRH`, zero 3D temp allocation).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_hybrid<T: FullposFloat>(
    u: &[T],
    v: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
) -> Result<SrhResult<T>> {
    diagnose_srh_hybrid_with_options(
        u,
        v,
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orog,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        None,
        7.5,
    )
}

/// Integrated SRH diagnosis on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_hybrid_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: &ThermodynamicConstants,
) -> Result<SrhResult<T>> {
    diagnose_srh_hybrid_with_options(
        u,
        v,
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orog,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        Some(constants),
        7.5,
    )
}

/// Integrated SRH diagnosis on hybrid levels with optional custom [`ThermodynamicConstants`]
/// and Bunkers storm-motion deviation (`m s-1`, default `7.5`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_hybrid_with_options<T: FullposFloat>(
    u: &[T],
    v: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    storm_deviation: f64,
) -> Result<SrhResult<T>> {
    let bunkers = BunkersConfig {
        storm_deviation,
        ..BunkersConfig::default()
    };
    diagnose_srh_hybrid_with_bunkers(
        u,
        v,
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orog,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        constants,
        &bunkers,
    )
}

/// Integrated SRH diagnosis on hybrid levels with optional [`ThermodynamicConstants`]
/// and explicit [`BunkersConfig`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_hybrid_with_bunkers<T: FullposFloat>(
    u: &[T],
    v: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    bunkers: &BunkersConfig,
) -> Result<SrhResult<T>> {
    let thermo = resolve_custom_thermo(constants)?;
    let erased = diagnose_srh_hybrid_impl(
        FloatSliceIn::from_slice(u),
        FloatSliceIn::from_slice(v),
        FloatSliceIn::from_slice(temperature),
        specific_humidity.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orog,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        bunkers,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

struct SrhHybridCtx<'a> {
    u: FloatSliceIn<'a>,
    v: FloatSliceIn<'a>,
    temperature: FloatSliceIn<'a>,
    specific_humidity: Option<FloatSliceIn<'a>>,
    nlev: usize,
    ak: &'a [f64],
    bk: &'a [f64],
    vdelb: &'a [f64],
    vc: &'a [f64],
    ps: &'a [f64],
    orog: &'a [f64],
    has_zero_top: bool,
    has_invalid_ps: bool,
    reversed: bool,
    top_pressure: f64,
    prefix: &'a HybridTopPrefix,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&'a [f64]>,
    explicit_storm_v: Option<&'a [f64]>,
    bunkers: BunkersConfig,
    thermo: &'a CustomThermo,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_srh_col_into(
    u_col: &[f64],
    v_col: &[f64],
    delp_neg: Option<&[f64]>,
    presf: Option<&[f64]>,
    orog_j: f64,
    phi_f: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    bunkers: &BunkersConfig,
    thermo: &CustomThermo,
    j: usize,
    local_j: usize,
    srh_c: &mut FloatSliceOut<'_>,
    su_c: &mut FloatSliceOut<'_>,
    sv_c: &mut FloatSliceOut<'_>,
) -> Result<()> {
    let (cu, cv) = match mode {
        StormMotionMode::Fpstrmm { top_height_m: h } => {
            let dp = delp_neg.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StormMotionMode::Fpstrmm requires delp_neg".to_string(),
                )
            })?;
            let pf = presf.ok_or_else(|| {
                FullposError::InvalidArgument("StormMotionMode::Fpstrmm requires presf".to_string())
            })?;
            fpstrmm_col_with_tc(u_col, v_col, dp, pf, orog_j, phi_f, h, thermo)
        }
        StormMotionMode::BunkersRight => {
            bunkers_storm_motion_col_with_tc(u_col, v_col, orog_j, phi_f, true, bunkers, thermo)
        }
        StormMotionMode::BunkersLeft => {
            bunkers_storm_motion_col_with_tc(u_col, v_col, orog_j, phi_f, false, bunkers, thermo)
        }
        StormMotionMode::Explicit => {
            let su = explicit_storm_u.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StormMotionMode::Explicit requires explicit_storm_u".to_string(),
                )
            })?;
            let sv = explicit_storm_v.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StormMotionMode::Explicit requires explicit_storm_v".to_string(),
                )
            })?;
            (su[j], sv[j])
        }
    };
    let val = fpsrh_col_with_tc(u_col, v_col, orog_j, phi_f, cu, cv, top_height_m, thermo);
    srh_c.set_f64(local_j, val);
    su_c.set_f64(local_j, cu);
    sv_c.set_f64(local_j, cv);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_srh_common(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    orog: &[f64],
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    bunkers: &BunkersConfig,
    caller: &str,
) -> Result<usize> {
    if !top_height_m.is_finite() || top_height_m <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "top_height_m must be positive and finite, got {top_height_m}"
        )));
    }
    if let StormMotionMode::Fpstrmm { top_height_m: sm_h } = mode {
        if !sm_h.is_finite() || sm_h <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "storm_motion_height_m must be positive and finite, got {sm_h}"
            )));
        }
    }
    bunkers.validate()?;
    if ncol == 0 || nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if u.len() != total || v.len() != total || orog.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, orog length {ncol}"),
            format!("u={}, v={}, orog={}", u.len(), v.len(), orog.len()),
        ));
    }
    if mode == StormMotionMode::Explicit {
        match (explicit_storm_u, explicit_storm_v) {
            (Some(su), Some(sv)) if su.len() == ncol && sv.len() == ncol => {}
            _ => {
                return Err(FullposError::InvalidArgument(
                    "StormMotionMode::Explicit requires storm_u and storm_v of length ncol"
                        .to_string(),
                ));
            }
        }
    }
    Ok(total)
}

#[inline(never)]
fn diagnose_srh_hybrid_tile(
    ctx: &SrhHybridCtx<'_>,
    col_start: usize,
    mut srh_c: FloatSliceOut<'_>,
    mut su_c: FloatSliceOut<'_>,
    mut sv_c: FloatSliceOut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut delp = vec![0.0_f64; nlev];
    let mut delp_neg = vec![0.0_f64; nlev];
    let mut rdelp = vec![0.0_f64; nlev];
    let mut lnpr = vec![0.0_f64; nlev];
    let mut alph = vec![0.0_f64; nlev];
    let mut rtgr = vec![0.0_f64; nlev];

    let mut u_buf = ColBuf::for_slice(ctx.u, nlev);
    let mut v_buf = ColBuf::for_slice(ctx.v, nlev);
    let mut t_buf = ColBuf::for_slice(ctx.temperature, nlev);
    let mut q_buf = ColBuf::for_opt_slice(ctx.specific_humidity, nlev);
    let mut u_rev = Vec::with_capacity(nlev);
    let mut v_rev = Vec::with_capacity(nlev);
    let mut t_rev = Vec::with_capacity(nlev);
    let mut q_rev = Vec::with_capacity(nlev);
    let mut r_col = vec![ctx.thermo.rd(); nlev];
    let mut phi_h = vec![0.0_f64; nlev + 1];
    let mut phi_f = vec![0.0_f64; nlev];

    for local_j in 0..srh_c.len() {
        let j = col_start + local_j;
        let ps_j = ctx.ps[j];
        if ctx.has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
            let (cu, cv) = match ctx.mode {
                StormMotionMode::Explicit => (
                    ctx.explicit_storm_u.map_or(f64::NAN, |s| s[j]),
                    ctx.explicit_storm_v.map_or(f64::NAN, |s| s[j]),
                ),
                StormMotionMode::Fpstrmm { .. }
                | StormMotionMode::BunkersRight
                | StormMotionMode::BunkersLeft => (f64::NAN, f64::NAN),
            };
            srh_c.set_f64(local_j, f64::NAN);
            su_c.set_f64(local_j, cu);
            sv_c.set_f64(local_j, cv);
            continue;
        }
        gphpre_col_with_prefix(
            ctx.ak,
            ctx.bk,
            ctx.vdelb,
            ctx.vc,
            ps_j,
            ctx.has_zero_top,
            ctx.top_pressure,
            true,
            ctx.prefix,
            &mut presh,
            &mut presf,
            &mut delp,
            &mut rdelp,
            &mut lnpr,
            &mut alph,
            &mut rtgr,
        )?;
        let base = j * nlev;
        let u_col = copy_ordered_slice(
            ctx.u.read_col_into(base, nlev, &mut u_buf),
            ctx.reversed,
            &mut u_rev,
        );
        let v_col = copy_ordered_slice(
            ctx.v.read_col_into(base, nlev, &mut v_buf),
            ctx.reversed,
            &mut v_rev,
        );
        let t_col = copy_ordered_slice(
            ctx.temperature.read_col_into(base, nlev, &mut t_buf),
            ctx.reversed,
            &mut t_rev,
        );
        for k in 0..nlev {
            delp_neg[k] = presh[k] - presh[k + 1]; // exact endpos.F90:623 sign (< 0)
        }
        if let Some(q) = ctx.specific_humidity {
            let q_col = copy_ordered_slice(
                q.read_col_into(base, nlev, &mut q_buf),
                ctx.reversed,
                &mut q_rev,
            );
            for k in 0..nlev {
                r_col[k] = gprcp_point_with(q_col[k], *ctx.thermo).0;
            }
        }
        gpgeo_col(
            t_col,
            &r_col,
            &lnpr,
            &alph,
            ctx.orog[j],
            &mut phi_h,
            &mut phi_f,
        );

        eval_srh_col_into(
            u_col,
            v_col,
            Some(&delp_neg),
            Some(&presf),
            ctx.orog[j],
            &phi_f,
            ctx.top_height_m,
            ctx.mode,
            ctx.explicit_storm_u,
            ctx.explicit_storm_v,
            &ctx.bunkers,
            ctx.thermo,
            j,
            local_j,
            &mut srh_c,
            &mut su_c,
            &mut sv_c,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn diagnose_srh_hybrid_impl(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    bunkers: &BunkersConfig,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<SrhResultErased> {
    let total = validate_srh_common(
        u,
        v,
        orog,
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        bunkers,
        "diagnose_srh_hybrid",
    )?;
    validate_hybrid_ab(ak, bk, 2)?;
    if ak.len() != nlev + 1 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_srh_hybrid invalid ak.len()={} for nlev={nlev}",
            ak.len()
        )));
    }
    if temperature.len() != total || ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total}, ps length {ncol}"),
            format!("t={}, ps={}", temperature.len(), ps.len()),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }

    let (core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let (ak_rev_buf, bk_rev_buf): (Vec<f64>, Vec<f64>) = if core.reversed {
        (
            ak.iter().copied().rev().collect(),
            bk.iter().copied().rev().collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let (ak_eff, bk_eff): (&[f64], &[f64]) = if core.reversed {
        (&ak_rev_buf, &bk_rev_buf)
    } else {
        (ak, bk)
    };

    let top_pressure = thermo.top_pressure();
    let (vdelb, vc, has_zero_top, prefix) =
        prepare_gphpre_batch_tolerant(ak_eff, bk_eff, ps, true, top_pressure)?;

    let mut srh = FloatVecOut::zeroed(ncol, is_f32);
    let mut storm_u = FloatVecOut::zeroed(ncol, is_f32);
    let mut storm_v = FloatVecOut::zeroed(ncol, is_f32);

    let ctx = SrhHybridCtx {
        u,
        v,
        temperature,
        specific_humidity,
        nlev,
        ak: ak_eff,
        bk: bk_eff,
        vdelb: &vdelb,
        vc: &vc,
        ps,
        orog,
        has_zero_top,
        has_invalid_ps,
        reversed: core.reversed,
        top_pressure,
        prefix: &prefix,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        bunkers: *bunkers,
        thermo,
    };

    dispatch_3_out_tiles(
        total,
        &mut srh,
        &mut storm_u,
        &mut storm_v,
        |col_start, sc, uc, vc| diagnose_srh_hybrid_tile(&ctx, col_start, sc, uc, vc),
    )?;

    Ok(SrhResultErased {
        srh,
        storm_u,
        storm_v,
    })
}

/// Diagnose SRH directly from explicit `(u, v, geop_full, orog)` (e.g. on pressure or height levels)
/// using Bunkers or explicit storm motion (or `FPSTRMM` when `pressure` & `delp_neg` are provided).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop_full: &[f64],
    orog: &[f64],
    presf: Option<&[f64]>,
    delp_neg: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
) -> Result<SrhResult<T>> {
    diagnose_srh_geopotential_with_options(
        u,
        v,
        geop_full,
        orog,
        presf,
        delp_neg,
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        None,
        7.5,
    )
}

/// Diagnose SRH from explicit geopotential with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop_full: &[f64],
    orog: &[f64],
    presf: Option<&[f64]>,
    delp_neg: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: &ThermodynamicConstants,
) -> Result<SrhResult<T>> {
    diagnose_srh_geopotential_with_options(
        u,
        v,
        geop_full,
        orog,
        presf,
        delp_neg,
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        Some(constants),
        7.5,
    )
}

/// Diagnose SRH from explicit geopotential with optional custom [`ThermodynamicConstants`]
/// and Bunkers storm-motion deviation (`m s-1`, default `7.5`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential_with_options<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop_full: &[f64],
    orog: &[f64],
    presf: Option<&[f64]>,
    delp_neg: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    storm_deviation: f64,
) -> Result<SrhResult<T>> {
    let bunkers = BunkersConfig {
        storm_deviation,
        ..BunkersConfig::default()
    };
    diagnose_srh_geopotential_with_bunkers(
        u,
        v,
        geop_full,
        orog,
        presf,
        delp_neg,
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        constants,
        &bunkers,
    )
}

/// Diagnose SRH from explicit geopotential with optional [`ThermodynamicConstants`]
/// and explicit [`BunkersConfig`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential_with_bunkers<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop_full: &[f64],
    orog: &[f64],
    presf: Option<&[f64]>,
    delp_neg: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    bunkers: &BunkersConfig,
) -> Result<SrhResult<T>> {
    let thermo = resolve_custom_thermo(constants)?;
    let erased = diagnose_srh_geopotential_impl(
        FloatSliceIn::from_slice(u),
        FloatSliceIn::from_slice(v),
        FloatSliceIn::F64(geop_full),
        orog,
        presf.map(FloatSliceIn::F64),
        delp_neg.map(FloatSliceIn::F64),
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        bunkers,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

/// Diagnose SRH from explicit geopotential accepting independent `f32`/`f64` 3D input slices
/// via [`FloatSliceRef`] and widening columns in thread-local scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential_slices<T: FullposFloat>(
    u: FloatSliceRef<'_>,
    v: FloatSliceRef<'_>,
    geop_full: FloatSliceRef<'_>,
    orog: &[f64],
    presf: Option<FloatSliceRef<'_>>,
    delp_neg: Option<FloatSliceRef<'_>>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    bunkers: &BunkersConfig,
) -> Result<SrhResult<T>> {
    let thermo = resolve_custom_thermo(constants)?;
    let erased = diagnose_srh_geopotential_impl(
        FloatSliceIn::from_ref(u),
        FloatSliceIn::from_ref(v),
        FloatSliceIn::from_ref(geop_full),
        orog,
        presf.map(FloatSliceIn::from_ref),
        delp_neg.map(FloatSliceIn::from_ref),
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        bunkers,
        &thermo,
        is_f32_type::<T>(),
    )?;
    erased.into_typed()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_srh_geopotential_tile(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    geop_full: FloatSliceIn<'_>,
    orog: &[f64],
    presf: Option<FloatSliceIn<'_>>,
    delp_neg: Option<FloatSliceIn<'_>>,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    bunkers: &BunkersConfig,
    thermo: &CustomThermo,
    col_start: usize,
    mut srh_c: FloatSliceOut<'_>,
    mut su_c: FloatSliceOut<'_>,
    mut sv_c: FloatSliceOut<'_>,
) -> Result<()> {
    let mut u_buf = ColBuf::for_slice(u, nlev);
    let mut v_buf = ColBuf::for_slice(v, nlev);
    let mut g_buf = ColBuf::for_slice(geop_full, nlev);
    let mut p_buf = ColBuf::for_opt_slice(presf, nlev);
    let mut dp_buf = ColBuf::for_opt_slice(delp_neg, nlev);
    for local_j in 0..srh_c.len() {
        let j = col_start + local_j;
        let base = j * nlev;
        let u_col = u.read_col_into(base, nlev, &mut u_buf);
        let v_col = v.read_col_into(base, nlev, &mut v_buf);
        let gf = geop_full.read_col_into(base, nlev, &mut g_buf);
        let dp_col = delp_neg.map(|d| d.read_col_into(base, nlev, &mut dp_buf));
        let p_col = presf.map(|p| p.read_col_into(base, nlev, &mut p_buf));
        eval_srh_col_into(
            u_col,
            v_col,
            dp_col,
            p_col,
            orog[j],
            gf,
            top_height_m,
            mode,
            explicit_storm_u,
            explicit_storm_v,
            bunkers,
            thermo,
            j,
            local_j,
            &mut srh_c,
            &mut su_c,
            &mut sv_c,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn diagnose_srh_geopotential_impl(
    u: FloatSliceIn<'_>,
    v: FloatSliceIn<'_>,
    geop_full: FloatSliceIn<'_>,
    orog: &[f64],
    presf: Option<FloatSliceIn<'_>>,
    delp_neg: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    bunkers: &BunkersConfig,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<SrhResultErased> {
    let total = validate_srh_common(
        u,
        v,
        orog,
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        bunkers,
        "diagnose_srh_geopotential",
    )?;
    if geop_full.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("geop_full length {total}"),
            geop_full.len().to_string(),
        ));
    }
    if let Some(p) = presf {
        if p.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("presf length {total}"),
                p.len().to_string(),
            ));
        }
    }
    if let Some(d) = delp_neg {
        if d.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("delp_neg length {total}"),
                d.len().to_string(),
            ));
        }
    }
    if matches!(mode, StormMotionMode::Fpstrmm { .. }) && (presf.is_none() || delp_neg.is_none()) {
        return Err(FullposError::InvalidArgument(
            "StormMotionMode::Fpstrmm requires presf and delp_neg".to_string(),
        ));
    }

    let mut srh = FloatVecOut::zeroed(ncol, is_f32);
    let mut storm_u = FloatVecOut::zeroed(ncol, is_f32);
    let mut storm_v = FloatVecOut::zeroed(ncol, is_f32);

    dispatch_3_out_tiles(
        total,
        &mut srh,
        &mut storm_u,
        &mut storm_v,
        |col_start, sc, uc, vc| {
            diagnose_srh_geopotential_tile(
                u,
                v,
                geop_full,
                orog,
                presf,
                delp_neg,
                nlev,
                top_height_m,
                mode,
                explicit_storm_u,
                explicit_storm_v,
                bunkers,
                thermo,
                col_start,
                sc,
                uc,
                vc,
            )
        },
    )?;

    Ok(SrhResultErased {
        srh,
        storm_u,
        storm_v,
    })
}

// ===========================================================================
// Helper: Affine Full-Level Hybrid Pressure Precomputation & Positivity Check
// ===========================================================================

fn finish_hybrid_full_pressures(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps_min: f64,
    ps_max: f64,
    caller: &str,
) -> Result<(Vec<f64>, Vec<f64>, usize, bool)> {
    let reversed = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;

    let mut af = vec![0.0_f64; nlev];
    let mut bf = vec![0.0_f64; nlev];
    for k in 0..nlev {
        af[k] = 0.5 * (ak[k] + ak[k + 1]);
        bf[k] = 0.5 * (bk[k] + bk[k + 1]);
        // Affine function `af[k] + bf[k] * ps` attains its extrema at `ps_min` / `ps_max`.
        let p_lo = af[k] + bf[k] * ps_min;
        let p_hi = af[k] + bf[k] * ps_max;
        if !p_lo.is_finite() || !p_hi.is_finite() || p_lo <= 0.0 || p_hi <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "{caller}: non-positive full-level pressure at level {k} (min={p_lo}, max={p_hi})"
            )));
        }
    }
    let n_pure_p = if reversed {
        0
    } else {
        bf.iter().take_while(|&&b| b == 0.0).count()
    };
    Ok((af, bf, n_pure_p, reversed))
}

/// Precompute full-level `(af, bf)` such that `presf[k] = af[k] + bf[k] * ps` matches
/// `gphpre_presf_col`, validate all surface pressures, hybrid coefficients, and strict
/// monotonicity across `[ps_min, ps_max]`, and return `(af, bf, n_pure_p, reversed)`.
fn prepare_hybrid_full_pressures(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    nlev: usize,
    caller: &str,
) -> Result<(Vec<f64>, Vec<f64>, usize, bool)> {
    let ab_nlev = validate_hybrid_ab(ak, bk, 1)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("{caller}: ak/bk half levels = {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let (ps_min, ps_max) = validate_surface_pressures(ps, ps.len())?;
    finish_hybrid_full_pressures(ak, bk, nlev, ps_min, ps_max, caller)
}

/// Tolerant variant of [`prepare_hybrid_full_pressures`] for hybrid CAPE/CIN: ignores masked
/// (`NaN`, non-finite, or `<= 0.0`) `surface_pressure` columns via
/// [`tolerant_surface_pressure_bounds`] while preserving strict `(ak, bk)` and monotonicity checks.
fn prepare_hybrid_full_pressures_tolerant(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    nlev: usize,
    caller: &str,
) -> Result<(Vec<f64>, Vec<f64>, usize, bool, bool)> {
    let ab_nlev = validate_hybrid_ab(ak, bk, 1)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("{caller}: ak/bk half levels = {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let ((ps_min, ps_max), has_invalid) = tolerant_surface_pressure_bounds(ps, ps.len())?;
    let (af, bf, n_pure_p, reversed) =
        finish_hybrid_full_pressures(ak, bk, nlev, ps_min, ps_max, caller)?;
    Ok((af, bf, n_pure_p, reversed, has_invalid))
}

// ===========================================================================
// 7. `FPSATURCAP` (`fullpos/fpsaturcap.F90`) — Saturation Humidity Capping
// ===========================================================================

/// Single-point verbatim OpenIFS CY49R1 `FPSATURCAP` (`fpsaturcap.F90:96-99`):
///
/// ```text
/// zqs = min(0.5, FOEEWM(T) / P)
/// zqs = zqs / (1.0 - RETV * zqs)
/// q_capped = max(0.0, min(zqs, q))
/// ```
///
/// Uses `YOETHF::R2ES = 611.21 * RD / RV` (`FOEEWM`), matching `fpsaturcap.F90` & `gprh.F90`.
#[inline]
pub fn fpsaturcap_point(temperature: f64, specific_humidity: f64, pressure: f64) -> f64 {
    fpsaturcap_point_with_tc(
        temperature,
        specific_humidity,
        pressure,
        fullpos_core::runtime_config::saturation_q_max(),
        &default_custom_thermo(),
    )
}

/// Single-point OpenIFS CY49R1 `FPSATURCAP` with custom [`ThermodynamicConstants`].
#[inline]
pub fn fpsaturcap_point_with_constants(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let q_max = fullpos_core::runtime_config::saturation_q_max();
    let thermo = resolve_fast_custom_thermo(constants)?;
    Ok(fpsaturcap_point_with_tc(
        temperature,
        specific_humidity,
        pressure,
        q_max,
        &thermo,
    ))
}

#[inline(always)]
fn fpsaturcap_point_with_tc(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    q_max: f64,
    thermo: &CustomThermo,
) -> f64 {
    if temperature.is_nan() || specific_humidity.is_nan() || pressure.is_nan() {
        return f64::NAN;
    }
    let es_over_p = foeewm_cy49r1_with_tc(temperature, *thermo) / pressure;
    if es_over_p.is_nan() {
        return f64::NAN;
    }
    let zqs_raw = es_over_p.min(q_max);
    let zqs = zqs_raw / (1.0 - thermo.retv() * zqs_raw);
    specific_humidity.min(zqs).max(0.0)
}

#[inline(always)]
fn fpsaturcap_point_inv_p(
    temperature: f64,
    specific_humidity: f64,
    inv_p: f64,
    q_max: f64,
    thermo: &CustomThermo,
) -> f64 {
    if temperature.is_nan() || specific_humidity.is_nan() || inv_p.is_nan() {
        return f64::NAN;
    }
    let es_over_p = foeewm_cy49r1_with_tc(temperature, *thermo) * inv_p;
    if es_over_p.is_nan() {
        return f64::NAN;
    }
    let zqs_raw = es_over_p.min(q_max);
    let zqs = zqs_raw / (1.0 - thermo.retv() * zqs_raw);
    specific_humidity.min(zqs).max(0.0)
}

struct SaturCapScratch {
    t: ColBuf,
    q: ColBuf,
    out: ColBuf,
}

#[derive(Clone, Copy)]
enum ResolvedCoordMode<'a> {
    Pres1D,
    Pres2D(&'a [f64]),
    Hybrid {
        ps: &'a [f64],
        af: &'a [f64],
        bf: &'a [f64],
        n_pure_p: usize,
    },
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn cap_saturation_humidity_tile(
    scratch: &mut SaturCapScratch,
    col_start: usize,
    mut out_chunk: FloatSliceOut<'_>,
    temperature: FloatSliceIn<'_>,
    specific_humidity: FloatSliceIn<'_>,
    coord: ResolvedCoordMode<'_>,
    inv_p_pre: &[f64],
    nlev: usize,
    q_max: f64,
    thermo: &CustomThermo,
) {
    let tile_cols = out_chunk.len() / nlev;
    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_col = temperature.read_col_into(base, nlev, &mut scratch.t);
        let q_col = specific_humidity.read_col_into(base, nlev, &mut scratch.q);
        {
            let dst = out_chunk.as_f64_out(local_j * nlev, nlev, &mut scratch.out);
            match coord {
                ResolvedCoordMode::Pres1D => {
                    for k in 0..nlev {
                        dst[k] =
                            fpsaturcap_point_inv_p(t_col[k], q_col[k], inv_p_pre[k], q_max, thermo);
                    }
                }
                ResolvedCoordMode::Pres2D(p) => {
                    let p_col = &p[base..base + nlev];
                    for k in 0..nlev {
                        dst[k] =
                            fpsaturcap_point_with_tc(t_col[k], q_col[k], p_col[k], q_max, thermo);
                    }
                }
                ResolvedCoordMode::Hybrid {
                    ps,
                    af,
                    bf,
                    n_pure_p,
                } => {
                    let ps_j = ps[j];
                    for k in 0..n_pure_p {
                        dst[k] =
                            fpsaturcap_point_inv_p(t_col[k], q_col[k], inv_p_pre[k], q_max, thermo);
                    }
                    for k in n_pure_p..nlev {
                        let p = af[k] + bf[k] * ps_j;
                        dst[k] = fpsaturcap_point_with_tc(t_col[k], q_col[k], p, q_max, thermo);
                    }
                }
            }
        }
        out_chunk.commit_f64_out(local_j * nlev, nlev, &scratch.out);
    }
}

/// Cap specific humidity `q` `(ncol, nlev)` to `[0, q_sat(T, P)]` via OpenIFS CY49R1 `FPSATURCAP`
/// (`fpsaturcap.F90`) on explicit 1D (`nlev`) or 2D (`ncol * nlev`) pressures \[Pa\].
///
/// Runs in cache-resident 256-column tiles with Rayon parallelism and native `f32`/`f64` support.
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
) -> Result<Vec<T>> {
    cap_saturation_humidity_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        ncol,
        nlev,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Cap specific humidity `q` on explicit pressures with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    cap_saturation_humidity_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        ncol,
        nlev,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Cap specific humidity `q` `(ncol, nlev)` directly on hybrid model levels `(ak, bk, ps)`
/// via OpenIFS CY49R1 `GPHPRE` + `FPSATURCAP` with zero full-3D pressure allocation.
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity_hybrid<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
) -> Result<Vec<T>> {
    cap_saturation_humidity_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Cap specific humidity `q` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    cap_saturation_humidity_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn cap_saturation_humidity_unified_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: FloatSliceIn<'_>,
    p_mode: PressureCoordMode<'_>,
    ncol: usize,
    nlev: usize,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    let caller = if matches!(p_mode, PressureCoordMode::Hybrid { .. }) {
        "cap_saturation_humidity_hybrid"
    } else {
        "cap_saturation_humidity"
    };
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires non-empty (ncol, nlev), got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total || specific_humidity.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and specific_humidity length {total} ({ncol}x{nlev})"),
            format!("({}, {})", temperature.len(), specific_humidity.len()),
        ));
    }
    validate_pressure_mode_dims(p_mode, ncol, nlev, caller, true)?;

    let (af, bf, n_pure_p, inv_p_pre): (Vec<f64>, Vec<f64>, usize, Vec<f64>) = match p_mode {
        PressureCoordMode::Pres1D(p) => (
            Vec::new(),
            Vec::new(),
            0,
            p.iter().map(|&v| 1.0 / v).collect(),
        ),
        PressureCoordMode::Pres2D(_) => (Vec::new(), Vec::new(), 0, Vec::new()),
        PressureCoordMode::Hybrid { ak, bk, ps } => {
            let (af, bf, n_pure_p, _) = prepare_hybrid_full_pressures(ak, bk, ps, nlev, caller)?;
            let inv_p_top = af[..n_pure_p].iter().map(|&p| 1.0 / p).collect();
            (af, bf, n_pure_p, inv_p_top)
        }
    };
    let coord = match p_mode {
        PressureCoordMode::Pres1D(_) => ResolvedCoordMode::Pres1D,
        PressureCoordMode::Pres2D(p) => ResolvedCoordMode::Pres2D(p),
        PressureCoordMode::Hybrid { ps, .. } => ResolvedCoordMode::Hybrid {
            ps,
            af: af.as_slice(),
            bf: bf.as_slice(),
            n_pure_p,
        },
    };

    let q_max = fullpos_core::runtime_config::saturation_q_max();
    let mut out = FloatVecOut::zeroed(total, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(total),
        tile_cols * nlev,
        tile_cols,
        || SaturCapScratch {
            t: ColBuf::for_slice(temperature, nlev),
            q: ColBuf::for_slice(specific_humidity, nlev),
            out: ColBuf::for_f64_out(nlev, is_f32),
        },
        |scratch, col_start, out_chunk| {
            cap_saturation_humidity_tile(
                scratch,
                col_start,
                out_chunk,
                temperature,
                specific_humidity,
                coord,
                &inv_p_pre,
                nlev,
                q_max,
                thermo,
            );
        },
    );
    Ok(out)
}

// ===========================================================================
// 8. `GPEPT` (`adiab/gpept.F90`) — Saturated Equivalent Potential Temperature
// ===========================================================================

/// Single-point verbatim OpenIFS CY49R1 `GPEPT` (`gpept.F90:93-105`):
///
/// ```text
/// zdelta = MAX(0, SIGN(1, RTT - T)) if lneige else 0
/// zqs    = FOQS(FOEW(T, zdelta) / P)
/// zlh    = FOLH(T, zdelta)
/// zcps   = RCPD * (1 - zqs) + RCPV * zqs
/// theta_e = theta * EXP(zlh * zqs / (zcps * T))
/// ```
///
/// When `theta` is `None`, computes dry potential temperature `T * (RATM / P)^RKAPPA`.
#[inline]
pub fn gpept_point(temperature: f64, pressure: f64, theta: Option<f64>, lneige: bool) -> f64 {
    gpept_point_with_tc(
        temperature,
        pressure,
        theta,
        lneige,
        &default_custom_thermo(),
    )
}

/// Single-point OpenIFS CY49R1 `GPEPT` with custom [`ThermodynamicConstants`].
#[inline]
pub fn gpept_point_with_constants(
    temperature: f64,
    pressure: f64,
    theta: Option<f64>,
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    Ok(gpept_point_with_tc(
        temperature,
        pressure,
        theta,
        lneige,
        &thermo,
    ))
}

#[inline(always)]
fn gpept_point_with_tc(
    temperature: f64,
    pressure: f64,
    theta: Option<f64>,
    lneige: bool,
    thermo: &CustomThermo,
) -> f64 {
    let zdelta = if lneige {
        fortran_step(thermo.t_ref() - temperature)
    } else {
        0.0
    };
    let zqs = foqs_with_tc(
        fast_foew_f64_with_tc(temperature, zdelta, thermo) / pressure,
        *thermo,
    );
    let zlh = thermo.folh(temperature, zdelta);
    let zcps = thermo.cp_dry() * (1.0 - zqs) + thermo.cp_vapor() * zqs;
    let pteta = theta.unwrap_or_else(|| temperature * (RATM / pressure).powf(thermo.rkappa()));
    pteta * fast_exp_f64(zlh * zqs / (zcps * temperature))
}

#[inline(always)]
fn gpept_eval_with_theta<const INV_P: bool>(
    t: f64,
    p_or_inv_p: f64,
    theta_val: f64,
    lneige: bool,
    thermo: &CustomThermo,
) -> f64 {
    let d = if lneige {
        fortran_step(thermo.t_ref() - t)
    } else {
        0.0
    };
    let ew = fast_foew_f64_with_tc(t, d, thermo);
    let pesp = if INV_P {
        ew * p_or_inv_p
    } else {
        ew / p_or_inv_p
    };
    let zqs = foqs_with_tc(pesp, *thermo);
    let zlh = thermo.folh(t, d);
    let zcps = thermo.cp_dry() * (1.0 - zqs) + thermo.cp_vapor() * zqs;
    theta_val * fast_exp_f64(zlh * zqs / (zcps * t))
}

#[inline(always)]
fn gpept_eval_fused(
    t: f64,
    p: f64,
    lneige: bool,
    rkappa: f64,
    ln_ratm: f64,
    thermo: &CustomThermo,
) -> f64 {
    let d = if lneige {
        fortran_step(thermo.t_ref() - t)
    } else {
        0.0
    };
    let zqs = foqs_with_tc(fast_foew_f64_with_tc(t, d, thermo) / p, *thermo);
    let zlh = thermo.folh(t, d);
    let zcps = thermo.cp_dry() * (1.0 - zqs) + thermo.cp_vapor() * zqs;
    // Fuse Exner `(RATM / p)^RKAPPA * exp(...)` into a single `fast_exp_f64`
    let expo = rkappa * (ln_ratm - fast_ln_f64(p)) + zlh * zqs / (zcps * t);
    t * fast_exp_f64(expo)
}

struct GpeptScratch {
    t: ColBuf,
    th: ColBuf,
    out: ColBuf,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gpept_tile(
    scratch: &mut GpeptScratch,
    col_start: usize,
    mut out_chunk: FloatSliceOut<'_>,
    temperature: FloatSliceIn<'_>,
    coord: ResolvedCoordMode<'_>,
    theta: Option<FloatSliceIn<'_>>,
    inv_p_pre: &[f64],
    exner_inv_pre: &[f64],
    nlev: usize,
    lneige: bool,
    ln_ratm: f64,
    thermo: &CustomThermo,
) {
    let tile_cols = out_chunk.len() / nlev;
    let rkappa = thermo.rkappa();
    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_col = temperature.read_col_into(base, nlev, &mut scratch.t);
        let th_col = theta.map(|th| th.read_col_into(base, nlev, &mut scratch.th));
        {
            let dst = out_chunk.as_f64_out(local_j * nlev, nlev, &mut scratch.out);
            match (coord, th_col) {
                (ResolvedCoordMode::Pres1D, Some(th_c)) => {
                    for k in 0..nlev {
                        dst[k] = gpept_eval_with_theta::<true>(
                            t_col[k],
                            inv_p_pre[k],
                            th_c[k],
                            lneige,
                            thermo,
                        );
                    }
                }
                (ResolvedCoordMode::Pres1D, None) => {
                    for k in 0..nlev {
                        let t = t_col[k];
                        dst[k] = gpept_eval_with_theta::<true>(
                            t,
                            inv_p_pre[k],
                            t * exner_inv_pre[k],
                            lneige,
                            thermo,
                        );
                    }
                }
                (ResolvedCoordMode::Pres2D(p), Some(th_c)) => {
                    let p_col = &p[base..base + nlev];
                    for k in 0..nlev {
                        dst[k] = gpept_eval_with_theta::<false>(
                            t_col[k], p_col[k], th_c[k], lneige, thermo,
                        );
                    }
                }
                (ResolvedCoordMode::Pres2D(p), None) => {
                    let p_col = &p[base..base + nlev];
                    for k in 0..nlev {
                        dst[k] =
                            gpept_eval_fused(t_col[k], p_col[k], lneige, rkappa, ln_ratm, thermo);
                    }
                }
                (
                    ResolvedCoordMode::Hybrid {
                        ps,
                        af,
                        bf,
                        n_pure_p,
                    },
                    Some(th_c),
                ) => {
                    let ps_j = ps[j];
                    for k in 0..n_pure_p {
                        dst[k] = gpept_eval_with_theta::<true>(
                            t_col[k],
                            inv_p_pre[k],
                            th_c[k],
                            lneige,
                            thermo,
                        );
                    }
                    for k in n_pure_p..nlev {
                        let p = af[k] + bf[k] * ps_j;
                        dst[k] =
                            gpept_eval_with_theta::<false>(t_col[k], p, th_c[k], lneige, thermo);
                    }
                }
                (
                    ResolvedCoordMode::Hybrid {
                        ps,
                        af,
                        bf,
                        n_pure_p,
                    },
                    None,
                ) => {
                    let ps_j = ps[j];
                    for k in 0..n_pure_p {
                        let t = t_col[k];
                        dst[k] = gpept_eval_with_theta::<true>(
                            t,
                            inv_p_pre[k],
                            t * exner_inv_pre[k],
                            lneige,
                            thermo,
                        );
                    }
                    for k in n_pure_p..nlev {
                        let p = af[k] + bf[k] * ps_j;
                        dst[k] = gpept_eval_fused(t_col[k], p, lneige, rkappa, ln_ratm, thermo);
                    }
                }
            }
        }
        out_chunk.commit_f64_out(local_j * nlev, nlev, &scratch.out);
    }
}

/// Batched OpenIFS CY49R1 `GPEPT` (`gpept.F90`): saturated equivalent potential temperature
/// `theta_e` \[K\] `(ncol, nlev)` on explicit 1D (`nlev`) or 2D (`ncol * nlev`) pressures \[Pa\].
///
/// - When `theta` is `Some`, multiplies the supplied potential temperature (dry or moist) verbatim.
/// - When `theta` is `None`, computes dry `theta = T * (RATM / P)^RKAPPA` on the fly (precomputing
///   `(RATM / P)^RKAPPA` once for 1D pressure and fusing Exner into a single `exp` for 2D pressure).
#[allow(clippy::too_many_arguments)]
pub fn gpept<T: FullposFloat>(
    temperature: &[T],
    pressure: &[f64],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
) -> Result<Vec<T>> {
    gpept_unified_impl(
        FloatSliceIn::from_slice(temperature),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        theta.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `GPEPT` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gpept_with_constants<T: FullposFloat>(
    temperature: &[T],
    pressure: &[f64],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    gpept_unified_impl(
        FloatSliceIn::from_slice(temperature),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        theta.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `GPEPT` (`gpept.F90`) directly on hybrid model levels `(ak, bk, ps)`
/// with zero full-3D pressure allocation.
#[allow(clippy::too_many_arguments)]
pub fn gpept_hybrid<T: FullposFloat>(
    temperature: &[T],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
) -> Result<Vec<T>> {
    gpept_unified_impl(
        FloatSliceIn::from_slice(temperature),
        PressureCoordMode::Hybrid { ak, bk, ps },
        theta.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `GPEPT` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gpept_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    gpept_unified_impl(
        FloatSliceIn::from_slice(temperature),
        PressureCoordMode::Hybrid { ak, bk, ps },
        theta.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gpept_unified_impl(
    temperature: FloatSliceIn<'_>,
    p_mode: PressureCoordMode<'_>,
    theta: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    lneige: bool,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    let caller = if matches!(p_mode, PressureCoordMode::Hybrid { .. }) {
        "gpept_hybrid"
    } else {
        "gpept"
    };
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires non-empty (ncol, nlev), got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total} ({ncol}x{nlev})"),
            temperature.len().to_string(),
        ));
    }
    if let Some(th) = theta {
        if th.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("theta length {total} ({ncol}x{nlev})"),
                th.len().to_string(),
            ));
        }
    }
    validate_pressure_mode_dims(p_mode, ncol, nlev, caller, true)?;

    let (af, bf, n_pure_p, inv_p_pre, exner_inv_pre): (
        Vec<f64>,
        Vec<f64>,
        usize,
        Vec<f64>,
        Vec<f64>,
    ) = match p_mode {
        PressureCoordMode::Pres1D(p) => {
            let inv_p = p.iter().map(|&v| 1.0 / v).collect();
            let exner = if theta.is_none() {
                p.iter()
                    .map(|&v| (RATM / v).powf(thermo.rkappa()))
                    .collect()
            } else {
                Vec::new()
            };
            (Vec::new(), Vec::new(), 0, inv_p, exner)
        }
        PressureCoordMode::Pres2D(_) => (Vec::new(), Vec::new(), 0, Vec::new(), Vec::new()),
        PressureCoordMode::Hybrid { ak, bk, ps } => {
            let (af, bf, n_pure_p, _) = prepare_hybrid_full_pressures(ak, bk, ps, nlev, caller)?;
            let inv_p_top = af[..n_pure_p].iter().map(|&p| 1.0 / p).collect();
            let exner_inv_top = if theta.is_none() {
                af[..n_pure_p]
                    .iter()
                    .map(|&p| (RATM / p).powf(thermo.rkappa()))
                    .collect()
            } else {
                Vec::new()
            };
            (af, bf, n_pure_p, inv_p_top, exner_inv_top)
        }
    };
    let coord = match p_mode {
        PressureCoordMode::Pres1D(_) => ResolvedCoordMode::Pres1D,
        PressureCoordMode::Pres2D(p) => ResolvedCoordMode::Pres2D(p),
        PressureCoordMode::Hybrid { ps, .. } => ResolvedCoordMode::Hybrid {
            ps,
            af: af.as_slice(),
            bf: bf.as_slice(),
            n_pure_p,
        },
    };
    let ln_ratm = RATM.ln();

    let mut out = FloatVecOut::zeroed(total, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(total),
        tile_cols * nlev,
        tile_cols,
        || GpeptScratch {
            t: ColBuf::for_slice(temperature, nlev),
            th: ColBuf::for_opt_slice(theta, nlev),
            out: ColBuf::for_f64_out(nlev, is_f32),
        },
        |scratch, col_start, out_chunk| {
            gpept_tile(
                scratch,
                col_start,
                out_chunk,
                temperature,
                coord,
                theta,
                &inv_p_pre,
                &exner_inv_pre,
                nlev,
                lneige,
                ln_ratm,
                thermo,
            );
        },
    );
    Ok(out)
}

// ===========================================================================
// 9. `GPIET` (`adiab/gpiet.F90`) — Isobaric Equivalent Potential Temperature
// ===========================================================================

/// Single-point verbatim OpenIFS CY49R1 `GPIET` (`gpiet.F90:93-109`):
///
/// ```text
/// zdelta = MAX(0, SIGN(1, RTT - T)) if lneige else 0
/// zlh    = FOLH(T, zdelta)
/// theta_e = (T + zlh * q / cp) * (P / RATM)^(-RD / RCPD)
/// ```
///
/// When `cp` is `None`, computes moist specific heat `cp = RCPD + (RCPV - RCPD) * q` via `GPRCP`.
#[inline]
pub fn gpiet_point(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    cp: Option<f64>,
    lneige: bool,
) -> f64 {
    gpiet_point_with_tc(
        temperature,
        specific_humidity,
        pressure,
        cp,
        lneige,
        &default_custom_thermo(),
    )
}

/// Single-point OpenIFS CY49R1 `GPIET` with custom [`ThermodynamicConstants`].
#[inline]
pub fn gpiet_point_with_constants(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    cp: Option<f64>,
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    Ok(gpiet_point_with_tc(
        temperature,
        specific_humidity,
        pressure,
        cp,
        lneige,
        &thermo,
    ))
}

#[inline(always)]
fn gpiet_point_with_tc(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    cp: Option<f64>,
    lneige: bool,
    thermo: &CustomThermo,
) -> f64 {
    let zdelta = if lneige {
        fortran_step(thermo.t_ref() - temperature)
    } else {
        0.0
    };
    let zlh = thermo.folh(temperature, zdelta);
    let cp_val = cp.unwrap_or_else(|| gprcp_point_with(specific_humidity, *thermo).1);
    (temperature + zlh * specific_humidity / cp_val) * (pressure / RATM).powf(-thermo.rkappa())
}

#[inline(always)]
fn gpiet_eval_level(
    t: f64,
    q: f64,
    cp_opt: Option<f64>,
    exner: f64,
    lneige: bool,
    thermo: &CustomThermo,
) -> f64 {
    let d = if lneige {
        fortran_step(thermo.t_ref() - t)
    } else {
        0.0
    };
    let zlh = thermo.folh(t, d);
    let cp_v = cp_opt.unwrap_or_else(|| gprcp_point_with(q, *thermo).1);
    (t + zlh * q / cp_v) * exner
}

struct GpietScratch {
    t: ColBuf,
    q: ColBuf,
    cp: ColBuf,
    out: ColBuf,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gpiet_tile(
    scratch: &mut GpietScratch,
    col_start: usize,
    mut out_chunk: FloatSliceOut<'_>,
    temperature: FloatSliceIn<'_>,
    specific_humidity: FloatSliceIn<'_>,
    coord: ResolvedCoordMode<'_>,
    cp: Option<FloatSliceIn<'_>>,
    exner_inv_pre: &[f64],
    nlev: usize,
    lneige: bool,
    rkappa: f64,
    ln_ratm: f64,
    thermo: &CustomThermo,
) {
    let tile_cols = out_chunk.len() / nlev;
    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_col = temperature.read_col_into(base, nlev, &mut scratch.t);
        let q_col = specific_humidity.read_col_into(base, nlev, &mut scratch.q);
        let cp_col = cp.map(|c| c.read_col_into(base, nlev, &mut scratch.cp));
        {
            let dst = out_chunk.as_f64_out(local_j * nlev, nlev, &mut scratch.out);
            match coord {
                ResolvedCoordMode::Pres1D => {
                    for k in 0..nlev {
                        dst[k] = gpiet_eval_level(
                            t_col[k],
                            q_col[k],
                            cp_col.map(|c| c[k]),
                            exner_inv_pre[k],
                            lneige,
                            thermo,
                        );
                    }
                }
                ResolvedCoordMode::Pres2D(p) => {
                    let p_col = &p[base..base + nlev];
                    for k in 0..nlev {
                        let exner = fast_exp_f64(rkappa * (ln_ratm - fast_ln_f64(p_col[k])));
                        dst[k] = gpiet_eval_level(
                            t_col[k],
                            q_col[k],
                            cp_col.map(|c| c[k]),
                            exner,
                            lneige,
                            thermo,
                        );
                    }
                }
                ResolvedCoordMode::Hybrid {
                    ps,
                    af,
                    bf,
                    n_pure_p,
                } => {
                    let ps_j = ps[j];
                    for k in 0..n_pure_p {
                        dst[k] = gpiet_eval_level(
                            t_col[k],
                            q_col[k],
                            cp_col.map(|c| c[k]),
                            exner_inv_pre[k],
                            lneige,
                            thermo,
                        );
                    }
                    for k in n_pure_p..nlev {
                        let p = af[k] + bf[k] * ps_j;
                        let exner = fast_exp_f64(rkappa * (ln_ratm - fast_ln_f64(p)));
                        dst[k] = gpiet_eval_level(
                            t_col[k],
                            q_col[k],
                            cp_col.map(|c| c[k]),
                            exner,
                            lneige,
                            thermo,
                        );
                    }
                }
            }
        }
        out_chunk.commit_f64_out(local_j * nlev, nlev, &scratch.out);
    }
}

/// Batched OpenIFS CY49R1 `GPIET` (`gpiet.F90`): isobaric equivalent potential temperature
/// `theta_e` \[K\] `(ncol, nlev)` on explicit 1D (`nlev`) or 2D (`ncol * nlev`) pressures \[Pa\].
#[allow(clippy::too_many_arguments)]
pub fn gpiet<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
) -> Result<Vec<T>> {
    gpiet_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        cp.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `GPIET` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gpiet_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    gpiet_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::from_flag(pressure, pressure_is_1d),
        cp.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `GPIET` (`gpiet.F90`) directly on hybrid model levels `(ak, bk, ps)`
/// with zero full-3D pressure allocation.
#[allow(clippy::too_many_arguments)]
pub fn gpiet_hybrid<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
) -> Result<Vec<T>> {
    gpiet_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::Hybrid { ak, bk, ps },
        cp.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Batched OpenIFS CY49R1 `GPIET` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gpiet_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    gpiet_unified_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        PressureCoordMode::Hybrid { ak, bk, ps },
        cp.map(FloatSliceIn::from_slice),
        ncol,
        nlev,
        lneige,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gpiet_unified_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: FloatSliceIn<'_>,
    p_mode: PressureCoordMode<'_>,
    cp: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    lneige: bool,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    let caller = if matches!(p_mode, PressureCoordMode::Hybrid { .. }) {
        "gpiet_hybrid"
    } else {
        "gpiet"
    };
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires non-empty (ncol, nlev), got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total || specific_humidity.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and specific_humidity length {total} ({ncol}x{nlev})"),
            format!("({}, {})", temperature.len(), specific_humidity.len()),
        ));
    }
    if let Some(cp_arr) = cp {
        if cp_arr.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("cp length {total} ({ncol}x{nlev})"),
                cp_arr.len().to_string(),
            ));
        }
    }
    validate_pressure_mode_dims(p_mode, ncol, nlev, caller, true)?;

    let rkappa = thermo.rkappa();
    let (af, bf, n_pure_p, exner_inv_pre): (Vec<f64>, Vec<f64>, usize, Vec<f64>) = match p_mode {
        PressureCoordMode::Pres1D(p) => (
            Vec::new(),
            Vec::new(),
            0,
            p.iter().map(|&v| (v / RATM).powf(-rkappa)).collect(),
        ),
        PressureCoordMode::Pres2D(_) => (Vec::new(), Vec::new(), 0, Vec::new()),
        PressureCoordMode::Hybrid { ak, bk, ps } => {
            let (af, bf, n_pure_p, _) = prepare_hybrid_full_pressures(ak, bk, ps, nlev, caller)?;
            let exner_inv_top = af[..n_pure_p]
                .iter()
                .map(|&p| (p / RATM).powf(-rkappa))
                .collect();
            (af, bf, n_pure_p, exner_inv_top)
        }
    };
    let coord = match p_mode {
        PressureCoordMode::Pres1D(_) => ResolvedCoordMode::Pres1D,
        PressureCoordMode::Pres2D(p) => ResolvedCoordMode::Pres2D(p),
        PressureCoordMode::Hybrid { ps, .. } => ResolvedCoordMode::Hybrid {
            ps,
            af: af.as_slice(),
            bf: bf.as_slice(),
            n_pure_p,
        },
    };
    let ln_ratm = RATM.ln();

    let mut out = FloatVecOut::zeroed(total, is_f32);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    dispatch_out_tiles(
        &mut out,
        should_parallelize(total),
        tile_cols * nlev,
        tile_cols,
        || GpietScratch {
            t: ColBuf::for_slice(temperature, nlev),
            q: ColBuf::for_slice(specific_humidity, nlev),
            cp: ColBuf::for_opt_slice(cp, nlev),
            out: ColBuf::for_f64_out(nlev, is_f32),
        },
        |scratch, col_start, out_chunk| {
            gpiet_tile(
                scratch,
                col_start,
                out_chunk,
                temperature,
                specific_humidity,
                coord,
                cp,
                &exner_inv_pre,
                nlev,
                lneige,
                rkappa,
                ln_ratm,
                thermo,
            );
        },
    );
    Ok(out)
}

// ===========================================================================
// 10. `CTVTOT` (`adiab/ctvtot.F90`) — Virtual Temperature <-> Temperature
// ===========================================================================

/// Single-point verbatim OpenIFS CY49R1 `CTVTOT` (`ctvtot.F90:99-105`) and its exact inverse:
///
/// - `to_virtual == false`: `T = RD * Tv / (RD + (RV - RD) * q)` (`Tv -> T`, verbatim `CTVTOT`)
/// - `to_virtual == true`:  `Tv = T * (1 + ((RV - RD) / RD) * q)` (`T -> Tv`, exact `q = 0` identity)
#[inline]
pub fn ctvtot_point(temperature: f64, specific_humidity: f64, to_virtual: bool) -> f64 {
    ctvtot_point_with_tc(
        temperature,
        specific_humidity,
        to_virtual,
        &default_custom_thermo(),
    )
}

/// Single-point `CTVTOT` with custom [`ThermodynamicConstants`].
#[inline]
pub fn ctvtot_point_with_constants(
    temperature: f64,
    specific_humidity: f64,
    to_virtual: bool,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    Ok(ctvtot_point_with_tc(
        temperature,
        specific_humidity,
        to_virtual,
        &thermo,
    ))
}

#[inline(always)]
fn ctvtot_point_with_tc(
    temperature: f64,
    specific_humidity: f64,
    to_virtual: bool,
    thermo: &CustomThermo,
) -> f64 {
    if to_virtual {
        thermo.ctv_to_virtual(temperature, specific_humidity)
    } else {
        thermo.ctv_to_dry(temperature, specific_humidity)
    }
}

struct CtvtotScratch {
    t: ColBuf,
    q: ColBuf,
    out: ColBuf,
}

#[inline(never)]
fn ctvtot_tile(
    scratch: &mut CtvtotScratch,
    start: usize,
    mut out_chunk: FloatSliceOut<'_>,
    temperature: FloatSliceIn<'_>,
    specific_humidity: FloatSliceIn<'_>,
    to_virtual: bool,
    thermo: &CustomThermo,
) {
    const SUB_CHUNK: usize = 256;
    let total = out_chunk.len();
    let mut offset = 0;
    while offset < total {
        let len = (total - offset).min(SUB_CHUNK);
        let t_sub = temperature.read_col_into(start + offset, len, &mut scratch.t);
        let q_sub = specific_humidity.read_col_into(start + offset, len, &mut scratch.q);
        {
            let dst = out_chunk.as_f64_out(offset, len, &mut scratch.out);
            if to_virtual {
                for i in 0..len {
                    dst[i] = thermo.ctv_to_virtual(t_sub[i], q_sub[i]);
                }
            } else {
                for i in 0..len {
                    dst[i] = thermo.ctv_to_dry(t_sub[i], q_sub[i]);
                }
            }
        }
        out_chunk.commit_f64_out(offset, len, &scratch.out);
        offset += len;
    }
}

/// Elementwise OpenIFS CY49R1 `CTVTOT` (`ctvtot.F90`) virtual temperature <-> temperature
/// conversion (`to_virtual = false` converts `Tv -> T`; `true` converts `T -> Tv`).
///
/// Works on any flattened N-D array with cache-chunked Rayon parallelism and native `f32`/`f64`.
pub fn ctvtot<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    to_virtual: bool,
) -> Result<Vec<T>> {
    ctvtot_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        to_virtual,
        &default_custom_thermo(),
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

/// Elementwise OpenIFS CY49R1 `CTVTOT` with custom [`ThermodynamicConstants`].
pub fn ctvtot_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    to_virtual: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = resolve_fast_custom_thermo(constants)?;
    ctvtot_impl(
        FloatSliceIn::from_slice(temperature),
        FloatSliceIn::from_slice(specific_humidity),
        to_virtual,
        &thermo,
        is_f32_type::<T>(),
    )
    .and_then(FloatVecOut::into_vec)
}

#[inline(never)]
fn ctvtot_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: FloatSliceIn<'_>,
    to_virtual: bool,
    thermo: &CustomThermo,
    is_f32: bool,
) -> Result<FloatVecOut> {
    let n = temperature.len();
    if n == 0 {
        return Err(FullposError::InvalidArgument(
            "ctvtot requires non-empty input arrays".to_string(),
        ));
    }
    if specific_humidity.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("specific_humidity length {n}"),
            specific_humidity.len().to_string(),
        ));
    }

    const CTVTOT_CHUNK: usize = 4096;
    const SUB_CHUNK: usize = 256;
    let mut out = FloatVecOut::zeroed(n, is_f32);
    dispatch_out_tiles(
        &mut out,
        should_parallelize(n),
        CTVTOT_CHUNK,
        CTVTOT_CHUNK,
        || CtvtotScratch {
            t: ColBuf::for_slice(temperature, SUB_CHUNK),
            q: ColBuf::for_slice(specific_humidity, SUB_CHUNK),
            out: ColBuf::for_f64_out(SUB_CHUNK, is_f32),
        },
        |scratch, start, out_chunk| {
            ctvtot_tile(
                scratch,
                start,
                out_chunk,
                temperature,
                specific_humidity,
                to_virtual,
                thermo,
            );
        },
    );
    Ok(out)
}

#[cfg(test)]
mod tier1_parity_tests {
    use super::*;
    use crate::constants::default_custom_thermo;
    use fullpos_core::constants::{RCPD, RCPV, RCW, RD, RETV, RG, RGAMD, RGAMW, RKAPPA, RTT, RV};

    /// Unoptimized naive `PPTHPW` matching `ppthpw.F90` with direct `foew(...).ln()` calls.
    fn ppthpw_naive_ref(
        p: f64,
        t: f64,
        qv: f64,
        ql: f64,
        qi: f64,
        lneige: bool,
        nbiter: usize,
    ) -> f64 {
        let zrdsv = RD / RV;
        let lhw_tt = folh(RTT, 0.0);
        let lhi_tt = folh(RTT, 1.0);
        let zlsttw = lhw_tt / RTT + RCW * RV / (lhw_tt / RTT);
        let zlstti = lhi_tt / RTT + RCS * RV / (lhi_tt / RTT);
        let zlhzw = folh(0.0, 0.0);
        let zlhzi = folh(0.0, 1.0);
        let zknw = RESTT * lhw_tt / (RV * RTT);
        let zkni = RESTT * lhi_tt / (RV * RTT);
        let zkdw = RKAPPA * RESTT * (lhw_tt / (RV * RTT)).powi(2);
        let zkdi = RKAPPA * RESTT * (lhi_tt / (RV * RTT)).powi(2);
        let zcplntt = RCPD * RTT.ln();

        let mut zdelta = if lneige { fortran_step(RTT - t) } else { 0.0 };
        let zql = ql.max(0.0);
        let zqi = qi.max(0.0);
        let ztin = t.clamp(155.0, 355.0);
        let zprs = p.max(10.0);
        let zqvsat = foqs(foew(ztin, zdelta) / zprs);
        let zqv = qv.max(0.001 * zqvsat);
        let denom = (1.0 - zqv - zql - zqi).max(1.0e-12);
        let zrv = zqv / denom;
        let zrl = zql / denom;
        let zri = zqi / denom;
        let zrt = zrv + zrl + zri;
        let zcpt = RCPD + RCPV * zrt;
        let zrrt = RD + RV * zrt;
        let ze = (zrv * zprs) / (zrv + zrdsv);
        let zs1 = zcpt * ztin.ln()
            - RD * (zprs - ze).max(1.0e-30).ln()
            - RV * zrt * ze.max(1.0e-30).ln()
            - (folh(ztin, 0.0) * zrl + folh(ztin, 1.0) * zri) / ztin;
        let zcons1 = zs1 + RD * (zrdsv / zrt).ln();
        let mut ztiter = ztin;
        for _ in 0..nbiter {
            zdelta = if lneige {
                fortran_step(RTT - ztiter)
            } else {
                0.0
            };
            let zew = foew(ztiter, zdelta);
            let zdlew = fodlew(ztiter, zdelta);
            let zf = zcons1 + zrrt * zew.ln() - zcpt * ztiter.ln();
            let zdf = zrrt * zdlew - zcpt / ztiter;
            ztiter -= zf / zdf;
        }
        zdelta = if lneige {
            fortran_step(RTT - ztiter)
        } else {
            0.0
        };
        let mut zdel = zdelta;
        let zew = foew(ztiter, zdelta);
        let zlstt = zlsttw + zdelta * (zlstti - zlsttw);
        let zcws = RCW + zdelta * (RCS - RCW);
        let lh_t = folh(ztiter, zdelta);
        let zlstc = lh_t / ztiter + zcws * RV / (lh_t / ztiter);
        let zfunct = zrdsv * RESTT * zlstt;
        let mut zs2 = zs1 + zrt * (zlstc + RV * zew.ln() - RCPV * ztiter.ln());
        let zcons2 = zs2 - zcplntt;
        let zkappa = RKAPPA * (1.0 + zrt * lh_t / (RD * ztiter))
            / (1.0 + RKAPPA * zrt * lh_t * lh_t / (RD * RV * ztiter * ztiter));
        let mut zpiter =
            ((zrdsv * zew / zrt) * (RTT / ztiter).powf(1.0 / zkappa) - RESTT).max(10.0);
        for _ in 0..(nbiter + 1) {
            let zf = zcons2 + RD * zpiter.ln() - zfunct / zpiter;
            let zdf = (RD * zpiter + zfunct) / (zpiter * zpiter);
            zpiter -= zf / zdf;
        }
        zpiter += RESTT;
        zdelta = if lneige {
            fortran_step(zpiter - RATM)
        } else {
            0.0
        };
        let zdlstt = (zdelta - zdel) * (zlstti - zlsttw);
        zdel = zdelta;
        zs2 += zdlstt * zrdsv * RESTT / (zpiter - RESTT);
        let zkappa2 = RKAPPA * (1.0 + (zknw + zdelta * (zkni - zknw)) / zpiter)
            / (1.0 + (zkdw + zdelta * (zkdi - zkdw)) / zpiter);
        ztiter = RTT * (RATM / zpiter).powf(zkappa2);
        for _ in 0..nbiter {
            let zew2 = foew(ztiter, zdel);
            let zcws2 = RCW + zdel * (RCS - RCW);
            let zlhz = zlhzw + zdel * (zlhzi - zlhzw);
            let zlh = folh(ztiter, zdel);
            let zlstc2 = zlh / ztiter + zcws2 * RV / (zlh / ztiter);
            let zrs = zrdsv * zew2 / (RATM - zew2);
            let zf = zs2 - RCPD * ztiter.ln() + RD * (RATM - zew2).ln() - zrs * zlstc2;
            let zdf = -RCPD / ztiter
                - zrs
                    * ((RATM / (RATM - zew2)) * zlstc2 * zlh / (RV * ztiter * ztiter)
                        + zcws2 * RV * zlhz / (zlh * zlh)
                        + (RCPV - zcws2) / ztiter);
            ztiter -= zf / zdf;
        }
        ztiter
    }

    /// Unoptimized verbatim `FPCINCAPE` without supersaturation guard or hoisted env arrays.
    fn fpcincape_naive_ref(
        pt: &[f64],
        prp: &[f64],
        pqv: &[f64],
        klevst: i32,
        cfg: &CapeConfig,
    ) -> (f64, f64, i32, i32, i32) {
        let klev = pt.len();
        let ntcvim = cfg.ntcvim.clamp(1, klev);
        let (zmint, zmaxt, zminderi, zminq) = (150.0, 400.0, 1000.0, 1.0e-7);
        let zmaxq = 1.0 - zminq;
        let mut ztin = vec![0.0; klev];
        let mut zqvin = vec![0.0; klev];
        let mut zqsenv = vec![0.0; klev];
        let mut zbin = vec![0.0; klev];
        for k in 0..klev {
            ztin[k] = pt[k].clamp(zmint, zmaxt);
            zqvin[k] = pqv[k].clamp(zminq, zmaxq);
            zqsenv[k] = foqs(foew(ztin[k], fortran_step(RTT - ztin[k])) / prp[k]);
        }
        let mut zqscl =
            foqs(foew(ztin[ntcvim - 1], fortran_step(RTT - ztin[ntcvim - 1])) / prp[ntcvim - 1]);
        let ilevst = (klevst.unsigned_abs() as usize).clamp(1, klev);
        let mut zt = ztin[ilevst - 1];
        let mut zqv = zqvin[ilevst - 1];
        if klevst < 0 {
            let (mut mt, mut mq, mut d) = (0.0, 0.0, 0.0);
            let p_st = prp[ilevst - 1];
            for jlev in (ntcvim + 1..=klev).rev() {
                let k = jlev - 1;
                let b = fortran_step(cfg.pmldep + prp[k] - p_st) * fortran_step(p_st - prp[k]);
                zbin[k] = b;
                mt += b * ztin[k] * (RATM / prp[k]).powf(RD / RCPD);
                mq += b * zqvin[k];
                d += b;
            }
            let denom = d.max(1.0);
            zt = (mt / denom) * (RATM / p_st).powf(-RD / RCPD);
            zqv = mq / denom;
        }
        let (mut pcape, mut pcin) = (0.0, 0.0);
        let (mut klcl, mut kfcl, mut klnb) = (-1, -1, -1);
        let mut iprev = 999_999_i32;
        for jlev in (ntcvim + 1..=ilevst).rev() {
            let k = jlev - 1;
            zt = zt.clamp(zmint, zmaxt);
            zqv = zqv.clamp(zminq, zmaxq);
            let zqs = foqs(foew(zt, fortran_step(RTT - zt)) / prp[k]);
            let zdelta = fortran_step(zqv - zqs);
            let zdlog = if jlev < ilevst {
                (prp[k + 1] / prp[k]).ln()
            } else {
                0.0
            };
            let mut ztrs = zt;
            let zdelarg0 = fortran_step(RTT - zt);
            let zl0 = folh(zt, zdelarg0);
            let zderl0 = -RV * (RGAMW + zdelarg0 * RGAMD);
            let mut zqvrs = zqv;
            for _ in 0..cfg.ncapeiter {
                let d_rs = fortran_step(RTT - ztrs);
                let zzfoew = foew(ztrs, d_rs);
                let pesp = zzfoew / prp[k];
                zqvrs = foqs(pesp);
                let zcp = RCPD * (1.0 - zqvrs) + RCPV * zqvrs;
                let zfderqs = fodqs(zqvrs, pesp, fodlew(ztrs, d_rs));
                let zf = zcp * (ztrs - zt) + zl0 * (zqvrs - zqv);
                let zderi =
                    zcp + ((RCPV - RCPD) * (ztrs - zt) + zl0) * zfderqs + zderl0 * (zqvrs - zqv);
                ztrs = (ztrs - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }
            zt = zdelta * ztrs + (1.0 - zdelta) * zt;
            zqv = zdelta * zqvrs + (1.0 - zdelta) * zqv;
            let ztv1 = zt * (1.0 + RETV * zqv);
            let ztv2 = ztin[k] * (1.0 + RETV * zqvin[k]);
            let zbuoy = RG * (ztv1 / ztv2 - 1.0);
            let zrt = (zbuoy / RG) * (RD + (RV - RD) * zqvin[k]) * ztin[k] * zdlog;
            pcape += zrt.max(0.0) * fortran_step(zdelta - 0.5);
            if pcape < cfg.gcapemin {
                pcin += zrt.min(0.0);
            }
            let ji = jlev as i32;
            if zdelta > 0.5 && klcl == -1 {
                klcl = ji;
                zqscl = foqs(foew(ztin[k], fortran_step(RTT - ztin[k])) / prp[k]);
            }
            if pcape > 0.0 && kfcl == -1 {
                kfcl = ji;
            }
            if zrt <= 0.0 && ji < kfcl && ji < iprev - 1 {
                klnb = ji;
            }
            if zrt <= 0.0 {
                iprev = ji;
            }
            let (zt1, zqv1) = (zt, zqv);
            let mut zzt = zt1;
            let zlog = (prp[k - 1] / prp[k]).ln();
            let zdelarg = fortran_step(RTT - zt1);
            let zderl = -RV * (RGAMW + zdelarg * RGAMD);
            let zentra = if cfg.ladae {
                (1.0 - zbin[k])
                    * cfg.pentra
                    * (cfg.ladae_rh_factor - (zqvin[k] / zqsenv[k]).min(1.0))
                    * (zqsenv[k] / zqscl).min(1.0).powi(3)
            } else {
                (1.0 - zbin[k]) * cfg.pentra
            };
            let zdz = (prp[k] - prp[k - 1]) / (0.5 * (prp[k] + prp[k - 1]))
                * (RD + (RV - RD) * (0.5 * (zqvin[k] + zqvin[k - 1])))
                * 0.5
                * (ztin[k] + ztin[k - 1])
                / RG;
            let zmix = (zentra * zdz).min(1.0);
            let zaugm = 1.0 + zmix;
            for _ in 0..cfg.ncapeiter {
                let d_t = fortran_step(RTT - zzt);
                let zzfoew = foew(zzt, d_t);
                let pesp = zzfoew / prp[k - 1];
                let zzqv = foqs(pesp);
                let zl = folh(zzt, zdelarg);
                let zrdlog = (RD + (RV - RD) * zzqv) * zlog;
                let zcp = RCPD * (1.0 - zzqv) + RCPV * zzqv;
                let zfderqs = fodqs(zzqv, pesp, fodlew(zzt, d_t));
                let dt_mix = zzt * zaugm - zt1 - zmix * pt[k];
                let dq_mix = zzqv * zaugm - zqv1 - zmix * pqv[k];
                let zf = zcp * dt_mix + zdelta * zl * dq_mix - zzt * zrdlog;
                let zderi = zcp * zaugm
                    + zdelta
                        * ((RCPV - RCPD) * dt_mix + zl * zaugm - (RV - RD) * zzt * zlog)
                        * zfderqs
                    + dq_mix * zdelta * zderl
                    - zrdlog;
                zzt = (zzt - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }
            zt = zzt;
            let zqvmoist = foqs(foew(zt, fortran_step(RTT - zt)) / prp[k - 1]);
            let zqvdry = zqv1 + zmix * (zqvin[k] - zqv1);
            zqv = zdelta * zqvmoist + (1.0 - zdelta) * zqvdry;
        }
        pcin = if pcape >= cfg.gcapemin {
            cfg.gcinmax.min(pcin)
        } else {
            cfg.gmiscinv
        };
        (pcape, pcin, klcl, kfcl, klnb)
    }

    #[test]
    fn test_ppthpw_tier1_optimization_parity_1e14() {
        let cases = [
            (101325.0, 302.0, 0.018, 0.0, 0.0),
            (85000.0, 286.0, 0.009, 0.0005, 0.0),
            (70000.0, 272.5, 0.004, 0.0002, 0.0001),
            (50000.0, 255.0, 0.0012, 0.0, 0.0003),
            (30000.0, 232.0, 0.00015, 0.0, 0.0),
            (10000.0, 210.0, 1.0e-6, 0.0, 0.0),
        ];
        for &(p, t, qv, ql, qi) in &cases {
            for &lneige in &[false, true] {
                let opt = ppthpw_point(p, t, qv, ql, qi, lneige, 5);
                let naive = ppthpw_naive_ref(p, t, qv, ql, qi, lneige, 5);
                let diff = (opt - naive).abs();
                assert!(
                    diff <= 1e-13,
                    "PPTHPW parity mismatch at p={p}, T={t}, lneige={lneige}: opt={opt:.16e}, naive={naive:.16e}, diff={diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn test_fpcincape_fpcica_tier1_optimization_bit_exact() {
        let nlev = 50;
        let mut prp = vec![0.0_f64; nlev];
        let mut pt = vec![0.0_f64; nlev];
        let mut pqv = vec![0.0_f64; nlev];
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            prp[k] = 1000.0 + 100325.0 * frac * frac;
            pt[k] = if prp[k] >= 20000.0 {
                (302.0 - 0.0075 * 8000.0 * (101325.0 / prp[k]).ln()).max(210.0)
            } else {
                210.0
            };
            pqv[k] = if prp[k] >= 85000.0 {
                0.0185
            } else if prp[k] >= 50000.0 {
                0.002 + 0.012 * (prp[k] - 50000.0) / 35000.0
            } else {
                2.0e-4
            };
        }

        let configs = [
            CapeConfig {
                cape_type: 1,
                pentra: 0.0,
                ladae: false,
                ..CapeConfig::default()
            },
            CapeConfig {
                cape_type: 2,
                pentra: 2.0e-4,
                ladae: false,
                ..CapeConfig::default()
            },
            CapeConfig {
                cape_type: 6,
                pentra: 2.0e-4,
                ladae: true,
                ..CapeConfig::default()
            },
        ];

        let bounds = CapeBounds::default();
        let thermo = default_custom_thermo();
        let mut scratch = CapeColScratch::new(nlev);
        for cfg in &configs {
            prepare_cape_col_env(
                &pt,
                &prp,
                &pqv,
                cfg,
                cfg.cape_type == 6,
                None,
                &mut scratch,
                &bounds,
                &thermo,
            );
            for &klevst in &[
                nlev as i32,
                (nlev - 8) as i32,
                -(nlev as i32),
                -((nlev - 5) as i32),
            ] {
                if klevst < 0 && cfg.cape_type != 6 {
                    continue;
                }
                let opt =
                    fpcincape_col(&pt, &prp, &pqv, klevst, cfg, &mut scratch, &bounds, &thermo);
                let naive = fpcincape_naive_ref(&pt, &prp, &pqv, klevst, cfg);
                assert_eq!(opt.2, naive.2, "LCL index mismatch");
                assert_eq!(opt.3, naive.3, "LFC index mismatch");
                assert_eq!(opt.4, naive.4, "EL index mismatch");
                let cape_tol = 1e-13 * naive.0.abs().max(1.0);
                // CIN integrates near-zero buoyancy differences of O(RT * dlnp) terms (~1e-12 J/kg floor)
                let cin_tol = 1e-13 * naive.1.abs().max(naive.0.abs()).max(10.0);
                assert!(
                    (opt.0 - naive.0).abs() <= cape_tol,
                    "CAPE parity diff {:.3e} > {:.3e} (opt={}, naive={})",
                    (opt.0 - naive.0).abs(),
                    cape_tol,
                    opt.0,
                    naive.0
                );
                assert!(
                    (opt.1 - naive.1).abs() <= cin_tol,
                    "CIN parity diff {:.3e} > {:.3e} (opt={}, naive={})",
                    (opt.1 - naive.1).abs(),
                    cin_tol,
                    opt.1,
                    naive.1
                );
            }
        }
    }

    /// Naive verbatim `FPCICA` reference calling `fpcincape_naive_ref` (unmodified `libm` CY49R1).
    fn fpcica_naive_ref(
        pt: &[f64],
        prp: &[f64],
        pqv: &[f64],
        cls: Option<(f64, f64, f64)>,
        cfg: &CapeConfig,
    ) -> (f64, f64, i32, i32, i32, f64) {
        let klev = pt.len();
        let cls_state = cls.map(|(t_raw, p_cls, rh_cls)| {
            let t_cls = if t_raw <= 0.0 { 200.0 } else { t_raw };
            let d_cls = fortran_step(RTT - t_cls);
            let d_lneige = if cfg.lneige { d_cls } else { 0.0 };
            let ew = foew(t_cls, d_lneige);
            let qv_cls = ew * rh_cls / ((RETV + 1.0) * p_cls - RETV * ew * rh_cls);
            (t_cls, p_cls, qv_cls)
        });
        match cfg.cape_type {
            1 => {
                let (c, ci, lcl, lfc, el) = fpcincape_naive_ref(pt, prp, pqv, klev as i32, cfg);
                (c, ci, lcl, lfc, el, 0.0)
            }
            2 | 6 => {
                let ilev = if cfg.ldmul {
                    resolve_ncapepsd_col(prp, cfg)
                } else {
                    klev
                };
                let mut best = (f64::NEG_INFINITY, 0.0, -1, -1, -1);
                let mut mlcape = 0.0;
                for jlev in ilev..=klev {
                    let klevst = if cfg.cape_type == 6 {
                        -(jlev as i32)
                    } else {
                        jlev as i32
                    };
                    let res = fpcincape_naive_ref(pt, prp, pqv, klevst, cfg);
                    if cfg.cape_type == 6 && jlev == klev {
                        mlcape = res.0;
                    }
                    if res.0 > best.0 {
                        best = res;
                    }
                }
                if !cfg.ldmul && cfg.cape_type == 6 {
                    best.0 = mlcape;
                }
                (best.0, best.1, best.2, best.3, best.4, mlcape)
            }
            3 | 5 => {
                let (t_cls, p_cls, q_cls) =
                    cls_state.unwrap_or((pt[klev - 1], prp[klev - 1], pqv[klev - 1]));
                let mut et = pt.to_vec();
                let mut ep = prp.to_vec();
                let mut eq = pqv.to_vec();
                et.push(t_cls);
                ep.push(p_cls);
                eq.push(q_cls);
                let cls_res = fpcincape_naive_ref(&et, &ep, &eq, (klev + 1) as i32, cfg);
                if cfg.cape_type == 3 {
                    return (cls_res.0, cls_res.1, cls_res.2, cls_res.3, cls_res.4, 0.0);
                }
                let ilev = resolve_ncapepsd_col(prp, cfg);
                let mut best = (f64::NEG_INFINITY, 0.0, -1, -1, -1);
                for jlev in ilev..=klev {
                    let res = fpcincape_naive_ref(pt, prp, pqv, jlev as i32, cfg);
                    if res.0 > best.0 {
                        best = res;
                    }
                }
                if cls_res.0 >= best.0 {
                    (cls_res.0, cls_res.1, cls_res.2, cls_res.3, cls_res.4, 0.0)
                } else {
                    (best.0, best.1, best.2, best.3, best.4, 0.0)
                }
            }
            _ => (0.0, 0.0, -1, -1, -1, 0.0),
        }
    }

    fn make_synthetic_l137_hybrid() -> (Vec<f64>, Vec<f64>) {
        let nlev = 137;
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        // Pure-pressure upper half (levels 0..55), hybrid transition (55..137)
        for k in 0..=nlev {
            let s = (k as f64) / (nlev as f64);
            if k == 0 {
                ak[k] = 0.0;
                bk[k] = 0.0;
            } else if k <= 55 {
                ak[k] = 1.0 + 18_000.0 * ((k as f64) / 55.0).powi(3);
                bk[k] = 0.0;
            } else if k == nlev {
                ak[k] = 0.0;
                bk[k] = 1.0;
            } else {
                let u = ((k - 55) as f64) / ((nlev - 55) as f64);
                bk[k] = u * u * (3.0 - 2.0 * u);
                ak[k] = 18_001.0 * (1.0 - u).powi(2) * (1.0 + 2.0 * u);
            }
            let _ = s;
        }
        (ak, bk)
    }

    #[test]
    fn test_mucape_4parcel_matches_scalar_bit_exact() {
        let (ak, bk) = make_synthetic_l137_hybrid();
        let nlev = 137;
        let mut presh = vec![0.0; nlev + 1];
        let mut prp = vec![0.0; nlev];
        gphpre_presf_col(&ak, &bk, 101_325.0, &mut presh, &mut prp);
        let mut pt = vec![0.0; nlev];
        let mut pqv = vec![0.0; nlev];
        for k in 0..nlev {
            let p = prp[k];
            pt[k] = if p >= 18_000.0 {
                (304.0 - 0.0074 * 8000.0 * (101_325.0 / p).ln()).max(206.0)
            } else {
                206.0 + 0.001 * (18_000.0 - p) * 0.001
            };
            pqv[k] = if p >= 88_000.0 {
                0.0185
            } else if p >= 50_000.0 {
                0.002 + 0.013 * (p - 50_000.0) / 38_000.0
            } else {
                1.5e-4
            };
        }

        let bounds = CapeBounds::default();
        let thermo = default_custom_thermo();
        let mut scratch = CapeColScratch::new(nlev + 1);
        for &cape_type in &[2_i32, 6_i32] {
            let cfg = CapeConfig {
                cape_type,
                ldmul: true,
                pentra: 0.0,
                ..CapeConfig::default()
            };
            prepare_cape_col_env(
                &pt,
                &prp,
                &pqv,
                &cfg,
                cape_type == 6,
                None,
                &mut scratch,
                &bounds,
                &thermo,
            );
            let l0 = 96_usize;
            let klevsts = if cape_type == 6 {
                [
                    -(l0 as i32),
                    -((l0 + 1) as i32),
                    -((l0 + 2) as i32),
                    -((l0 + 3) as i32),
                ]
            } else {
                [l0 as i32, (l0 + 1) as i32, (l0 + 2) as i32, (l0 + 3) as i32]
            };
            let res4 = fpcincape_col_4(&prp, klevsts, &cfg, &mut scratch, &bounds, &thermo);
            for (i, &ks) in klevsts.iter().enumerate() {
                let res1 = fpcincape_col(&pt, &prp, &pqv, ks, &cfg, &mut scratch, &bounds, &thermo);
                assert_eq!(
                    res4[i], res1,
                    "4-parcel lockstep must match scalar bit-for-bit (cape_type={cape_type}, lane={i}, klevst={ks})"
                );
            }
        }
    }

    #[test]
    fn test_mucape_zero_loss_parity_all_profiles() {
        let assert_cape_parity = |name: &str,
                                  pt: &[f64],
                                  prp: &[f64],
                                  pqv: &[f64],
                                  cls: Option<(f64, f64, f64)>,
                                  cfg: &CapeConfig| {
            let nlev = pt.len();
            let cls_opt = cls.map(|(t, p, rh)| (vec![t], vec![p], vec![rh]));
            let cls_ref = cls_opt
                .as_ref()
                .map(|(t, p, rh)| (t.as_slice(), p.as_slice(), rh.as_slice()));
            let got = fpcica(pt, pqv, prp, 1, nlev, true, cls_ref, cfg).unwrap();
            let refv = fpcica_naive_ref(pt, prp, pqv, cls, cfg);

            assert_eq!(
                got.lcl_level[0], refv.2,
                "{name} (type={}): LCL mismatch",
                cfg.cape_type
            );
            assert_eq!(
                got.lfc_level[0], refv.3,
                "{name} (type={}): LFC mismatch",
                cfg.cape_type
            );
            assert_eq!(
                got.el_level[0], refv.4,
                "{name} (type={}): EL mismatch",
                cfg.cape_type
            );
            let cape_tol = 1e-13 * refv.0.abs().max(1.0);
            let cin_tol = 1e-13 * refv.1.abs().max(refv.0.abs()).max(10.0);
            let ml_tol = 1e-13 * refv.5.abs().max(1.0);
            assert!(
                (got.cape[0] - refv.0).abs() <= cape_tol,
                "{name} (type={}): CAPE diff {:.3e} > {:.3e} (got={}, ref={})",
                cfg.cape_type,
                (got.cape[0] - refv.0).abs(),
                cape_tol,
                got.cape[0],
                refv.0
            );
            assert!(
                (got.cin[0] - refv.1).abs() <= cin_tol,
                "{name} (type={}): CIN diff {:.3e} > {:.3e} (got={}, ref={})",
                cfg.cape_type,
                (got.cin[0] - refv.1).abs(),
                cin_tol,
                got.cin[0],
                refv.1
            );
            assert!(
                (got.mlcape[0] - refv.5).abs() <= ml_tol,
                "{name} (type={}): MLCAPE diff {:.3e} > {:.3e}",
                cfg.cape_type,
                (got.mlcape[0] - refv.5).abs(),
                ml_tol
            );
        };

        // 1. Normal convective L50 profile across all cape_types (1, 2, 3, 5, 6), undiluted & entraining
        let n50 = 50;
        let mut p50 = vec![0.0; n50];
        let mut t_conv = vec![0.0; n50];
        let mut q_conv = vec![0.0; n50];
        for k in 0..n50 {
            let f = (k as f64) / ((n50 - 1) as f64);
            p50[k] = 1_500.0 + 99_825.0 * f * f;
            t_conv[k] = if p50[k] >= 20_000.0 {
                (302.0 - 0.0075 * 8000.0 * (101_325.0 / p50[k]).ln()).max(210.0)
            } else {
                210.0
            };
            q_conv[k] = if p50[k] >= 85_000.0 {
                0.0185
            } else if p50[k] >= 50_000.0 {
                0.002 + 0.012 * (p50[k] - 50_000.0) / 35_000.0
            } else {
                2.0e-4
            };
        }
        let cls_sample = Some((303.0, 101_500.0, 0.78));
        for &ct in &[1, 2, 3, 5, 6] {
            let cfg_undil = CapeConfig {
                cape_type: ct,
                ldmul: true,
                pentra: 0.0,
                ..CapeConfig::default()
            };
            assert_cape_parity(
                "convective_undil",
                &t_conv,
                &p50,
                &q_conv,
                cls_sample,
                &cfg_undil,
            );

            let cfg_ent = CapeConfig {
                cape_type: ct,
                ldmul: true,
                pentra: 2.0e-4,
                ladae: ct == 6,
                ..CapeConfig::default()
            };
            assert_cape_parity(
                "convective_ent",
                &t_conv,
                &p50,
                &q_conv,
                cls_sample,
                &cfg_ent,
            );
        }
        // Surface-based MLCAPE (`ldmul = false`) and edge `ncapepsd = Some(1)`
        assert_cape_parity(
            "mlcape_sb",
            &t_conv,
            &p50,
            &q_conv,
            None,
            &CapeConfig {
                cape_type: 6,
                ldmul: false,
                pentra: 0.0,
                ..CapeConfig::default()
            },
        );
        assert_cape_parity(
            "ncapepsd_eq_ntcvim",
            &t_conv,
            &p50,
            &q_conv,
            None,
            &CapeConfig {
                cape_type: 2,
                ldmul: true,
                ncapepsd: Some(1),
                ntcvim: 1,
                pentra: 0.0,
                ..CapeConfig::default()
            },
        );

        // 2. Zero-CAPE stable isothermal profile
        let t_iso = vec![260.0; n50];
        let q_iso = vec![5.0e-4; n50];
        let cfg_mu = CapeConfig {
            cape_type: 2,
            gmiscinv: -999.0,
            ..CapeConfig::default()
        };
        assert_cape_parity("isothermal_zero_cape", &t_iso, &p50, &q_iso, None, &cfg_mu);
        let iso_res = fpcica(&t_iso, &q_iso, &p50, 1, n50, true, None, &cfg_mu).unwrap();
        assert_eq!(iso_res.cape[0], 0.0);
        assert_eq!(iso_res.cin[0], -999.0);
        assert_eq!(iso_res.lfc_level[0], -1);

        // 3. Temperature inversion / capping lid profile (nonzero CIN + positive CAPE)
        let mut t_inv = t_conv.clone();
        let mut q_inv = q_conv.clone();
        for k in 0..n50 {
            if (75_000.0..=92_000.0).contains(&p50[k]) {
                t_inv[k] += 4.5; // warm nose cap
                q_inv[k] = 0.004; // dry capping inversion so PBL parcel remains most unstable!
            }
        }
        assert_cape_parity(
            "capping_inversion_mu",
            &t_inv,
            &p50,
            &q_inv,
            cls_sample,
            &CapeConfig::default(),
        );
        let inv_res = fpcica(
            &t_inv,
            &q_inv,
            &p50,
            1,
            n50,
            true,
            None,
            &CapeConfig::default(),
        )
        .unwrap();
        assert!(inv_res.cape[0] > 100.0, "expected positive CAPE above cap");
        assert!(
            inv_res.cin[0] < -1.0,
            "expected negative CIN under cap, got {}",
            inv_res.cin[0]
        );

        // 4. Tied-launch-level MAXLOC test across 4-parcel batch boundary:
        //    identical zero-CAPE across all launch levels (every launch level ties at CAPE == 0.0 ->
        //    Fortran MAXLOC MUST select lowest index `ilev`, verifying exact ascending fold across batches!)
        let mut t_tie = vec![265.0; n50];
        let mut q_tie = vec![1.0e-4; n50];
        // Make upper levels cooler so parcels launched at identical-T/q levels inside a flat P-plateau tie identically
        for k in 0..n50 {
            t_tie[k] = 270.0 + 0.0002 * p50[k]; // very stable everywhere -> CAPE == 0.0 on all levels
            q_tie[k] = 1.0e-5;
        }
        assert_cape_parity(
            "tied_maxloc_zero",
            &t_tie,
            &p50,
            &q_tie,
            None,
            &CapeConfig::default(),
        );

        // 5. Synthetic ERA5-like L137 hybrid profile (tests warm-up + ~11 4-parcel batches + tail)
        let (ak137, bk137) = make_synthetic_l137_hybrid();
        let n137 = 137;
        let ps137 = [101_325.0];
        let mut ph137 = vec![0.0; n137 + 1];
        let mut pf137 = vec![0.0; n137];
        gphpre_presf_col(&ak137, &bk137, ps137[0], &mut ph137, &mut pf137);
        let mut t137 = vec![0.0; n137];
        let mut q137 = vec![0.0; n137];
        for k in 0..n137 {
            let p = pf137[k];
            t137[k] = if p >= 18_000.0 {
                (304.0 - 0.0074 * 8000.0 * (101_325.0 / p).ln()).max(206.0)
            } else {
                206.0
            };
            q137[k] = if p >= 88_000.0 {
                0.0185
            } else if p >= 50_000.0 {
                0.002 + 0.013 * (p - 50_000.0) / 38_000.0
            } else {
                1.5e-4
            };
        }
        for &ct in &[2, 5, 6] {
            let cfg137 = CapeConfig {
                cape_type: ct,
                ldmul: true,
                pentra: 0.0,
                ..CapeConfig::default()
            };
            assert_cape_parity("l137_mucape", &t137, &pf137, &q137, cls_sample, &cfg137);
            // Also verify fpcica_hybrid (with sliding-pair pure-pressure top prefix) is 0-ULP bit-for-bit with fpcica(gphpre)
            let h_res = fpcica_hybrid(&t137, &q137, 1, n137, &ak137, &bk137, &ps137, None, &cfg137)
                .unwrap();
            let p_res = fpcica(&t137, &q137, &pf137, 1, n137, true, None, &cfg137).unwrap();
            assert_eq!(h_res.cape, p_res.cape);
            assert_eq!(h_res.cin, p_res.cin);
            assert_eq!(h_res.lcl_level, p_res.lcl_level);
            assert_eq!(h_res.lfc_level, p_res.lfc_level);
            assert_eq!(h_res.el_level, p_res.el_level);
        }
    }

    #[test]
    fn test_mucape_cold_stratosphere_l137_supersat4_and_150k_bit_exact() {
        // ERA5-like L137 profile extending to 0.5 Pa with cold tropopause/stratosphere so:
        //  - moist convective parcels cool below 172 K (q_sat < CAPE_ZMINQ = 1e-7) across ~45
        //    upper levels, exercising 4-lane lockstep `fpcincape_supersat_newton_4`, AND reach
        //    `CAPE_ZMINT = 150 K`, exercising the exact 0-ULP 150 K moist short-circuit;
        //  - very dry mid-tropospheric parcels remain unsaturated and hit 150 K, exercising the
        //    exact 0-ULP 150 K dry short-circuit.
        let (ak, bk) = make_synthetic_l137_hybrid();
        let nlev = 137;
        let ps = [101_325.0];
        let mut ph = vec![0.0; nlev + 1];
        let mut prp = vec![0.0; nlev];
        gphpre_presf_col(&ak, &bk, ps[0], &mut ph, &mut prp);

        let mut pt = vec![0.0; nlev];
        let mut pqv_moist = vec![0.0; nlev];
        let mut pqv_dry = vec![1.0e-7; nlev];
        for k in 0..nlev {
            let p = prp[k];
            pt[k] = if p >= 15_000.0 {
                (304.0 - 0.0076 * 8000.0 * (101_325.0 / p).ln()).max(195.0)
            } else if p >= 2_000.0 {
                195.0
            } else {
                215.0
            };
            pqv_moist[k] = if p >= 85_000.0 {
                0.019
            } else if p >= 45_000.0 {
                0.001 + 0.014 * (p - 45_000.0) / 40_000.0
            } else {
                2.0e-6
            };
            if p >= 95_000.0 {
                pqv_dry[k] = 2.0e-7; // stays strictly dry all the way down to 150 K!
            }
        }

        // Confirm test profile actually triggers q_sat(150 K) < CapeBounds::default().q_min on upper levels
        assert!(
            foqs(fast_foew_f64(150.0, 1.0) / prp[30]) < CapeBounds::default().q_min,
            "expected stratospheric q_sat(150 K) < CapeBounds::default().q_min = 1e-7"
        );

        let bounds = CapeBounds::default();
        let thermo = default_custom_thermo();
        let mut scratch = CapeColScratch::new(nlev + 1);
        for &(label, pqv) in &[("moist_strat", &pqv_moist), ("dry_strat", &pqv_dry)] {
            for &ncapeiter in &[1_usize, 5_usize] {
                for &cape_type in &[2_i32, 6_i32] {
                    let cfg = CapeConfig {
                        cape_type,
                        ldmul: true,
                        pentra: 0.0,
                        ncapeiter,
                        ..CapeConfig::default()
                    };
                    prepare_cape_col_env(
                        &pt,
                        &prp,
                        pqv,
                        &cfg,
                        cape_type == 6,
                        None,
                        &mut scratch,
                        &bounds,
                        &thermo,
                    );
                    // Test both upper launch batch (l0 = 96) and near-surface batch (l0 = 130)
                    for &l0 in &[96_usize, 130_usize] {
                        let klevsts = if cape_type == 6 {
                            [
                                -(l0 as i32),
                                -((l0 + 1) as i32),
                                -((l0 + 2) as i32),
                                -((l0 + 3) as i32),
                            ]
                        } else {
                            [l0 as i32, (l0 + 1) as i32, (l0 + 2) as i32, (l0 + 3) as i32]
                        };
                        let res4 =
                            fpcincape_col_4(&prp, klevsts, &cfg, &mut scratch, &bounds, &thermo);
                        for (i, &ks) in klevsts.iter().enumerate() {
                            let res1 = fpcincape_col(
                                &pt,
                                &prp,
                                pqv,
                                ks,
                                &cfg,
                                &mut scratch,
                                &bounds,
                                &thermo,
                            );
                            assert_eq!(
                                res4[i], res1,
                                "{label} (iter={ncapeiter}, type={cape_type}, l0={l0}, lane={i}): 4-parcel lockstep must match scalar bit-for-bit"
                            );
                        }
                    }

                    // Full FPCICA parity vs unmodified libm CY49R1 reference
                    let got = fpcica_hybrid(&pt, pqv, 1, nlev, &ak, &bk, &ps, None, &cfg).unwrap();
                    let refv = fpcica_naive_ref(&pt, &prp, pqv, None, &cfg);
                    assert_eq!(
                        got.lcl_level[0], refv.2,
                        "{label} (iter={ncapeiter}, type={cape_type}): LCL mismatch"
                    );
                    assert_eq!(
                        got.lfc_level[0], refv.3,
                        "{label} (iter={ncapeiter}, type={cape_type}): LFC mismatch"
                    );
                    assert_eq!(
                        got.el_level[0], refv.4,
                        "{label} (iter={ncapeiter}, type={cape_type}): EL mismatch"
                    );
                    let cape_tol = 1e-13 * refv.0.abs().max(1.0);
                    let cin_tol = 1e-13 * refv.1.abs().max(refv.0.abs()).max(10.0);
                    assert!(
                        (got.cape[0] - refv.0).abs() <= cape_tol,
                        "{label} (iter={ncapeiter}, type={cape_type}): CAPE diff {:.3e} > {:.3e}",
                        (got.cape[0] - refv.0).abs(),
                        cape_tol
                    );
                    assert!(
                        (got.cin[0] - refv.1).abs() <= cin_tol,
                        "{label} (iter={ncapeiter}, type={cape_type}): CIN diff {:.3e} > {:.3e}",
                        (got.cin[0] - refv.1).abs(),
                        cin_tol
                    );
                }
            }
        }
    }

    #[test]
    fn test_fpsaturcap_verbatim_1d_2d_hybrid_f32() {
        // Verbatim fpsaturcap.F90 reference using standard libm exp
        let r2es = 611.21 * RD / RV;
        let foeewm_ref = |t: f64| -> f64 {
            let alpha = crate::hydrostatic::foealfa(t);
            r2es * (alpha * (17.502 * (t - RTT) / (t - 32.19)).exp()
                + (1.0 - alpha) * (22.587 * (t - RTT) / (t + 0.7)).exp())
        };
        let fpsaturcap_ref = |t: f64, q: f64, p: f64| -> f64 {
            let zqs0 = (foeewm_ref(t) / p).min(0.5);
            let zqs = zqs0 / (1.0 - RETV * zqs0);
            q.min(zqs).max(0.0)
        };

        // Test warm (>RTT), mixed-phase (260 K), cold ice (220 K), negative q, supersat q, 0.5 ceiling
        let temps = [305.0, 285.0, 260.0, 220.0, 320.0];
        let pres = [100_000.0, 85_000.0, 50_000.0, 20_000.0, 100.0]; // 100 Pa @ 320 K hits 0.5 ceiling!
        let q_in = [0.05, 0.005, -1.0e-4, 0.01, 0.99];

        for i in 0..temps.len() {
            let got = fpsaturcap_point(temps[i], q_in[i], pres[i]);
            let exp = fpsaturcap_ref(temps[i], q_in[i], pres[i]);
            assert!(
                (got - exp).abs() <= 1e-14 * exp.abs().max(1.0),
                "fpsaturcap_point mismatch at i={i}: got={got:.16e}, exp={exp:.16e}"
            );
        }
        // Negative q clamped to 0.0; sub-saturated q unchanged; 0.5 ceiling exact
        assert_eq!(fpsaturcap_point(260.0, -1.0e-4, 50_000.0), 0.0);
        assert_eq!(fpsaturcap_point(285.0, 0.005, 85_000.0), 0.005);
        assert!((fpsaturcap_point(320.0, 0.99, 100.0) - 0.5 / (1.0 - 0.5 * RETV)).abs() <= 1e-15);

        // Batched 1D, 2D, hybrid parity (300 columns -> exercises 256-col Rayon tiles) + f32
        let ak = [0.0, 20_000.0, 50_000.0, 20_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.5, 1.0];
        let nlev = 4;
        let ncol = 300;
        let mut ps = vec![0.0; ncol];
        let mut t_all = vec![0.0; ncol * nlev];
        let mut q_all = vec![0.0; ncol * nlev];
        let mut p_2d = vec![0.0; ncol * nlev];
        let mut ph = vec![0.0; nlev + 1];
        let mut pf = vec![0.0; nlev];
        for j in 0..ncol {
            ps[j] = 95_000.0 + 25.0 * (j as f64);
            gphpre_presf_col(&ak, &bk, ps[j], &mut ph, &mut pf);
            for k in 0..nlev {
                let idx = j * nlev + k;
                p_2d[idx] = pf[k];
                t_all[idx] = 225.0 + 22.0 * (k as f64) + 0.02 * (j as f64);
                q_all[idx] = if (j + k) % 3 == 0 {
                    0.08 // supersaturated
                } else if (j + k) % 3 == 1 {
                    -0.001 // negative
                } else {
                    1.0e-5 // sub-saturated
                };
            }
        }
        let res_2d = cap_saturation_humidity(&t_all, &q_all, &p_2d, ncol, nlev, false).unwrap();
        let res_hyb =
            cap_saturation_humidity_hybrid(&t_all, &q_all, ncol, nlev, &ak, &bk, &ps).unwrap();
        for i in 0..t_all.len() {
            assert!(
                (res_2d[i] - res_hyb[i]).abs() <= 1e-15,
                "fpsaturcap 2D vs hybrid mismatch at {i}: {} vs {}",
                res_2d[i],
                res_hyb[i]
            );
        }

        // 1D pressure parity & f32 native check
        let p_1d = [10_000.0, 35_000.0, 70_000.0, 100_000.0];
        let res_1d = cap_saturation_humidity(&t_all, &q_all, &p_1d, ncol, nlev, true).unwrap();
        let t_f32: Vec<f32> = t_all.iter().map(|&x| x as f32).collect();
        let q_f32: Vec<f32> = q_all.iter().map(|&x| x as f32).collect();
        let res_1d_f32 = cap_saturation_humidity(&t_f32, &q_f32, &p_1d, ncol, nlev, true).unwrap();
        let res_hyb_f32 =
            cap_saturation_humidity_hybrid(&t_f32, &q_f32, ncol, nlev, &ak, &bk, &ps).unwrap();
        for i in 0..t_all.len() {
            let k = i % nlev;
            let exp1 = fpsaturcap_ref(t_all[i], q_all[i], p_1d[k]);
            assert!((res_1d[i] - exp1).abs() <= 1e-14 * exp1.abs().max(1.0));
            assert!((res_1d_f32[i] as f64 - res_1d[i]).abs() <= 1e-6 * res_1d[i].abs().max(1.0));
            assert!((res_hyb_f32[i] as f64 - res_hyb[i]).abs() <= 1e-6 * res_hyb[i].abs().max(1.0));
        }
    }

    #[test]
    fn test_gpept_and_gpiet_verbatim_1d_2d_hybrid_f32() {
        let gpept_ref = |t: f64, p: f64, theta: Option<f64>, lneige: bool| -> f64 {
            let d = if lneige { fortran_step(RTT - t) } else { 0.0 };
            let zqs = foqs(foew(t, d) / p);
            let zlh = folh(t, d);
            let zcps = RCPD * (1.0 - zqs) + RCPV * zqs;
            let th = theta.unwrap_or_else(|| t * (RATM / p).powf(RKAPPA));
            th * (zlh * zqs / (zcps * t)).exp()
        };
        let gpiet_ref = |t: f64, q: f64, p: f64, cp: Option<f64>, lneige: bool| -> f64 {
            let d = if lneige { fortran_step(RTT - t) } else { 0.0 };
            let zlh = folh(t, d);
            let cpv = cp.unwrap_or_else(|| RCPD + (RCPV - RCPD) * q);
            (t + zlh * q / cpv) * (p / RATM).powf(-RD / RCPD)
        };

        let ak = [0.0, 20_000.0, 50_000.0, 20_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.5, 1.0];
        let nlev = 4;
        let ncol = 300;
        let mut ps = vec![0.0; ncol];
        let mut t_all = vec![0.0; ncol * nlev];
        let mut q_all = vec![0.0; ncol * nlev];
        let mut th_all = vec![0.0; ncol * nlev];
        let mut cp_all = vec![0.0; ncol * nlev];
        let mut p_2d = vec![0.0; ncol * nlev];
        let mut ph = vec![0.0; nlev + 1];
        let mut pf = vec![0.0; nlev];
        for j in 0..ncol {
            ps[j] = 96_000.0 + 20.0 * (j as f64);
            gphpre_presf_col(&ak, &bk, ps[j], &mut ph, &mut pf);
            for k in 0..nlev {
                let idx = j * nlev + k;
                p_2d[idx] = pf[k];
                t_all[idx] = 240.0 + 20.0 * (k as f64) + 0.01 * (j as f64);
                q_all[idx] = 1.0e-4 * (1.0 + 30.0 * (k as f64));
                th_all[idx] = t_all[idx]
                    * (RATM / pf[k]).powf(gprcp_point_with(q_all[idx], default_custom_thermo()).2);
                cp_all[idx] = gprcp_point_with(q_all[idx], default_custom_thermo()).1 + 0.5;
            }
        }

        // Verify lneige true vs false differs below RTT (260 K) and matches above RTT (300 K)
        assert!(
            (gpept_point(260.0, 50_000.0, None, true) - gpept_point(260.0, 50_000.0, None, false))
                .abs()
                > 1e-2
        );
        assert_eq!(
            gpept_point(300.0, 100_000.0, None, true),
            gpept_point(300.0, 100_000.0, None, false)
        );
        assert!(
            (gpiet_point(260.0, 0.002, 50_000.0, None, true)
                - gpiet_point(260.0, 0.002, 50_000.0, None, false))
            .abs()
                > 0.5
        );
        assert_eq!(
            gpiet_point(300.0, 0.015, 100_000.0, None, true),
            gpiet_point(300.0, 0.015, 100_000.0, None, false)
        );

        let p_1d = [10_000.0, 35_000.0, 70_000.0, 100_000.0];
        for &lneige in &[false, true] {
            // GPEPT: theta=None & theta=Some across 1D, 2D, hybrid
            let ept_2d_auto = gpept(&t_all, &p_2d, None, ncol, nlev, false, lneige).unwrap();
            let ept_hyb_auto =
                gpept_hybrid(&t_all, None, ncol, nlev, &ak, &bk, &ps, lneige).unwrap();
            let ept_2d_th = gpept(&t_all, &p_2d, Some(&th_all), ncol, nlev, false, lneige).unwrap();
            let ept_hyb_th =
                gpept_hybrid(&t_all, Some(&th_all), ncol, nlev, &ak, &bk, &ps, lneige).unwrap();
            let ept_1d = gpept(&t_all, &p_1d, None, ncol, nlev, true, lneige).unwrap();

            // GPIET: cp=None & cp=Some across 1D, 2D, hybrid
            let iet_2d_auto =
                gpiet(&t_all, &q_all, &p_2d, None, ncol, nlev, false, lneige).unwrap();
            let iet_hyb_auto =
                gpiet_hybrid(&t_all, &q_all, None, ncol, nlev, &ak, &bk, &ps, lneige).unwrap();
            let iet_2d_cp = gpiet(
                &t_all,
                &q_all,
                &p_2d,
                Some(&cp_all),
                ncol,
                nlev,
                false,
                lneige,
            )
            .unwrap();
            let iet_hyb_cp = gpiet_hybrid(
                &t_all,
                &q_all,
                Some(&cp_all),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                lneige,
            )
            .unwrap();
            let iet_1d = gpiet(&t_all, &q_all, &p_1d, None, ncol, nlev, true, lneige).unwrap();

            for i in 0..t_all.len() {
                let k = i % nlev;
                let r_ept = gpept_ref(t_all[i], p_2d[i], None, lneige);
                let r_ept_th = gpept_ref(t_all[i], p_2d[i], Some(th_all[i]), lneige);
                let r_ept_1d = gpept_ref(t_all[i], p_1d[k], None, lneige);
                assert!((ept_2d_auto[i] - r_ept).abs() <= 1e-13 * r_ept);
                assert!((ept_hyb_auto[i] - r_ept).abs() <= 1e-13 * r_ept);
                assert!((ept_2d_th[i] - r_ept_th).abs() <= 1e-13 * r_ept_th);
                assert!((ept_hyb_th[i] - r_ept_th).abs() <= 1e-13 * r_ept_th);
                assert!((ept_1d[i] - r_ept_1d).abs() <= 1e-13 * r_ept_1d);

                let r_iet = gpiet_ref(t_all[i], q_all[i], p_2d[i], None, lneige);
                let r_iet_cp = gpiet_ref(t_all[i], q_all[i], p_2d[i], Some(cp_all[i]), lneige);
                let r_iet_1d = gpiet_ref(t_all[i], q_all[i], p_1d[k], None, lneige);
                assert!((iet_2d_auto[i] - r_iet).abs() <= 1e-13 * r_iet);
                assert!((iet_hyb_auto[i] - r_iet).abs() <= 1e-13 * r_iet);
                assert!((iet_2d_cp[i] - r_iet_cp).abs() <= 1e-13 * r_iet_cp);
                assert!((iet_hyb_cp[i] - r_iet_cp).abs() <= 1e-13 * r_iet_cp);
                assert!((iet_1d[i] - r_iet_1d).abs() <= 1e-13 * r_iet_1d);
            }
        }

        // Native f32 check
        let t_f32: Vec<f32> = t_all.iter().map(|&x| x as f32).collect();
        let q_f32: Vec<f32> = q_all.iter().map(|&x| x as f32).collect();
        let ept_f32 = gpept_hybrid(&t_f32, None, ncol, nlev, &ak, &bk, &ps, true).unwrap();
        let ept_f64 = gpept_hybrid(&t_all, None, ncol, nlev, &ak, &bk, &ps, true).unwrap();
        let iet_f32 = gpiet_hybrid(&t_f32, &q_f32, None, ncol, nlev, &ak, &bk, &ps, true).unwrap();
        let iet_f64 = gpiet_hybrid(&t_all, &q_all, None, ncol, nlev, &ak, &bk, &ps, true).unwrap();
        for i in 0..t_all.len() {
            assert!((ept_f32[i] as f64 - ept_f64[i]).abs() <= 1e-4 * ept_f64[i]);
            assert!((iet_f32[i] as f64 - iet_f64[i]).abs() <= 1e-5 * iet_f64[i]);
        }
    }

    #[test]
    fn test_ctvtot_and_roundtrip_f32() {
        let n = 20_000; // exercises parallel CTVTOT_CHUNK path
        let mut t = vec![0.0_f64; n];
        let mut q = vec![0.0_f64; n];
        for i in 0..n {
            t[i] = 210.0 + 100.0 * ((i % 100) as f64) / 99.0;
            q[i] = if i % 10 == 0 {
                0.0
            } else {
                0.0005 + 0.024 * ((i % 50) as f64) / 49.0
            };
        }

        let tv = ctvtot(&t, &q, true).unwrap();
        let t_back = ctvtot(&tv, &q, false).unwrap();
        for i in 0..n {
            let zr = RD + (RV - RD) * q[i];
            let expected_t = RD * tv[i] / zr;
            assert!((t_back[i] - expected_t).abs() <= 1e-14);
            assert!((t_back[i] - t[i]).abs() <= 1e-13 * t[i]);
            if q[i] == 0.0 {
                assert_eq!(tv[i], t[i]);
                assert_eq!(t_back[i], t[i]);
            } else {
                assert!(tv[i] > t[i], "Tv must exceed T for q > 0");
            }
            assert!((ctvtot_point(tv[i], q[i], false) - t_back[i]).abs() <= 1e-15);
        }

        // Native f32 round-trip
        let t32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
        let q32: Vec<f32> = q.iter().map(|&x| x as f32).collect();
        let tv32 = ctvtot(&t32, &q32, true).unwrap();
        let back32 = ctvtot(&tv32, &q32, false).unwrap();
        for i in 0..n {
            assert!((back32[i] as f64 - t[i]).abs() <= 1e-4);
        }
    }

    /// Verbatim CY50R1 `troplev_50r1.F90` (`KTROPTYPE = 1..4`) reference using direct `powf` calls.
    fn troplev_cy50r1_naive_ref(
        ktroptype: u8,
        pt: &[f64],
        pq: Option<&[f64]>,
        presf: &[f64],
        cfg: &TropopauseConfig,
    ) -> usize {
        let kflev = pt.len();
        let ilevm2 = kflev - 2;
        let mut kltrop = ilevm2;

        if ktroptype == 4 {
            for jlev in 1..=ilevm2 {
                let j = jlev - 1;
                if presf[j] >= cfg.troplev_p_min_pa && presf[j] <= cfg.troplev_p_max_pa {
                    let zstab = presf[j + 1] * (pt[j + 2] - pt[j])
                        / (pt[j + 1] * (presf[j + 2] - presf[j]))
                        + RD * pt[j + 1] * cfg.troplev_n2_threshold / (RG * RG);
                    if kltrop == ilevm2 && zstab > RKAPPA {
                        kltrop = jlev;
                    }
                } else if presf[j] > cfg.troplev_p_max_pa && kltrop == ilevm2 {
                    kltrop = (jlev - 1).max(1);
                }
            }

            let mut zpmk0 = 0.0_f64;
            let mut zdtdz0 = 0.0_f64;
            let dt_dz_thresh = -cfg.wmo_lapse_rate;

            'outer: for jlev in (2..=kflev).rev() {
                let u = jlev - 2;
                let l = jlev - 1;
                let zpmk = 0.5 * (presf[u].powf(RKAPPA) + presf[l].powf(RKAPPA));
                let zpm = zpmk.powf(1.0 / RKAPPA);
                let za = (pt[u] - pt[l]) / (presf[u].powf(RKAPPA) - presf[l].powf(RKAPPA));
                let zb = pt[l] - za * presf[l].powf(RKAPPA);
                let ztm = za * zpmk + zb;
                let zdtdp = za * RKAPPA * zpm.powf(RKAPPA - 1.0);
                let zdtdz = -RG * zdtdp * zpm / (RD * ztm);

                if jlev == kflev || zdtdz <= dt_dz_thresh || zpm > cfg.troplev_p_max_pa {
                    zpmk0 = zpmk;
                    zdtdz0 = zdtdz;
                    continue;
                }

                let zptph = if zdtdz0 < dt_dz_thresh {
                    let zag = (zdtdz - zdtdz0) / (zpmk - zpmk0);
                    let zbg = zdtdz0 - zag * zpmk0;
                    (((dt_dz_thresh - zbg) / zag).ln() / RKAPPA).exp()
                } else {
                    zpm
                };

                if zptph < cfg.troplev_p_min_pa || zptph > cfg.troplev_p_max_pa {
                    zpmk0 = zpmk;
                    zdtdz0 = zdtdz;
                    continue;
                }

                let zp2km = zptph - cfg.wmo_check_depth_m * RG * zpm / (RD * ztm);
                let mut zasum = 0.0_f64;
                let mut icount = 0_usize;

                for jjlev in (2..=jlev).rev() {
                    let ju = jjlev - 2;
                    let jl = jjlev - 1;
                    let zpmk2 = 0.5 * (presf[ju].powf(RKAPPA) + presf[jl].powf(RKAPPA));
                    let zpm2 = zpmk2.powf(1.0 / RKAPPA);
                    if zpm2 > zptph {
                        continue;
                    }
                    if zpm2 < zp2km {
                        kltrop = jlev;
                        break 'outer;
                    }
                    let za2 = (pt[ju] - pt[jl]) / (presf[ju].powf(RKAPPA) - presf[jl].powf(RKAPPA));
                    let zb2 = pt[jl] - za2 * presf[jl].powf(RKAPPA);
                    let ztm2 = za2 * zpmk2 + zb2;
                    let zdtdp2 = za2 * RKAPPA * zpm2.powf(RKAPPA - 1.0);
                    let zdtdz2 = -RG * zdtdp2 * zpm2 / (RD * ztm2);
                    zasum += zdtdz2;
                    icount += 1;
                    let zaquer = zasum / (icount as f64);
                    if zaquer <= dt_dz_thresh {
                        zpmk0 = zpmk;
                        zdtdz0 = zdtdz;
                        continue 'outer;
                    }
                }

                kltrop = jlev;
                break 'outer;
            }
            return kltrop;
        }

        for jlev in 1..=ilevm2 {
            let j = jlev - 1;
            if presf[j] >= cfg.troplev_p_min_pa && presf[j] <= cfg.troplev_p_max_pa {
                match ktroptype {
                    1 => {
                        let zstab = presf[j + 1] * (pt[j + 2] - pt[j])
                            / (pt[j + 1] * (presf[j + 2] - presf[j]))
                            + RD * pt[j + 1] * cfg.troplev_n2_threshold / (RG * RG);
                        if kltrop == ilevm2 && zstab > RKAPPA {
                            kltrop = jlev;
                        }
                    }
                    2 => {
                        let q = pq.unwrap();
                        if kltrop == ilevm2
                            && q[j] > cfg.troplev_q_min
                            && q[j + 2] > cfg.troplev_q_lower
                        {
                            kltrop = jlev;
                        }
                    }
                    3 => {
                        let q = pq.unwrap();
                        let zstab = presf[j + 1] * (pt[j + 2] - pt[j])
                            / (pt[j + 1] * (presf[j + 2] - presf[j]))
                            + RD * pt[j + 1] * cfg.troplev_n2_threshold / (RG * RG);
                        if kltrop == ilevm2 && q[j] > cfg.troplev_q_min && zstab > RKAPPA {
                            let za = (pt[j + 1] - pt[j])
                                / (presf[j + 1].powf(RKAPPA) - presf[j].powf(RKAPPA));
                            let zb = pt[j] - za * presf[j].powf(RKAPPA);
                            let ztm =
                                0.5 * (presf[j + 1].powf(RKAPPA) + presf[j].powf(RKAPPA)) * za + zb;
                            let mut zpm = (0.5
                                * (presf[j + 1].powf(RKAPPA) + presf[j].powf(RKAPPA)))
                            .powf(1.0 / RKAPPA);
                            let zp600m = zpm + cfg.troplev_layer_depth_m * RG * zpm / (RD * ztm);
                            let mut jjlev = jlev;
                            while jjlev <= ilevm2 && zpm <= zp600m {
                                let jj = jjlev - 1;
                                zpm = (0.5
                                    * (presf[jj + 2].powf(RKAPPA) + presf[jj + 1].powf(RKAPPA)))
                                .powf(1.0 / RKAPPA);
                                jjlev += 1;
                            }
                            if q[jjlev - 1] > cfg.troplev_q_lower {
                                kltrop = jlev;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            } else if presf[j] > cfg.troplev_p_max_pa && kltrop == ilevm2 {
                kltrop = (jlev - 1).max(1);
            }
        }
        kltrop
    }

    #[test]
    fn test_troplev_cy50r1_modes_3_and_4_and_layer_depth_parity() {
        let def = TropopauseConfig::default();
        assert_eq!(def.troplev_layer_depth_m, 600.0);
        assert!(def.validate().is_ok());
        for bad_depth in [0.0, -50.0, f64::NAN, f64::INFINITY] {
            let mut bad = def;
            bad.troplev_layer_depth_m = bad_depth;
            assert!(bad.validate().is_err());
        }

        let (ak, bk) = make_synthetic_l137_hybrid();
        let nlev = 137;
        let ncol = 5;
        let ps = [101_325.0, 100_000.0, 96_000.0, 98_500.0, 102_000.0];
        let orog = [0.0, 1200.0, 4500.0, 300.0, 800.0];
        let mut ph = vec![0.0; nlev + 1];
        let mut pf = vec![0.0; nlev];
        let mut p_2d = vec![0.0; ncol * nlev];
        let mut t_all = vec![0.0; ncol * nlev];
        let mut q_all = vec![0.0; ncol * nlev];

        for j in 0..ncol {
            gphpre_presf_col(&ak, &bk, ps[j], &mut ph, &mut pf);
            for k in 0..nlev {
                let p = pf[k];
                p_2d[j * nlev + k] = p;
                let (tk, qk) = match j {
                    // Col 0: Classic tropical tropopause near 95 hPa; shallow dry buffer just below,
                    // becoming moist (>5e-6) deeper than 600 m so layer depth separates jlev hits.
                    0 => {
                        let t = if p >= 9_500.0 {
                            198.0 + 0.00085 * (p - 9_500.0)
                        } else {
                            198.0 + 0.0035 * (9_500.0 - p)
                        };
                        let q = if p >= 13_000.0 {
                            2.5e-5
                        } else if p >= 9_000.0 {
                            3.6e-6
                        } else {
                            1.5e-6
                        };
                        (t, q)
                    }
                    // Col 1: Shallow mid-tropospheric inversion (~400-375 hPa) failing 2 km check,
                    // permanent tropopause around 210 hPa.
                    1 => {
                        let t = if p > 41_000.0 {
                            248.0 + 0.0007 * (p - 41_000.0)
                        } else if p > 37_500.0 {
                            248.0 + 0.0001 * (41_000.0 - p)
                        } else if p > 21_000.0 {
                            248.35 - 0.0014 * (37_500.0 - p)
                        } else {
                            225.25 + 0.0008 * (21_000.0 - p)
                        };
                        let q = if p > 24_000.0 {
                            8.0e-5
                        } else if p > 20_000.0 {
                            4.0e-6
                        } else {
                            1.2e-6
                        };
                        (t, q)
                    }
                    // Col 2: Steep dry adiabat everywhere (mode=4 falls back to stability troplev).
                    2 => (185.0 + 115.0 * (p / 100_000.0).powf(0.286), 2.0e-6),
                    // Col 3: Polar low tropopause (~330 hPa) with moist lower troposphere.
                    3 => {
                        let t = if p > 33_000.0 {
                            220.0 + 0.0006 * (p - 33_000.0)
                        } else {
                            220.0 + 0.0003 * (33_000.0 - p)
                        };
                        let q = if p > 36_000.0 { 1.0e-4 } else { 3.5e-6 };
                        (t, q)
                    }
                    // Col 4: Very high isothermal layer near 75 hPa so 2 km depth reaches top/above 70 hPa.
                    _ => {
                        let t = if p > 7_500.0 {
                            202.0 + 0.0009 * (p - 7_500.0)
                        } else {
                            202.0
                        };
                        (t, if p > 9_000.0 { 1.2e-5 } else { 2.0e-6 })
                    }
                };
                t_all[j * nlev + k] = tk;
                q_all[j * nlev + k] = qk;
            }
        }

        // Verify missing specific_humidity rejected for mode=3
        assert!(
            diagnose_tropopause_hybrid(&t_all, None, ncol, nlev, &ak, &bk, &ps, None, 3).is_err()
        );
        assert!(
            diagnose_tropopause_pressure(&t_all, None, &p_2d, None, ncol, nlev, false, 3).is_err()
        );

        // Verify troplev_stability_col matches mode=0 and handles p > p_max fallback cleanly
        for j in 0..ncol {
            let off = j * nlev;
            let k_shared = troplev_stability_col(
                &t_all[off..off + nlev],
                &p_2d[off..off + nlev],
                RD,
                RG,
                RKAPPA,
                def.troplev_n2_threshold,
                def.troplev_p_min_pa,
                def.troplev_p_max_pa,
            );
            let k_ref = troplev_cy50r1_naive_ref(
                1,
                &t_all[off..off + nlev],
                None,
                &p_2d[off..off + nlev],
                &def,
            );
            assert_eq!(k_shared, k_ref, "stability col {j}");
        }

        // Verify mode=3 & mode=4 match verbatim Fortran CY50R1 reference across hybrid, 2D, and 1D
        for mode in [3_u8, 4_u8] {
            let res_hyb = diagnose_tropopause_hybrid_with_config(
                &t_all,
                Some(&q_all),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                Some(&orog),
                mode,
                None,
                &def,
            )
            .unwrap();
            let res_2d = diagnose_tropopause_pressure_with_config(
                &t_all,
                Some(&q_all),
                &p_2d,
                None,
                ncol,
                nlev,
                false,
                mode,
                None,
                &def,
            )
            .unwrap();
            let res_1d = diagnose_tropopause_pressure_with_config(
                &t_all[..nlev],
                Some(&q_all[..nlev]),
                &p_2d[..nlev],
                None,
                1,
                nlev,
                true,
                mode,
                None,
                &def,
            )
            .unwrap();

            for j in 0..ncol {
                let off = j * nlev;
                let k_ref = troplev_cy50r1_naive_ref(
                    mode,
                    &t_all[off..off + nlev],
                    Some(&q_all[off..off + nlev]),
                    &p_2d[off..off + nlev],
                    &def,
                );
                assert_eq!(res_hyb.level_index[j], k_ref as i32, "mode={mode} col={j}");
                assert_eq!(
                    res_2d.level_index[j], k_ref as i32,
                    "2d mode={mode} col={j}"
                );
                let idx = k_ref.clamp(1, nlev) - 1;
                assert!((res_hyb.pressure[j] - p_2d[off + idx]).abs() <= 1e-13 * p_2d[off + idx]);
                assert!((res_2d.pressure[j] - p_2d[off + idx]).abs() <= 1e-13 * p_2d[off + idx]);
                assert!((res_hyb.temperature[j] - t_all[off + idx]).abs() <= 1e-13);
            }
            assert_eq!(res_1d.level_index[0], res_hyb.level_index[0]);
            assert!(res_hyb.geopotential.is_some());

            // Native f32 parity
            let t32: Vec<f32> = t_all.iter().map(|&v| v as f32).collect();
            let q32: Vec<f32> = q_all.iter().map(|&v| v as f32).collect();
            let res32 = diagnose_tropopause_hybrid_with_config(
                &t32,
                Some(&q32),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                None,
                mode,
                None,
                &def,
            )
            .unwrap();
            assert_eq!(res32.level_index, res_hyb.level_index, "f32 mode={mode}");
        }

        // Verify custom troplev_layer_depth_m alters mode=3 level selection cleanly
        let p_depth = [10_000.0, 12_000.0, 14_000.0, 16_000.0, 20_000.0, 30_000.0];
        let t_depth = [215.0, 210.0, 208.0, 212.0, 224.0, 248.0];
        let q_depth = [1.0e-6, 1.0e-6, 4.0e-6, 4.0e-6, 2.0e-5, 1.0e-4];
        let mut deep_cfg = def;
        deep_cfg.troplev_layer_depth_m = 2_000.0;
        let r3_default = diagnose_tropopause_pressure_with_config(
            &t_depth,
            Some(&q_depth),
            &p_depth,
            None,
            1,
            6,
            true,
            3,
            None,
            &def,
        )
        .unwrap();
        let r3_deep = diagnose_tropopause_pressure_with_config(
            &t_depth,
            Some(&q_depth),
            &p_depth,
            None,
            1,
            6,
            true,
            3,
            None,
            &deep_cfg,
        )
        .unwrap();
        assert_eq!(
            r3_default.level_index[0],
            troplev_cy50r1_naive_ref(3, &t_depth, Some(&q_depth), &p_depth, &def) as i32
        );
        assert_eq!(
            r3_deep.level_index[0],
            troplev_cy50r1_naive_ref(3, &t_depth, Some(&q_depth), &p_depth, &deep_cfg) as i32
        );
        assert_ne!(r3_default.level_index[0], r3_deep.level_index[0]);

        // Verify mode=3 & mode=4 PK > p_max fallback when no tropopause criterion hits
        let p_hi = [55_000.0, 70_000.0, 85_000.0, 100_000.0];
        let t_hi = [255.0, 270.0, 285.0, 300.0];
        let q_hi = [1.0e-7; 4];
        for mode in [3_u8, 4_u8] {
            let r_hi = diagnose_tropopause_pressure_with_config(
                &t_hi,
                Some(&q_hi),
                &p_hi,
                None,
                1,
                4,
                true,
                mode,
                None,
                &def,
            )
            .unwrap();
            assert_eq!(
                r_hi.level_index[0], 1,
                "p > p_max at jlev=1 => clamped 1-based KLTROP=1 (mode={mode})"
            );
            assert_eq!(r_hi.pressure[0], p_hi[0]);
        }
    }

    #[test]
    fn test_tropopause_hybrid_rejects_mismatched_ak_bk_len() {
        let t_6 = [250.0_f64; 12]; // ncol=2, nlev=6
        let ps = [101325.0, 100000.0];
        let ak_short = [0.0, 10000.0, 20000.0, 10000.0, 0.0];
        let bk_short = [0.0, 0.0, 0.2, 0.6, 1.0];
        let err_short =
            diagnose_tropopause_hybrid(&t_6, None, 2, 6, &ak_short, &bk_short, &ps, None, 0)
                .unwrap_err();
        assert!(matches!(err_short, FullposError::DimensionMismatch { .. }));

        let ak_long = [0.0; 9];
        let bk_long = [0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0];
        let err_long =
            diagnose_tropopause_hybrid(&t_6, None, 2, 6, &ak_long, &bk_long, &ps, None, 0)
                .unwrap_err();
        assert!(matches!(err_long, FullposError::DimensionMismatch { .. }));
    }

    #[test]
    fn test_srh_geopotential_validates_lengths_and_heights() {
        let u = [5.0_f64; 6];
        let v = [10.0_f64; 6];
        let g = [29419.95, 14709.975, 4903.325, 29419.95, 14709.975, 4903.325];
        let orog = [0.0, 0.0];
        let short_p = [70000.0, 85000.0, 95000.0];
        let valid_d = [-10000.0; 6];

        let err_p = diagnose_srh_geopotential(
            &u,
            &v,
            &g,
            &orog,
            Some(&short_p),
            Some(&valid_d),
            2,
            3,
            3000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: 6000.0,
            },
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err_p, FullposError::DimensionMismatch { .. }));

        let valid_p = [70000.0, 85000.0, 95000.0, 70000.0, 85000.0, 95000.0];
        let err_d = diagnose_srh_geopotential(
            &u,
            &v,
            &g,
            &orog,
            Some(&valid_p),
            Some(&short_p),
            2,
            3,
            3000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: 6000.0,
            },
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err_d, FullposError::DimensionMismatch { .. }));

        let err_h = diagnose_srh_geopotential(
            &u,
            &v,
            &g,
            &orog,
            None,
            None,
            2,
            3,
            0.0,
            StormMotionMode::BunkersRight,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err_h, FullposError::InvalidArgument(_)));

        let err_sm_h = diagnose_srh_geopotential(
            &u,
            &v,
            &g,
            &orog,
            Some(&valid_p),
            Some(&valid_d),
            2,
            3,
            3000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: -100.0,
            },
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err_sm_h, FullposError::InvalidArgument(_)));
    }

    #[test]
    fn test_fpsaturcap_and_ppthpw_nan_propagation_f64_and_f32() {
        assert!(fpsaturcap_point(f64::NAN, 0.005, 85000.0).is_nan());
        assert!(fpsaturcap_point(280.0, f64::NAN, 85000.0).is_nan());
        assert!(fpsaturcap_point(280.0, 0.005, f64::NAN).is_nan());
        assert!(fpsaturcap_point(f64::NAN, f64::NAN, f64::NAN).is_nan());

        let q_f32 = cap_saturation_humidity(
            &[280.0_f32, f32::NAN, 280.0],
            &[f32::NAN, 0.005_f32, 0.005],
            &[85000.0],
            3,
            1,
            true,
        )
        .unwrap();
        assert!(q_f32[0].is_nan() && q_f32[1].is_nan() && q_f32[2].is_finite());

        assert!(ppthpw_point(f64::NAN, 285.0, 0.005, 0.0, 0.0, true, 3).is_nan());
        assert!(ppthpw_point(85000.0, f64::NAN, 0.005, 0.0, 0.0, true, 3).is_nan());
        assert!(ppthpw_point(85000.0, 285.0, f64::NAN, 0.0, 0.0, true, 3).is_nan());
        assert!(ppthpw_point(85000.0, 285.0, 0.005, f64::NAN, 0.0, true, 3).is_nan());
        assert!(ppthpw_point(85000.0, 285.0, 0.005, 0.0, f64::NAN, true, 3).is_nan());

        let thw_f32 = ppthpw(
            &[285.0_f32, 285.0, 285.0, f32::NAN],
            &[f32::NAN, 0.005, 0.005, f32::NAN],
            Some(&[0.0_f32, f32::NAN, 0.0, f32::NAN]),
            None,
            &[85000.0, 85000.0, f64::NAN, f64::NAN],
            1,
            4,
            false,
            true,
            3,
        )
        .unwrap();
        assert!(thw_f32.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn test_cape_gmiscinv_nan_and_config_validation() {
        let cfg = CapeConfig {
            gmiscinv: f64::NAN,
            ..CapeConfig::default()
        };
        let mut st_conv = CapeParcelState::new(280.0, 0.01, Some(0.01), 0.01);
        st_conv.pcape = 250.0;
        st_conv.pcin = -42.0;
        st_conv.klcl = 1;
        st_conv.kfcl = 2;
        st_conv.klnb = 4;
        let (cape, cin, _, _, _) = st_conv.finalize(&cfg);
        assert_eq!(cape, 250.0);
        assert_eq!(cin, -42.0);

        let st_sub = CapeParcelState {
            pcape: 0.2,
            ..st_conv
        };
        let (_, cin_sub, _, _, _) = st_sub.finalize(&cfg);
        assert!(cin_sub.is_nan());

        for bad in [
            CapeConfig {
                ntcvim: 0,
                ..CapeConfig::default()
            },
            CapeConfig {
                gcapepsd: 1.5,
                ..CapeConfig::default()
            },
            CapeConfig {
                ncapepsd: Some(0),
                ..CapeConfig::default()
            },
            CapeConfig {
                gcapemin: -1.0,
                ..CapeConfig::default()
            },
            CapeConfig {
                gcinmax: 1.0,
                ..CapeConfig::default()
            },
            CapeConfig {
                gmiscinv: f64::INFINITY,
                ..CapeConfig::default()
            },
        ] {
            assert!(validate_cape_config(&bad, 5).is_err());
        }
    }

    #[test]
    fn test_srh_bunkers_fpstrmm_nan_orog_and_aloft_parity() {
        let tc = default_custom_thermo();
        let nlev = 4;
        let u = [25.0_f64, 20.0, 12.0, 5.0];
        let v = [10.0_f64, 8.0, 4.0, 1.0];
        let delp_neg = [-20_000.0, -20_000.0, -20_000.0, -20_000.0];
        let presf = [30_000.0, 50_000.0, 70_000.0, 90_000.0];
        let geop_valid = [9_000.0 * RG, 5_000.0 * RG, 2_000.0 * RG, 500.0 * RG];

        // orog=NaN must produce (NaN, NaN) in fpstrmm & bunkers, and NaN in fpsrh.
        let (su_nan, sv_nan) = fpstrmm(
            &u,
            &v,
            &delp_neg,
            &presf,
            &[f64::NAN],
            &geop_valid,
            1,
            nlev,
            6000.0,
        )
        .unwrap();
        assert!(su_nan[0].is_nan() && sv_nan[0].is_nan());

        let (bu_nan, bv_nan) = bunkers_storm_motion_col_with_tc(
            &u,
            &v,
            f64::NAN,
            &geop_valid,
            true,
            &BunkersConfig::default(),
            &tc,
        );
        assert!(bu_nan.is_nan() && bv_nan.is_nan());
        assert!(fpsrh_col_with_tc(&u, &v, f64::NAN, &geop_valid, 10.0, 5.0, 3000.0, &tc).is_nan());

        // In-layer geop=NaN propagates to NaN.
        let geop_in_nan = [9_000.0 * RG, 5_000.0 * RG, f64::NAN, 500.0 * RG];
        let (su_gnan, sv_gnan) = fpstrmm(
            &u,
            &v,
            &delp_neg,
            &presf,
            &[0.0],
            &geop_in_nan,
            1,
            nlev,
            6000.0,
        )
        .unwrap();
        assert!(su_gnan[0].is_nan() && sv_gnan[0].is_nan());
        assert!(fpsrh_col_with_tc(&u, &v, 0.0, &geop_in_nan, 10.0, 5.0, 3000.0, &tc).is_nan());

        // fpsrh ignores geop=NaN strictly above z_thresh (when geop[k=1] > z_thresh stops loop).
        let srh_ref = fpsrh_col_with_tc(&u, &v, 0.0, &geop_valid, 10.0, 5.0, 3000.0, &tc);
        let geop_aloft_nan = [f64::NAN, 5_000.0 * RG, 2_000.0 * RG, 500.0 * RG];
        let srh_aloft = fpsrh_col_with_tc(&u, &v, 0.0, &geop_aloft_nan, 10.0, 5.0, 3000.0, &tc);
        assert!((srh_aloft - srh_ref).abs() < 1.0e-12);

        // Bunkers loop fallthrough (out-of-range non-finite endpoints) returns (NaN, NaN).
        let geop_bad_top = [f64::NAN, 5_000.0 * RG, 2_000.0 * RG, 500.0 * RG];
        let (bu_top, bv_top) = bunkers_storm_motion_col_with_tc(
            &u,
            &v,
            0.0,
            &geop_bad_top,
            true,
            &BunkersConfig::default(),
            &tc,
        );
        assert!(bu_top.is_nan() && bv_top.is_nan());
    }

    #[test]
    fn test_ppthpw_cape_ladae_and_bunkers_config_sensitivity() {
        let thpw_def = PpThpwConfig::default();
        assert!(thpw_def.validate().is_ok());
        assert!(PpThpwConfig {
            zepsrh: 1.5,
            ..thpw_def
        }
        .validate()
        .is_err());

        let tw_def = ppthpw_with_config(
            &[285.0],
            &[1.0e-5],
            None,
            None,
            &[85_000.0],
            1,
            1,
            true,
            true,
            5,
            &thpw_def,
            None,
        )
        .unwrap();
        let tw_cus = ppthpw_with_config(
            &[285.0],
            &[1.0e-5],
            None,
            None,
            &[85_000.0],
            1,
            1,
            true,
            true,
            5,
            &PpThpwConfig {
                zepsrh: 0.2,
                ..thpw_def
            },
            None,
        )
        .unwrap();
        assert!((tw_def[0] - tw_cus[0]).abs() > 0.1);

        // BunkersConfig layer & deviation sensitivity
        let u = [30.0_f64, 22.0, 12.0, 5.0];
        let v = [12.0_f64, 9.0, 4.0, 1.0];
        let geop = [9_000.0 * RG, 5_000.0 * RG, 2_000.0 * RG, 500.0 * RG];
        let b_def = BunkersConfig::default();
        let b_cus = BunkersConfig {
            mean_top_m: 4500.0,
            storm_deviation: 10.0,
            ..b_def
        };
        let srh0 = diagnose_srh_geopotential_with_bunkers(
            &u,
            &v,
            &geop,
            &[0.0],
            None,
            None,
            1,
            4,
            3000.0,
            StormMotionMode::BunkersRight,
            None,
            None,
            None,
            &b_def,
        )
        .unwrap();
        let srh1 = diagnose_srh_geopotential_with_bunkers(
            &u,
            &v,
            &geop,
            &[0.0],
            None,
            None,
            1,
            4,
            3000.0,
            StormMotionMode::BunkersRight,
            None,
            None,
            None,
            &b_cus,
        )
        .unwrap();
        assert!((srh0.storm_u[0] - srh1.storm_u[0]).abs() > 1e-3);

        // CapeConfig ladae_rh_factor sensitivity
        let p_c = [20_000.0_f64, 50_000.0, 85_000.0, 100_000.0];
        let t_c = [215.0_f64, 260.0, 286.0, 298.0];
        let q_c = [1.0e-5_f64, 2.0e-3, 1.1e-2, 1.7e-2];
        let cfg0 = CapeConfig {
            pentra: 2.0e-4,
            ladae: true,
            ladae_rh_factor: 1.3,
            ..CapeConfig::default()
        };
        let cfg1 = CapeConfig {
            pentra: 2.0e-4,
            ladae: true,
            ladae_rh_factor: 1.8,
            ..CapeConfig::default()
        };
        let c0 = fpcica_with_config_and_bounds(
            &t_c,
            &q_c,
            &p_c,
            1,
            4,
            true,
            None,
            &cfg0,
            None,
            &CapeBounds::default(),
        )
        .unwrap();
        let c1 = fpcica_with_config_and_bounds(
            &t_c,
            &q_c,
            &p_c,
            1,
            4,
            true,
            None,
            &cfg1,
            None,
            &CapeBounds::default(),
        )
        .unwrap();
        assert!(
            (c0.cape[0] - c1.cape[0]).abs() > 1e-2
                || (c0.lcl_pressure[0] - c1.lcl_pressure[0]).abs() > 1.0
        );
    }

    #[test]
    fn test_ppvvel_masks_invalid_ps_and_validates_coeffs() {
        let ak_asc = [0.0, 20_000.0, 10_000.0, 0.0];
        let bk_asc = [0.0, 0.1, 0.5, 1.0];
        let nlev = 3usize;
        let levels = [30_000.0_f64, 65_000.0, 95_000.0];
        let nout = levels.len();
        let ps_mixed = [
            101_325.0,
            -500.0,
            0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let ncol = ps_mixed.len();
        let vvel: Vec<f64> = (0..ncol * nlev).map(|i| -0.4 + (i as f64) * 0.05).collect();
        let vvel_f32: Vec<f32> = vvel.iter().map(|&x| x as f32).collect();
        let col_targets: Vec<f64> = (0..ncol).flat_map(|_| levels.iter().copied()).collect();

        for reversed in [false, true] {
            let (ak, bk): (Vec<f64>, Vec<f64>) = if reversed {
                (
                    ak_asc.iter().copied().rev().collect(),
                    bk_asc.iter().copied().rev().collect(),
                )
            } else {
                (ak_asc.to_vec(), bk_asc.to_vec())
            };

            for omega_over_p in [false, true] {
                let ref0 = pressure_ppvvel(
                    &vvel[..nlev],
                    1,
                    nlev,
                    &ak,
                    &bk,
                    &[ps_mixed[0]],
                    &levels,
                    omega_over_p,
                )
                .unwrap();
                let out_1d = pressure_ppvvel(
                    &vvel,
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps_mixed,
                    &levels,
                    omega_over_p,
                )
                .unwrap();
                let out_col = column_pressure_ppvvel(
                    &vvel,
                    ncol,
                    nlev,
                    nout,
                    &ak,
                    &bk,
                    &ps_mixed,
                    &col_targets,
                    omega_over_p,
                )
                .unwrap();
                let out_1d_f32 = pressure_ppvvel(
                    &vvel_f32,
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps_mixed,
                    &levels,
                    omega_over_p,
                )
                .unwrap();

                for m in 0..nout {
                    assert!((out_1d[m] - ref0[m]).abs() <= 1e-12);
                    assert!((out_col[m] - ref0[m]).abs() <= 1e-12);
                    let tol = if omega_over_p { 1.0 } else { 1e-4 };
                    assert!((f64::from(out_1d_f32[m]) - ref0[m]).abs() <= tol);
                }
                for j in 1..ncol {
                    for m in 0..nout {
                        assert!(out_1d[j * nout + m].is_nan());
                        assert!(out_col[j * nout + m].is_nan());
                        assert!(out_1d_f32[j * nout + m].is_nan());
                    }
                }
            }
        }

        let ps_all = [f64::NAN, 0.0, -100.0];
        let out_all = pressure_ppvvel(
            &vvel[..3 * nlev],
            3,
            nlev,
            &ak_asc,
            &bk_asc,
            &ps_all,
            &levels,
            false,
        )
        .unwrap();
        assert!(out_all.iter().all(|x| x.is_nan()));

        let ak_bad = [0.0, 60_000.0, 10_000.0, 0.0];
        let bk_bad = [0.0, 0.0, 0.2, 1.0];
        assert!(pressure_ppvvel(
            &vvel[..3 * nlev],
            3,
            nlev,
            &ak_bad,
            &bk_bad,
            &ps_all,
            &levels,
            false,
        )
        .is_err());
    }

    #[test]
    fn test_tropopause_and_srh_slices_f32_mixed_reversed_and_nan_parity() {
        let ncol = 3;
        let nlev = 6;
        let p_asc = [
            5_000.0_f64,
            15_000.0,
            25_000.0,
            50_000.0,
            75_000.0,
            100_000.0,
        ];
        let mut p_desc = p_asc;
        p_desc.reverse();

        // Standard troposphere + stratosphere profile; col 2 has NaN.
        let t_f32: Vec<f32> = vec![
            220.0,
            212.0,
            218.0,
            250.0,
            272.0,
            290.0,
            222.0,
            214.0,
            220.0,
            252.0,
            274.0,
            292.0,
            220.0,
            f32::NAN,
            218.0,
            250.0,
            272.0,
            290.0,
        ];
        let q_f32: Vec<f32> = vec![
            5e-6, 1e-5, 2e-4, 2e-3, 6e-3, 1.2e-2, 5e-6, 1e-5, 2e-4, 2e-3, 6e-3, 1.2e-2, 5e-6, 1e-5,
            2e-4, 2e-3, 6e-3, 1.2e-2,
        ];
        let g_f32: Vec<f32> = vec![
            200_000.0, 135_000.0, 102_000.0, 54_000.0, 24_000.0, 1_000.0, 202_000.0, 136_000.0,
            103_000.0, 55_000.0, 25_000.0, 1_500.0, 200_000.0, 135_000.0, 102_000.0, 54_000.0,
            24_000.0, 1_000.0,
        ];
        let t_f64: Vec<f64> = t_f32.iter().map(|&v| f64::from(v)).collect();
        let q_f64: Vec<f64> = q_f32.iter().map(|&v| f64::from(v)).collect();
        let g_f64: Vec<f64> = g_f32.iter().map(|&v| f64::from(v)).collect();

        let rev_f32 = |src: &[f32]| -> Vec<f32> {
            let mut out = Vec::with_capacity(src.len());
            for j in 0..ncol {
                out.extend(src[j * nlev..(j + 1) * nlev].iter().rev().copied());
            }
            out
        };
        let t_f32_d = rev_f32(&t_f32);
        let q_f32_d = rev_f32(&q_f32);
        let g_f32_d = rev_f32(&g_f32);
        let t_f64_d: Vec<f64> = t_f32_d.iter().map(|&v| f64::from(v)).collect();
        let q_f64_d: Vec<f64> = q_f32_d.iter().map(|&v| f64::from(v)).collect();
        let g_f64_d: Vec<f64> = g_f32_d.iter().map(|&v| f64::from(v)).collect();

        let assert_close = |a: &[f64], b: &[f64], label: &str| {
            assert_eq!(a.len(), b.len(), "{label}: len mismatch");
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                if x.is_nan() && y.is_nan() {
                    continue;
                }
                let tol = 1e-12 + 1e-11 * y.abs();
                assert!((x - y).abs() <= tol, "{label}[{i}]: {x} vs {y}");
            }
        };

        let cfg = TropopauseConfig::default();
        for (label, p1d, t32, q32, g32, t64, q64, g64) in [
            (
                "asc",
                &p_asc[..],
                &t_f32[..],
                &q_f32[..],
                &g_f32[..],
                &t_f64[..],
                &q_f64[..],
                &g_f64[..],
            ),
            (
                "desc",
                &p_desc[..],
                &t_f32_d[..],
                &q_f32_d[..],
                &g_f32_d[..],
                &t_f64_d[..],
                &q_f64_d[..],
                &g_f64_d[..],
            ),
        ] {
            let ref_r = diagnose_tropopause_pressure_with_config::<f64>(
                t64,
                Some(q64),
                p1d,
                Some(g64),
                ncol,
                nlev,
                true,
                2,
                None,
                &cfg,
            )
            .unwrap();
            let f32_r = diagnose_tropopause_pressure_slices::<f64>(
                FloatSliceRef::F32(t32),
                Some(FloatSliceRef::F32(q32)),
                p1d,
                Some(FloatSliceRef::F32(g32)),
                ncol,
                nlev,
                true,
                2,
                None,
                &cfg,
            )
            .unwrap();
            let mix_r = diagnose_tropopause_pressure_slices::<f64>(
                FloatSliceRef::F64(t64),
                Some(FloatSliceRef::F32(q32)),
                p1d,
                Some(FloatSliceRef::F32(g32)),
                ncol,
                nlev,
                true,
                2,
                None,
                &cfg,
            )
            .unwrap();
            assert_eq!(f32_r.level_index, ref_r.level_index);
            assert_eq!(mix_r.level_index, ref_r.level_index);
            assert_close(
                &f32_r.pressure,
                &ref_r.pressure,
                &format!("tropo p f32 {label}"),
            );
            assert_close(
                &f32_r.temperature,
                &ref_r.temperature,
                &format!("tropo t f32 {label}"),
            );
            assert_close(
                f32_r.geopotential.as_deref().unwrap(),
                ref_r.geopotential.as_deref().unwrap(),
                &format!("tropo g f32 {label}"),
            );
            assert_close(
                &mix_r.pressure,
                &ref_r.pressure,
                &format!("tropo p mix {label}"),
            );
        }

        // SRH geopotential mode: f32 and mixed f32/f64 across u, v, geop_full, presf, delp_neg
        let u_f32: Vec<f32> = vec![
            25.0,
            22.0,
            18.0,
            12.0,
            6.0,
            2.0,
            20.0,
            18.0,
            15.0,
            10.0,
            5.0,
            1.0,
            20.0,
            f32::NAN,
            15.0,
            10.0,
            5.0,
            1.0,
        ];
        let v_f32: Vec<f32> = vec![
            2.0, 4.0, 8.0, 12.0, 10.0, 4.0, 1.0, 3.0, 6.0, 10.0, 9.0, 3.0, 1.0, 3.0, 6.0, 10.0,
            9.0, 3.0,
        ];
        let p2d_f32: Vec<f32> = (0..ncol)
            .flat_map(|_| p_asc.iter().map(|&p| p as f32))
            .collect();
        let dp_f32: Vec<f32> = (0..ncol)
            .flat_map(|_| {
                [
                    -10_000.0_f32,
                    -10_000.0,
                    -17_500.0,
                    -25_000.0,
                    -25_000.0,
                    -12_500.0,
                ]
            })
            .collect();
        let u_f64: Vec<f64> = u_f32.iter().map(|&v| f64::from(v)).collect();
        let v_f64: Vec<f64> = v_f32.iter().map(|&v| f64::from(v)).collect();
        let p2d_f64: Vec<f64> = p2d_f32.iter().map(|&v| f64::from(v)).collect();
        let dp_f64: Vec<f64> = dp_f32.iter().map(|&v| f64::from(v)).collect();
        let orog = [0.0_f64, 500.0, 0.0];
        let bunkers = BunkersConfig::default();

        let ref_srh = diagnose_srh_geopotential_with_bunkers::<f64>(
            &u_f64,
            &v_f64,
            &g_f64,
            &orog,
            Some(&p2d_f64),
            Some(&dp_f64),
            ncol,
            nlev,
            3_000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: 6_000.0,
            },
            None,
            None,
            None,
            &bunkers,
        )
        .unwrap();
        let f32_srh = diagnose_srh_geopotential_slices::<f64>(
            FloatSliceRef::F32(&u_f32),
            FloatSliceRef::F32(&v_f32),
            FloatSliceRef::F32(&g_f32),
            &orog,
            Some(FloatSliceRef::F32(&p2d_f32)),
            Some(FloatSliceRef::F32(&dp_f32)),
            ncol,
            nlev,
            3_000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: 6_000.0,
            },
            None,
            None,
            None,
            &bunkers,
        )
        .unwrap();
        let mix_srh = diagnose_srh_geopotential_slices::<f64>(
            FloatSliceRef::F32(&u_f32),
            FloatSliceRef::F64(&v_f64),
            FloatSliceRef::F32(&g_f32),
            &orog,
            Some(FloatSliceRef::F64(&p2d_f64)),
            Some(FloatSliceRef::F32(&dp_f32)),
            ncol,
            nlev,
            3_000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: 6_000.0,
            },
            None,
            None,
            None,
            &bunkers,
        )
        .unwrap();

        assert_close(&f32_srh.srh, &ref_srh.srh, "srh f32");
        assert_close(&f32_srh.storm_u, &ref_srh.storm_u, "srh su f32");
        assert_close(&f32_srh.storm_v, &ref_srh.storm_v, "srh sv f32");
        assert_close(&mix_srh.srh, &ref_srh.srh, "srh mix");
        assert_close(&mix_srh.storm_u, &ref_srh.storm_u, "srh su mix");
        assert_close(&mix_srh.storm_v, &ref_srh.storm_v, "srh sv mix");
    }

    #[test]
    fn hybrid_rh_and_w_reject_negative_nonmonotonic_and_accept_reversed() {
        let ak_ok = [0.0_f64, 5_000.0, 15_000.0, 10_000.0, 0.0];
        let bk_ok = [0.0_f64, 0.05, 0.25, 0.65, 1.0];
        let mut ak_rev = ak_ok;
        let mut bk_rev = bk_ok;
        ak_rev.reverse();
        bk_rev.reverse();

        let mut ak_neg = ak_ok;
        ak_neg[0] = -100.0;
        let mut ak_nonmono = ak_ok;
        ak_nonmono[2] = 0.0;
        ak_nonmono[1] = 25_000.0;
        let mut ak_nan = ak_ok;
        ak_nan[0] = f64::NAN;

        let t = [220.0_f64, 240.0, 265.0, 285.0, 225.0, 245.0, 268.0, 288.0];
        let q = [0.002_f64; 8];
        let vv = [0.1_f64; 8];
        let ps = [101_000.0_f64, 98_000.0];

        for (ak_bad, bk_bad) in [(&ak_neg, &bk_ok), (&ak_nonmono, &bk_ok), (&ak_nan, &bk_ok)] {
            assert!(crate::hydrostatic::gprh_hybrid(
                &t, &q, 2, 4, ak_bad, bk_bad, &ps, true, false, 0.0, 1.0
            )
            .is_err());
            assert!(convert_vertical_velocity_hybrid(
                &vv,
                &t,
                Some(&q),
                2,
                4,
                ak_bad,
                bk_bad,
                &ps,
                true
            )
            .is_err());
        }

        assert!(crate::hydrostatic::gprh_hybrid(
            &t, &q, 2, 4, &ak_rev, &bk_rev, &ps, true, false, 0.0, 1.0
        )
        .is_ok());
        assert!(convert_vertical_velocity_hybrid(
            &vv,
            &t,
            Some(&q),
            2,
            4,
            &ak_rev,
            &bk_rev,
            &ps,
            true
        )
        .is_ok());
    }
}

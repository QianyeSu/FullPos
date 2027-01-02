//! General vertical mass-weighted column integrals (`TCWV`, `IVT`, `DSE`/`MSE`/`KE`).
//!
//! Computes exact pressure-weighted vertical column integrals
//! `(1 / g) * integral_{p_top}^{p_bottom} X dp` (or `integral X dp` when `divide_by_g = false`)
//! using OpenIFS CY49R1 `YOMCST` thermodynamic constants (`RG`, `RCPD`, `RLVTT`, `RD`, `RV`):
//! - Generic [`column_integral_strided`] / [`column_integral`] over hybrid `(ak, bk, sp)`,
//!   explicit half-level `p_half` (1D or N-D), or full-level `p_full` (1D or N-D, ascending or
//!   descending, midpoint interfaces + optional `surface_pressure`), with optional partial-column
//!   bounds `[p_top, p_bottom]` and zero-branch finite fast paths + `skipna` support.
//! - Fused single-pass [`diagnose_tcwv_strided`] / [`diagnose_tcwv`] (`kg m-2`).
//! - Fused single-pass [`diagnose_ivt_strided`] / [`diagnose_ivt`] returning `(ivt_u, ivt_v, ivt)`
//!   (`kg m-1 s-1`) in one pass over `(q, u, v)` with zero 3D intermediate buffers.
//! - Fused single-pass [`diagnose_column_energy_strided`] / [`diagnose_column_energy`] returning
//!   Dry Static Energy (`DSE = c_p T + Phi`), Moist Static Energy (`MSE = DSE + L_v q`), and
//!   optional Kinetic Energy (`0.5 * (u^2 + v^2)`) (`J m-2`), computing hydrostatic `Phi_k` on
//!   the fly inside each tile (`GPHPRE` + `GPGEO` using [`fast_ln_f64x4`]) when `geopotential`
//!   is omitted.

use std::any::{Any, TypeId};

use fullpos_core::streaming::{par_for_each_vec_with_scratch, try_par_for_each_vec_with_scratch};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::fast_math::fast_ln_f64x4;
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    bound_get, bound_is_none, build_1d_full_pressures, build_1d_half_pressures,
    compute_1d_scalar_weights, eval_gphpre_layer_fast, finalize_scalar, fmin_fast, layer_overlap,
    prepare_hybrid_geom, prepare_hybrid_prefix, prepare_nd_full_col, prepare_nd_half_col,
    resolve_col_bounds, validate_bound_pair, validate_coord_empty_full, validate_coord_empty_half,
    validate_coord_empty_hybrid, validate_strided_dims, validate_surface_pressures, FloatSlice,
    NdColStatus, NdPressureScratch, Row4Buf, RowBuf,
};

/// Concrete zero-initialized allocation and zero-copy `f64` slice view helper.
///
/// Rationale: `f32` outputs allocate directly in `f32` and accumulate in-register in `f64`,
/// while `f64` inputs expose `&[f64]` without copying via `as_f64_slice`.
pub trait ZeroAllocFloat: FullposFloat {
    /// Allocate a zeroed `Vec<Self>` of `len` elements.
    fn alloc_zeroed(len: usize) -> Vec<Self>;

    /// Borrow `slice` as `&[f64]` without copying when `Self` is `f64`, else `None`.
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]>;
}

impl ZeroAllocFloat for f32 {
    #[inline]
    fn alloc_zeroed(len: usize) -> Vec<Self> {
        vec![0.0_f32; len]
    }

    #[inline(always)]
    fn as_f64_slice(_slice: &[Self]) -> Option<&[f64]> {
        None
    }
}

impl ZeroAllocFloat for f64 {
    #[inline]
    fn alloc_zeroed(len: usize) -> Vec<Self> {
        vec![0.0_f64; len]
    }

    #[inline(always)]
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]> {
        Some(slice)
    }
}

/// Vertical pressure coordinate specification for column integration.
#[derive(Debug, Clone, Copy)]
pub enum VerticalCoord<'a, P: FullposFloat> {
    /// Hybrid model levels `p_{k+1/2} = ak[k] + bk[k] * ps` (`ak.len() == bk.len() == nlev + 1`).
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
    },
    /// Explicit half-level pressure interfaces (`nlev + 1` per column or shared 1D).
    HalfPressures {
        p_half: &'a [P],
        is_1d: bool,
        ps: Option<&'a [f64]>,
    },
    /// Full-level pressure centers (`nlev` per column or shared 1D, midpoint interfaces).
    FullPressures {
        p_full: &'a [P],
        is_1d: bool,
        ps: Option<&'a [f64]>,
    },
}

/// Optional partial-column integration bound (`p_top`, `p_bottom`, or `orog`).
#[derive(Debug, Clone, Copy)]
pub enum BoundSpec<'a> {
    /// No bound supplied (use full column boundary, or `0.0` for orography).
    None,
    /// Constant scalar value applied to every column.
    Scalar(f64),
    /// Per-column values laid out in `(n_outer, n_inner)` order (`len == ncol`).
    PerColumn(&'a [f64]),
}

impl BoundSpec<'_> {
    #[inline(always)]
    fn is_none(&self) -> bool {
        bound_is_none(*self)
    }

    #[inline(always)]
    fn get(&self, col: usize) -> Option<f64> {
        bound_get(*self, col)
    }
}

/// Configuration for [`column_integral_strided`] and [`column_integral`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnIntegralConfig {
    /// Divide pressure integral by standard gravity `YOMCST::RG = 9.80665` (`true` by default).
    pub divide_by_g: bool,
    /// Skip `NaN`/non-finite layers instead of propagating `NaN` (`false` by default).
    pub skipna: bool,
}

impl Default for ColumnIntegralConfig {
    fn default() -> Self {
        Self {
            divide_by_g: true,
            skipna: false,
        }
    }
}

/// Output arrays from [`diagnose_column_energy_strided`] and [`diagnose_column_energy`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnEnergyResult<T: FullposFloat> {
    /// Column-integrated Dry Static Energy `(1/g) * integral (c_p T + Phi) dp` [J m-2].
    pub dse: Vec<T>,
    /// Column-integrated Moist Static Energy `(1/g) * integral (c_p T + Phi + L_v q) dp` [J m-2].
    pub mse: Option<Vec<T>>,
    /// Optional column-integrated Kinetic Energy `(1/g) * integral 0.5*(u^2 + v^2) dp` [J m-2].
    pub ke: Option<Vec<T>>,
}

#[derive(Clone, Copy)]
enum ColVerticalCoord<'a> {
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
    },
    HalfPressures {
        p_half: FloatSlice<'a>,
        is_1d: bool,
        ps: Option<&'a [f64]>,
    },
    FullPressures {
        p_full: FloatSlice<'a>,
        is_1d: bool,
        ps: Option<&'a [f64]>,
    },
}

impl<'a> ColVerticalCoord<'a> {
    #[inline]
    fn from_coord<P: FullposFloat>(coord: VerticalCoord<'a, P>) -> Self {
        match coord {
            VerticalCoord::Hybrid { ak, bk, ps } => Self::Hybrid { ak, bk, ps },
            VerticalCoord::HalfPressures { p_half, is_1d, ps } => Self::HalfPressures {
                p_half: FloatSlice::from_slice(p_half),
                is_1d,
                ps,
            },
            VerticalCoord::FullPressures { p_full, is_1d, ps } => Self::FullPressures {
                p_full: FloatSlice::from_slice(p_full),
                is_1d,
                ps,
            },
        }
    }
}

enum ColOutBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl ColOutBuf {
    #[inline]
    fn zeroed<T: ZeroAllocFloat>(len: usize) -> Self {
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            Self::F64(vec![0.0_f64; len])
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            Self::F32(vec![0.0_f32; len])
        } else {
            unreachable!("ZeroAllocFloat is only implemented for f32 and f64")
        }
    }

    #[inline]
    fn into_vec<T: ZeroAllocFloat>(self) -> Result<Vec<T>> {
        let mut out = Vec::<T>::new();
        let out_any: &mut dyn Any = &mut out;
        match self {
            Self::F32(v) => {
                let dst = out_any.downcast_mut::<Vec<f32>>().ok_or_else(|| {
                    FullposError::InvalidArgument("ColOutBuf::F32 must match T = f32".to_string())
                })?;
                *dst = v;
            }
            Self::F64(v) => {
                let dst = out_any.downcast_mut::<Vec<f64>>().ok_or_else(|| {
                    FullposError::InvalidArgument("ColOutBuf::F64 must match T = f64".to_string())
                })?;
                *dst = v;
            }
        }
        Ok(out)
    }

    #[inline]
    fn as_mut(&mut self) -> ColOutMut<'_> {
        match self {
            Self::F32(v) => ColOutMut::F32(v.as_mut_slice()),
            Self::F64(v) => ColOutMut::F64(v.as_mut_slice()),
        }
    }

    #[inline]
    fn fill_nan(&mut self) {
        self.as_mut().fill_nan();
    }
}

enum ColOutMut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl<'a> ColOutMut<'a> {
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

    #[inline]
    fn fill_nan(&mut self) {
        match self {
            Self::F32(s) => s.fill(f32::NAN),
            Self::F64(s) => s.fill(f64::NAN),
        }
    }

    fn into_chunks(self, chunk_size: usize) -> Vec<ColOutMut<'a>> {
        match self {
            Self::F32(s) => s.chunks_mut(chunk_size).map(ColOutMut::F32).collect(),
            Self::F64(s) => s.chunks_mut(chunk_size).map(ColOutMut::F64).collect(),
        }
    }

    fn into_rows(self, n_inner: usize) -> Vec<ColOutMut<'a>> {
        match self {
            Self::F32(s) => s.chunks_exact_mut(n_inner).map(ColOutMut::F32).collect(),
            Self::F64(s) => s.chunks_exact_mut(n_inner).map(ColOutMut::F64).collect(),
        }
    }
}

#[inline]
fn write_scalar_tile(dst: &mut ColOutMut<'_>, acc: &[f64], divide_by_g: bool, rg: f64) {
    match dst {
        ColOutMut::F64(d) => {
            for (o, &v) in d.iter_mut().zip(acc.iter()) {
                *o = finalize_scalar(v, divide_by_g, rg);
            }
        }
        ColOutMut::F32(d) => {
            for (o, &v) in d.iter_mut().zip(acc.iter()) {
                *o = finalize_scalar(v, divide_by_g, rg) as f32;
            }
        }
    }
}

#[inline]
fn write_ivt_col(
    cu: &mut ColOutMut<'_>,
    cv: &mut ColOutMut<'_>,
    cm: &mut ColOutMut<'_>,
    lj: usize,
    su: f64,
    sv: f64,
    rg: f64,
) {
    let iu = su / rg;
    let iv = sv / rg;
    cu.set_f64(lj, iu);
    cv.set_f64(lj, iv);
    cm.set_f64(lj, iu.hypot(iv));
}

#[inline]
fn write_ivt_nan(
    cu: &mut ColOutMut<'_>,
    cv: &mut ColOutMut<'_>,
    cm: &mut ColOutMut<'_>,
    lj: usize,
) {
    cu.set_f64(lj, f64::NAN);
    cv.set_f64(lj, f64::NAN);
    cm.set_f64(lj, f64::NAN);
}

#[inline]
fn write_energy_nan(
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
    lj: usize,
) {
    sd.set_f64(lj, f64::NAN);
    if let Some(ref mut m) = sm {
        m.set_f64(lj, f64::NAN);
    }
    if let Some(ref mut k) = sk {
        k.set_f64(lj, f64::NAN);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_energy_col(
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
    lj: usize,
    dse_v: f64,
    mse_v: f64,
    ke_v: f64,
) {
    sd.set_f64(lj, dse_v);
    if let Some(ref mut m) = sm {
        m.set_f64(lj, mse_v);
    }
    if let Some(ref mut k) = sk {
        k.set_f64(lj, ke_v);
    }
}

fn validate_coord_empty(coord: ColVerticalCoord<'_>, nlev: usize) -> Result<()> {
    match coord {
        ColVerticalCoord::Hybrid { ak, bk, ps } => {
            validate_coord_empty_hybrid(ak.len(), bk.len(), ps.len(), nlev)
        }
        ColVerticalCoord::HalfPressures { p_half, is_1d, ps } => {
            validate_coord_empty_half(p_half.len(), is_1d, ps.map(<[f64]>::len), nlev)
        }
        ColVerticalCoord::FullPressures { p_full, is_1d, ps } => {
            validate_coord_empty_full(p_full.len(), is_1d, ps.map(<[f64]>::len), nlev)
        }
    }
}

fn validate_orog_spec(orog: BoundSpec<'_>, ncol: usize) -> Result<()> {
    match orog {
        BoundSpec::None | BoundSpec::Scalar(_) => Ok(()),
        BoundSpec::PerColumn(s) => {
            if s.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("orography_geopotential len {ncol}"),
                    actual: s.len().to_string(),
                });
            }
            Ok(())
        }
    }
}

/// Precomputed `O(nlev)` hybrid layer thickness coefficients `(da_k, db_k)` and optional
/// pure-pressure top prefix for on-the-fly `GPHPRE` + `GPGEO`.
struct HybridPrecomp<'a> {
    ak: &'a [f64],
    bk: &'a [f64],
    da: Vec<f64>,
    db: Vec<f64>,
    reversed: bool,
    has_zero_top: bool,
    n_pure_p: usize,
    prefix_dp: Vec<f64>,
    prefix_lnpr: Vec<f64>,
    prefix_alph: Vec<f64>,
}

impl<'a> HybridPrecomp<'a> {
    fn new(
        ak: &'a [f64],
        bk: &'a [f64],
        nlev: usize,
        ps: &[f64],
        ncol: usize,
        top_pressure: f64,
    ) -> Result<Self> {
        let core = prepare_hybrid_geom(ak, bk, nlev, ps, ncol)?;
        let prefix = prepare_hybrid_prefix(
            ak,
            bk,
            nlev,
            core.reversed,
            core.ps_min,
            core.ps_max,
            top_pressure,
            nlev.saturating_sub(1),
        );
        Ok(Self {
            ak,
            bk,
            da: core.da,
            db: core.db,
            reversed: core.reversed,
            has_zero_top: prefix.has_zero_top,
            n_pure_p: prefix.n_pure_p,
            prefix_dp: prefix.prefix_dp,
            prefix_lnpr: prefix.prefix_lnpr,
            prefix_alph: prefix.prefix_alph,
        })
    }

    #[inline(always)]
    fn layer_bounds(&self, k: usize, ps: f64) -> (f64, f64) {
        let p0 = self.ak[k] + self.bk[k] * ps;
        let p1 = self.ak[k + 1] + self.bk[k + 1] * ps;
        if !self.reversed {
            (p0, p1)
        } else {
            (p1, p0)
        }
    }
}

/// Precomputed 1D pressure-grid half-level geometry (`p_lo[k] < p_hi[k]`, `dp[k] > 0`).
#[derive(Debug, Clone)]
pub(crate) struct Pressure1D {
    pub(crate) p_full: Option<Vec<f64>>,
    pub(crate) p_lo: Vec<f64>,
    pub(crate) p_hi: Vec<f64>,
    pub(crate) dp: Vec<f64>,
    pub(crate) reversed: bool,
    pub(crate) is_full: bool,
    pub(crate) active_range: (usize, usize),
    pub(crate) eff_weights: Option<Vec<f64>>,
    pub(crate) scalar_bounds_nan: bool,
}

impl Pressure1D {
    pub(crate) fn from_1d(
        p_coord: FloatSlice<'_>,
        is_full: bool,
        nlev: usize,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        has_ps: bool,
    ) -> Result<Self> {
        let (p_lo, p_hi, dp, reversed) = match (is_full, p_coord) {
            (false, FloatSlice::F32(s)) => build_1d_half_pressures(s, nlev)?,
            (false, FloatSlice::F64(s)) => build_1d_half_pressures(s, nlev)?,
            (true, FloatSlice::F32(s)) => build_1d_full_pressures(s, nlev)?,
            (true, FloatSlice::F64(s)) => build_1d_full_pressures(s, nlev)?,
        };
        let p_full = if is_full {
            Some((0..nlev).map(|k| p_coord.get_f64(k)).collect())
        } else {
            None
        };
        let (eff_weights, active_range, scalar_bounds_nan) =
            match compute_1d_scalar_weights(&p_lo, &p_hi, p_top, p_bottom, has_ps) {
                Some((w, range, nan)) => (Some(w), range, nan),
                None => (None, (0, nlev), false),
            };
        Ok(Self {
            p_full,
            p_lo,
            p_hi,
            dp,
            reversed,
            is_full,
            active_range,
            eff_weights,
            scalar_bounds_nan,
        })
    }

    pub(crate) fn from_full<P: FullposFloat>(
        p_full: &[P],
        nlev: usize,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        has_ps: bool,
    ) -> Result<Self> {
        Self::from_1d(
            FloatSlice::from_slice(p_full),
            true,
            nlev,
            p_top,
            p_bottom,
            has_ps,
        )
    }

    pub(crate) fn from_half<P: FullposFloat>(
        p_half: &[P],
        nlev: usize,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        has_ps: bool,
    ) -> Result<Self> {
        Self::from_1d(
            FloatSlice::from_slice(p_half),
            false,
            nlev,
            p_top,
            p_bottom,
            has_ps,
        )
    }

    pub(crate) fn fast_weights(
        &self,
        has_bounds: bool,
        has_ps: bool,
    ) -> Option<(&[f64], (usize, usize))> {
        if !has_bounds && !has_ps {
            Some((&self.dp[..], (0, self.dp.len())))
        } else {
            self.eff_weights
                .as_ref()
                .map(|w| (&w[..], self.active_range))
        }
    }
}

fn prepare_1d_pressure_coord(
    p_coord: FloatSlice<'_>,
    is_full: bool,
    ps: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
) -> Result<Pressure1D> {
    if let Some(ps_slice) = ps {
        validate_surface_pressures(ps_slice, ncol)?;
    }
    Pressure1D::from_1d(p_coord, is_full, nlev, p_top, p_bottom, ps.is_some())
}

fn validate_nd_pressure_coord(
    p_coord: FloatSlice<'_>,
    is_full: bool,
    ps: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
) -> Result<usize> {
    let p_nlev = nlev + usize::from(!is_full);
    if p_coord.len() != ncol * p_nlev {
        return Err(FullposError::DimensionMismatch {
            expected: format!("N-D pressure len {}", ncol * p_nlev),
            actual: p_coord.len().to_string(),
        });
    }
    if let Some(ps_slice) = ps {
        validate_surface_pressures(ps_slice, ncol)?;
    }
    Ok(p_nlev)
}

/// Worker-reused scratch buffers for strided `(n_outer, nlev, n_inner)` and 2D tiles.
struct IntegralScratch {
    nd: NdPressureScratch,
    p_row: Vec<f64>,
    acc0: Vec<f64>,
    acc1: Vec<f64>,
    acc2: Vec<f64>,
    phi_bot: Vec<f64>,
    et_tile: Vec<f64>,
    eb_tile: Vec<f64>,
    col_valid: Vec<bool>,
    // Per-column gathered buffer only for N-D pressures in `n_inner > 1` or `skipna` fallback
    p_col_tmp: Vec<f64>,
    buf0: RowBuf,
    buf1: RowBuf,
    buf2: RowBuf,
    buf3: RowBuf,
    buf4: RowBuf,
}

impl IntegralScratch {
    fn new(nlev: usize, has_nd_p: bool, is_half_nd: bool, strided_tile: usize) -> Self {
        let p_len = if has_nd_p {
            nlev + usize::from(is_half_nd)
        } else {
            0
        };
        Self {
            nd: NdPressureScratch::new(nlev),
            p_row: vec![0.0_f64; p_len * strided_tile],
            acc0: vec![0.0_f64; strided_tile],
            acc1: vec![0.0_f64; strided_tile],
            acc2: vec![0.0_f64; strided_tile],
            phi_bot: vec![0.0_f64; strided_tile],
            et_tile: vec![0.0_f64; strided_tile],
            eb_tile: vec![0.0_f64; strided_tile],
            col_valid: vec![true; strided_tile],
            p_col_tmp: vec![0.0_f64; p_len],
            buf0: RowBuf::new(),
            buf1: RowBuf::new(),
            buf2: RowBuf::new(),
            buf3: RowBuf::new(),
            buf4: RowBuf::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_pressure_weights_inplace(
    p_lo: &[f64],
    p_hi: &[f64],
    extend_to_ps: bool,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    ps: Option<f64>,
    j: usize,
    out_w: &mut [f64],
) -> Option<()> {
    let nlev = p_lo.len();
    // Find top-most and bottom-most finite layer bounds.
    let (mut col_top, mut col_bot) = (f64::INFINITY, 0.0_f64);
    let mut bottom_k = nlev;
    for k in 0..nlev {
        let lo = p_lo[k];
        let hi = p_hi[k];
        if lo.is_finite() && hi.is_finite() {
            if lo < col_top {
                col_top = lo;
            }
            if hi >= col_bot {
                col_bot = hi;
                bottom_k = k;
            }
        }
    }
    if bottom_k == nlev {
        return None;
    }
    let (et, eb, _) = resolve_col_bounds(col_top, col_bot, p_top, p_bottom, ps, extend_to_ps, j)?;
    for k in 0..nlev {
        let lo = p_lo[k];
        let hi = p_hi[k];
        if !lo.is_finite() || !hi.is_finite() {
            out_w[k] = f64::NAN;
        } else {
            let effective_hi = if extend_to_ps && k == bottom_k {
                if let Some(p_s) = ps {
                    if p_s > hi {
                        p_s
                    } else {
                        hi
                    }
                } else {
                    hi
                }
            } else {
                hi
            };
            out_w[k] = layer_overlap(lo, effective_hi, et, eb);
        }
    }
    Some(())
}

/// Single-layer scalar accumulation step shared by `column_integral` and `streaming_column`.
///
/// Returns `false` if a non-finite value poisoned the column (`skipna == false`), signalling
/// early loop termination.
#[inline(always)]
pub(crate) fn step_scalar_layer(
    v: f64,
    w: f64,
    skipna: bool,
    acc: &mut f64,
    any: &mut u8,
    nan: &mut u8,
) -> bool {
    if w > 0.0 {
        if v.is_finite() {
            *acc += v * w;
            *any = 1;
        } else if !skipna {
            *nan = 1;
            return false;
        }
    }
    true
}

/// Single-layer coupled IVT `(q * u, q * v)` accumulation step.
///
/// Returns `false` if any component is non-finite when `skipna == false`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_ivt_coupled_layer(
    qk: f64,
    uk: f64,
    vk: f64,
    w: f64,
    skipna: bool,
    su: &mut f64,
    sv: &mut f64,
    any: &mut bool,
    nan_hit: &mut bool,
) -> bool {
    if w > 0.0 {
        if qk.is_finite() && uk.is_finite() && vk.is_finite() {
            let wq = qk * w;
            *su += wq * uk;
            *sv += wq * vk;
            *any = true;
        } else if !skipna {
            *nan_hit = true;
            return false;
        }
    }
    true
}

/// Single-layer hydrostatic full-level geopotential `Phi_k` step, updating `phi_bot` in-place.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_hydrostatic_phi_layer(
    tk: f64,
    qk: f64,
    has_q: bool,
    lnpr: f64,
    alph: f64,
    skipna: bool,
    thermo: CustomThermo,
    phi_bot: &mut f64,
) -> f64 {
    if skipna && !tk.is_finite() {
        f64::NAN
    } else {
        let r_moist = if has_q && (!skipna || qk.is_finite()) {
            thermo.r_moist(qk)
        } else {
            thermo.rd()
        };
        let rt = r_moist * tk;
        let pk = *phi_bot + alph * rt;
        *phi_bot += rt * lnpr;
        pk
    }
}

/// Estimate missing hydrostatic layer temperature in `ln(p)` across `NaN` gaps and advance `phi_bot` when `skipna = true`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_hydrostatic_phi_nan_fallback(
    nlev: usize,
    k: usize,
    reversed: bool,
    qk: f64,
    has_q: bool,
    lnpr: f64,
    thermo: CustomThermo,
    phi_bot: &mut f64,
    t_at: &mut dyn FnMut(usize) -> f64,
    lnp_at: &mut dyn FnMut(usize) -> f64,
) -> f64 {
    let find_dir = |dir: isize,
                    t_fn: &mut dyn FnMut(usize) -> f64,
                    lnp_fn: &mut dyn FnMut(usize) -> f64|
     -> Option<(f64, f64)> {
        let mut idx = k as isize + dir;
        while idx >= 0 && (idx as usize) < nlev {
            let ui = idx as usize;
            let tv = t_fn(ui);
            if tv.is_finite() {
                return Some((tv, lnp_fn(ui)));
            }
            idx += dir;
        }
        None
    };
    let step_up: isize = if reversed { 1 } else { -1 };
    let above = find_dir(step_up, t_at, lnp_at);
    let below = find_dir(-step_up, t_at, lnp_at);
    let t_hydro_fallback = match (above, below) {
        (Some((ta, lna)), Some((tb, lnb))) => {
            let lnk = lnp_at(k);
            if lna.is_finite() && lnb.is_finite() && lnk.is_finite() && lnb != lna {
                ta + (tb - ta) * ((lnk - lna) / (lnb - lna))
            } else {
                0.5 * (ta + tb)
            }
        }
        (Some((ta, _)), None) => ta,
        (None, Some((tb, _))) => tb,
        (None, None) => f64::NAN,
    };
    if t_hydro_fallback.is_finite() {
        let r_moist = if has_q && qk.is_finite() {
            thermo.r_moist(qk)
        } else {
            thermo.rd()
        };
        *phi_bot += r_moist * t_hydro_fallback * lnpr;
    }
    f64::NAN
}

/// Single-layer DSE/MSE/KE accumulation step shared by `column_integral` and `streaming_column`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_energy_layer(
    w: f64,
    tk: f64,
    qk: f64,
    phi_k: f64,
    has_q: bool,
    uv: Option<(f64, f64)>,
    skipna: bool,
    thermo: CustomThermo,
    acc_dse: &mut f64,
    any_dse: &mut u8,
    nan_dse: &mut u8,
    acc_mse: Option<&mut f64>,
    any_mse: Option<&mut u8>,
    nan_mse: Option<&mut u8>,
    acc_ke: Option<&mut f64>,
    any_ke: Option<&mut u8>,
    nan_ke: Option<&mut u8>,
) {
    if w > 0.0 {
        if tk.is_finite() && phi_k.is_finite() {
            let dse_k = thermo.cp_dry() * tk + phi_k;
            *acc_dse += dse_k * w;
            *any_dse = 1;
            if has_q {
                if qk.is_finite() {
                    if let (Some(a1), Some(y1)) = (acc_mse, any_mse) {
                        *a1 += (dse_k + thermo.lv() * qk) * w;
                        *y1 = 1;
                    }
                } else if !skipna {
                    if let Some(n1) = nan_mse {
                        *n1 = 1;
                    }
                }
            }
        } else if !skipna {
            *nan_dse = 1;
            if let Some(n1) = nan_mse {
                *n1 = 1;
            }
        }
        if let Some((uk, vk)) = uv {
            if uk.is_finite() && vk.is_finite() {
                if let (Some(a2), Some(y2)) = (acc_ke, any_ke) {
                    *a2 += 0.5 * (uk * uk + vk * vk) * w;
                    *y2 = 1;
                }
            } else if !skipna {
                if let Some(n2) = nan_ke {
                    *n2 = 1;
                }
            }
        }
    }
}

/// Finalize a single accumulated energy channel (`DSE`, `MSE`, or `KE`), dividing by `g`.
#[inline(always)]
pub(crate) fn finalize_energy_val(
    acc: f64,
    any: u8,
    nan: u8,
    any_w: bool,
    skipna: bool,
    g: f64,
) -> f64 {
    if nan != 0 || (skipna && any_w && any == 0) {
        f64::NAN
    } else {
        acc / g
    }
}

/// Integrate one column `[0..nlev]` with `skipna` handling over explicit weights `w[0..nlev]`.
#[inline]
fn integrate_col_with_weights(
    col: &[f64],
    w: &[f64],
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
) -> f64 {
    let nlev = col.len();
    let mut sum = 0.0_f64;
    let mut any_finite = 0_u8;
    let mut nan_hit = 0_u8;
    let mut any_pos = false;
    for k in 0..nlev {
        let wk = w[k];
        if !wk.is_finite() {
            if !skipna {
                return f64::NAN;
            }
            continue;
        }
        if wk > 0.0 {
            any_pos = true;
            if !step_scalar_layer(col[k], wk, skipna, &mut sum, &mut any_finite, &mut nan_hit) {
                return f64::NAN;
            }
        }
    }
    if skipna && any_pos && any_finite == 0 {
        return f64::NAN;
    }
    finalize_scalar(sum, divide_by_g, rg)
}

#[allow(clippy::type_complexity)]
fn run_scalar_1d_tiles<C: Sync>(
    out: &mut ColOutBuf,
    ncol: usize,
    nlev: usize,
    ctx: &C,
    init_sc: impl Fn() -> IntegralScratch + Send + Sync,
    run_tile: fn(&C, &mut IntegralScratch, usize, &mut ColOutMut<'_>) -> Result<()>,
) -> Result<()> {
    if should_parallelize(ncol * nlev) {
        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
        let tiles: Vec<_> = out
            .as_mut()
            .into_chunks(vertical_tile)
            .into_iter()
            .enumerate()
            .collect();
        try_par_for_each_vec_with_scratch(tiles, true, init_sc, |(t, mut chunk), sc| {
            run_tile(ctx, sc, t * vertical_tile, &mut chunk)
        })
    } else {
        let mut sc = init_sc();
        run_tile(ctx, &mut sc, 0, &mut out.as_mut())
    }
}

#[allow(clippy::type_complexity)]
fn run_scalar_strided_tiles<C: Sync>(
    out: &mut ColOutBuf,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ctx: &C,
    init_sc: impl Fn() -> IntegralScratch + Send + Sync,
    run_tile: fn(&C, &mut IntegralScratch, usize, usize, &mut ColOutMut<'_>) -> Result<()>,
) -> Result<()> {
    let ncol = n_outer * n_inner;
    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    if should_parallelize(ncol * nlev) {
        let mut tiles: Vec<(usize, usize, ColOutMut<'_>)> =
            Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
        for (o, out_o) in out.as_mut().into_rows(n_inner).into_iter().enumerate() {
            for (t_idx, seg) in out_o.into_chunks(strided_tile).into_iter().enumerate() {
                tiles.push((o, t_idx * strided_tile, seg));
            }
        }
        try_par_for_each_vec_with_scratch(tiles, true, init_sc, |(o, col_start, mut seg), sc| {
            run_tile(ctx, sc, o, col_start, &mut seg)
        })
    } else {
        let mut sc = init_sc();
        for (o, out_o) in out.as_mut().into_rows(n_inner).into_iter().enumerate() {
            for (t_idx, mut seg) in out_o.into_chunks(strided_tile).into_iter().enumerate() {
                run_tile(ctx, &mut sc, o, t_idx * strided_tile, &mut seg)?;
            }
        }
        Ok(())
    }
}

#[allow(clippy::type_complexity)]
fn run_ivt_1d_tiles<C: Sync>(
    out_u: &mut ColOutBuf,
    out_v: &mut ColOutBuf,
    out_mag: &mut ColOutBuf,
    ncol: usize,
    nlev: usize,
    ctx: &C,
    init_sc: impl Fn() -> IntegralScratch + Send + Sync,
    run_tile: fn(
        &C,
        &mut IntegralScratch,
        usize,
        &mut ColOutMut<'_>,
        &mut ColOutMut<'_>,
        &mut ColOutMut<'_>,
    ) -> Result<()>,
) -> Result<()> {
    if should_parallelize(ncol * nlev) {
        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
        let tiles: Vec<_> = out_u
            .as_mut()
            .into_chunks(vertical_tile)
            .into_iter()
            .zip(out_v.as_mut().into_chunks(vertical_tile))
            .zip(out_mag.as_mut().into_chunks(vertical_tile))
            .enumerate()
            .map(|(t, ((cu, cv), cm))| (t * vertical_tile, cu, cv, cm))
            .collect();
        try_par_for_each_vec_with_scratch(
            tiles,
            true,
            init_sc,
            |(col_start, mut cu, mut cv, mut cm), sc| {
                run_tile(ctx, sc, col_start, &mut cu, &mut cv, &mut cm)
            },
        )
    } else {
        let mut sc = init_sc();
        run_tile(
            ctx,
            &mut sc,
            0,
            &mut out_u.as_mut(),
            &mut out_v.as_mut(),
            &mut out_mag.as_mut(),
        )
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_ivt_strided_tiles<C: Sync>(
    out_u: &mut ColOutBuf,
    out_v: &mut ColOutBuf,
    out_mag: &mut ColOutBuf,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ctx: &C,
    init_sc: impl Fn() -> IntegralScratch + Send + Sync,
    run_tile: fn(
        &C,
        &mut IntegralScratch,
        usize,
        usize,
        &mut ColOutMut<'_>,
        &mut ColOutMut<'_>,
        &mut ColOutMut<'_>,
    ) -> Result<()>,
) -> Result<()> {
    let ncol = n_outer * n_inner;
    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    if should_parallelize(ncol * nlev) {
        let mut tiles: Vec<(usize, usize, ColOutMut<'_>, ColOutMut<'_>, ColOutMut<'_>)> =
            Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
        for (o, ((ou, ov), om)) in out_u
            .as_mut()
            .into_rows(n_inner)
            .into_iter()
            .zip(out_v.as_mut().into_rows(n_inner))
            .zip(out_mag.as_mut().into_rows(n_inner))
            .enumerate()
        {
            for (t_idx, ((su, sv), sm)) in ou
                .into_chunks(strided_tile)
                .into_iter()
                .zip(ov.into_chunks(strided_tile))
                .zip(om.into_chunks(strided_tile))
                .enumerate()
            {
                tiles.push((o, t_idx * strided_tile, su, sv, sm));
            }
        }
        try_par_for_each_vec_with_scratch(
            tiles,
            true,
            init_sc,
            |(o, col_start, mut su, mut sv, mut sm), sc| {
                run_tile(ctx, sc, o, col_start, &mut su, &mut sv, &mut sm)
            },
        )
    } else {
        let mut sc = init_sc();
        for (o, ((ou, ov), om)) in out_u
            .as_mut()
            .into_rows(n_inner)
            .into_iter()
            .zip(out_v.as_mut().into_rows(n_inner))
            .zip(out_mag.as_mut().into_rows(n_inner))
            .enumerate()
        {
            for (t_idx, ((mut su, mut sv), mut sm)) in ou
                .into_chunks(strided_tile)
                .into_iter()
                .zip(ov.into_chunks(strided_tile))
                .zip(om.into_chunks(strided_tile))
                .enumerate()
            {
                run_tile(
                    ctx,
                    &mut sc,
                    o,
                    t_idx * strided_tile,
                    &mut su,
                    &mut sv,
                    &mut sm,
                )?;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn resolve_hyb_col_bounds(
    hyb: &HybridPrecomp<'_>,
    nlev: usize,
    ps_j: f64,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    j: usize,
) -> Option<(f64, f64, f64)> {
    let col_top = if !hyb.reversed {
        hyb.ak[0] + hyb.bk[0] * ps_j
    } else {
        hyb.ak[nlev] + hyb.bk[nlev] * ps_j
    };
    let col_bot = if !hyb.reversed {
        hyb.ak[nlev] + hyb.bk[nlev] * ps_j
    } else {
        hyb.ak[0] + hyb.bk[0] * ps_j
    };
    resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, j)
}

struct ColHybCtx<'a> {
    values: FloatSlice<'a>,
    hyb: &'a HybridPrecomp<'a>,
    ps: &'a [f64],
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    nlev: usize,
    n_inner: usize,
    has_bounds: bool,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
}

#[inline(never)]
fn run_col_hyb_1d_tile(
    ctx: &ColHybCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    out_chunk: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let da = &ctx.hyb.da;
    let db = &ctx.hyb.db;
    for lj in 0..out_chunk.len() {
        let j = col_start + lj;
        let ps_j = ctx.ps[j];
        let col = ctx.values.read_slice_f64(j * nlev, nlev, &mut sc.buf0);

        if !ctx.has_bounds {
            let mut sum = 0.0_f64;
            for k in 0..nlev {
                sum += col[k] * (da[k] + db[k] * ps_j);
            }
            if !sum.is_finite() {
                if ctx.skipna {
                    let mut s2 = 0.0_f64;
                    let mut any = false;
                    for k in 0..nlev {
                        let v = col[k];
                        if v.is_finite() {
                            s2 += v * (da[k] + db[k] * ps_j);
                            any = true;
                        }
                    }
                    sum = if any { s2 } else { f64::NAN };
                } else {
                    sum = f64::NAN;
                }
            }
            out_chunk.set_f64(lj, finalize_scalar(sum, ctx.divide_by_g, ctx.rg));
        } else {
            let Some((et, eb, _)) =
                resolve_hyb_col_bounds(ctx.hyb, nlev, ps_j, ctx.p_top, ctx.p_bottom, j)
            else {
                out_chunk.set_f64(lj, f64::NAN);
                continue;
            };
            let mut sum = 0.0_f64;
            let mut any = false;
            let mut nan_hit = false;
            for (k, &v) in col.iter().enumerate() {
                let (lo, hi) = ctx.hyb.layer_bounds(k, ps_j);
                let w = layer_overlap(lo, hi, et, eb);
                if w > 0.0 {
                    if v.is_finite() {
                        sum += v * w;
                        any = true;
                    } else if !ctx.skipna {
                        nan_hit = true;
                        break;
                    }
                }
            }
            let res = if nan_hit || (ctx.skipna && !any && et < eb) {
                f64::NAN
            } else {
                finalize_scalar(sum, ctx.divide_by_g, ctx.rg)
            };
            out_chunk.set_f64(lj, res);
        }
    }
    Ok(())
}

#[inline(never)]
fn run_col_hyb_strided_tile(
    ctx: &ColHybCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    out_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = out_seg.len();
    let ps_row = &ctx.ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let da = &ctx.hyb.da;
    let db = &ctx.hyb.db;
    let ak = ctx.hyb.ak;
    let bk = ctx.hyb.bk;
    let v_base = o * nlev * n_inner + col_start;

    if !ctx.has_bounds {
        sc.acc0[..tile_cols].fill(0.0);
        for k in 0..nlev {
            let da_k = da[k];
            let db_k = db[k];
            let row = ctx
                .values
                .read_slice_f64(v_base + k * n_inner, tile_cols, &mut sc.buf0);
            for lj in 0..tile_cols {
                sc.acc0[lj] += row[lj] * (da_k + db_k * ps_row[lj]);
            }
        }
        for lj in 0..tile_cols {
            if !sc.acc0[lj].is_finite() {
                if ctx.skipna {
                    let ps_j = ps_row[lj];
                    let mut s2 = 0.0_f64;
                    let mut any = false;
                    for k in 0..nlev {
                        let v = ctx
                            .values
                            .get_f64((o * nlev + k) * n_inner + col_start + lj);
                        if v.is_finite() {
                            s2 += v * (da[k] + db[k] * ps_j);
                            any = true;
                        }
                    }
                    sc.acc0[lj] = if any { s2 } else { f64::NAN };
                } else {
                    sc.acc0[lj] = f64::NAN;
                }
            }
        }
        write_scalar_tile(out_seg, &sc.acc0[..tile_cols], ctx.divide_by_g, ctx.rg);
    } else {
        for lj in 0..tile_cols {
            let j = o * n_inner + col_start + lj;
            if let Some((et, eb, _)) =
                resolve_hyb_col_bounds(ctx.hyb, nlev, ps_row[lj], ctx.p_top, ctx.p_bottom, j)
            {
                sc.et_tile[lj] = et;
                sc.eb_tile[lj] = eb;
                sc.col_valid[lj] = true;
                sc.acc0[lj] = 0.0;
                sc.acc1[lj] = 0.0;
            } else {
                sc.col_valid[lj] = false;
                sc.acc0[lj] = f64::NAN;
            }
        }
        for k in 0..nlev {
            let a0 = ak[k];
            let b0 = bk[k];
            let a1 = ak[k + 1];
            let b1 = bk[k + 1];
            let row = ctx
                .values
                .read_slice_f64(v_base + k * n_inner, tile_cols, &mut sc.buf0);
            for lj in 0..tile_cols {
                if !sc.col_valid[lj] {
                    continue;
                }
                let ps_j = ps_row[lj];
                let p0 = a0 + b0 * ps_j;
                let p1 = a1 + b1 * ps_j;
                let (lo, hi) = if !ctx.hyb.reversed {
                    (p0, p1)
                } else {
                    (p1, p0)
                };
                let w = layer_overlap(lo, hi, sc.et_tile[lj], sc.eb_tile[lj]);
                if w > 0.0 {
                    let v = row[lj];
                    if v.is_finite() {
                        sc.acc0[lj] += v * w;
                        sc.acc1[lj] += 1.0;
                    } else if !ctx.skipna {
                        sc.acc0[lj] = f64::NAN;
                        sc.col_valid[lj] = false;
                    }
                }
            }
        }
        for lj in 0..tile_cols {
            let val = if ctx.skipna
                && sc.col_valid[lj]
                && sc.acc1[lj] == 0.0
                && sc.et_tile[lj] < sc.eb_tile[lj]
            {
                f64::NAN
            } else {
                finalize_scalar(sc.acc0[lj], ctx.divide_by_g, ctx.rg)
            };
            out_seg.set_f64(lj, val);
        }
    }
    Ok(())
}

struct ColP1dFastCtx<'a> {
    values: FloatSlice<'a>,
    weights: &'a [f64],
    k_start: usize,
    k_end: usize,
    nlev: usize,
    n_inner: usize,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_scalar_p1d_exact(
    values: FloatSlice<'_>,
    weights: &[f64],
    nlev: usize,
    n_inner: usize,
    o: usize,
    col_start: usize,
    lj: usize,
    k_start: usize,
    k_end: usize,
    skipna: bool,
) -> f64 {
    let mut s2 = 0.0_f64;
    let mut any = false;
    let mut any_pos = false;
    let col_base = if n_inner == 1 {
        (col_start + lj) * nlev
    } else {
        o * nlev * n_inner + col_start + lj
    };
    for (k, &wk) in weights.iter().enumerate().take(k_end).skip(k_start) {
        if wk > 0.0 {
            any_pos = true;
            let v = values.get_f64(col_base + k * n_inner);
            if v.is_finite() {
                s2 += v * wk;
                any = true;
            } else if !skipna {
                return f64::NAN;
            }
        }
    }
    if skipna && any_pos && !any {
        f64::NAN
    } else {
        s2
    }
}

#[inline(never)]
fn run_col_p1d_fast_1d_tile(
    ctx: &ColP1dFastCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    out_chunk: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let weights = ctx.weights;
    for lj in 0..out_chunk.len() {
        let j = col_start + lj;
        let col = ctx.values.read_slice_f64(j * nlev, nlev, &mut sc.buf0);
        let mut sum = 0.0_f64;
        for k in ctx.k_start..ctx.k_end {
            sum += col[k] * weights[k];
        }
        if !sum.is_finite() {
            sum = eval_scalar_p1d_exact(
                ctx.values,
                weights,
                nlev,
                1,
                0,
                col_start,
                lj,
                ctx.k_start,
                ctx.k_end,
                ctx.skipna,
            );
        }
        out_chunk.set_f64(lj, finalize_scalar(sum, ctx.divide_by_g, ctx.rg));
    }
    Ok(())
}

#[inline(never)]
fn run_col_p1d_fast_strided_tile(
    ctx: &ColP1dFastCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    out_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let weights = ctx.weights;
    let tile_cols = out_seg.len();
    sc.acc0[..tile_cols].fill(0.0);
    let v_base = o * nlev * n_inner + col_start;
    for (k, &wk) in weights.iter().enumerate().take(ctx.k_end).skip(ctx.k_start) {
        if wk == 0.0 {
            continue;
        }
        let row = ctx
            .values
            .read_slice_f64(v_base + k * n_inner, tile_cols, &mut sc.buf0);
        for lj in 0..tile_cols {
            sc.acc0[lj] += row[lj] * wk;
        }
    }
    for lj in 0..tile_cols {
        if !sc.acc0[lj].is_finite() {
            sc.acc0[lj] = eval_scalar_p1d_exact(
                ctx.values,
                weights,
                nlev,
                n_inner,
                o,
                col_start,
                lj,
                ctx.k_start,
                ctx.k_end,
                ctx.skipna,
            );
        }
    }
    write_scalar_tile(out_seg, &sc.acc0[..tile_cols], ctx.divide_by_g, ctx.rg);
    Ok(())
}

struct ColP1dGenCtx<'a> {
    values: FloatSlice<'a>,
    p1d: &'a Pressure1D,
    is_full: bool,
    ps: Option<&'a [f64]>,
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    nlev: usize,
    n_inner: usize,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
}

#[inline(never)]
fn run_col_p1d_gen_1d_tile(
    ctx: &ColP1dGenCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    out_chunk: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    for lj in 0..out_chunk.len() {
        let j = col_start + lj;
        let ps_j = ctx.ps.map(|s| s[j]);
        if compute_pressure_weights_inplace(
            &ctx.p1d.p_lo,
            &ctx.p1d.p_hi,
            ctx.is_full,
            ctx.p_top,
            ctx.p_bottom,
            ps_j,
            j,
            &mut sc.nd.dp,
        )
        .is_none()
        {
            out_chunk.set_f64(lj, f64::NAN);
            continue;
        }
        let col = ctx.values.read_slice_f64(j * nlev, nlev, &mut sc.buf0);
        out_chunk.set_f64(
            lj,
            integrate_col_with_weights(col, &sc.nd.dp, ctx.skipna, ctx.divide_by_g, ctx.rg),
        );
    }
    Ok(())
}

#[inline(never)]
fn run_col_p1d_gen_strided_tile(
    ctx: &ColP1dGenCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    out_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = out_seg.len();
    let col_top = if !ctx.p1d.reversed {
        ctx.p1d.p_lo[0]
    } else {
        ctx.p1d.p_lo[nlev - 1]
    };
    let col_bot = if !ctx.p1d.reversed {
        ctx.p1d.p_hi[nlev - 1]
    } else {
        ctx.p1d.p_hi[0]
    };
    let bottom_k = if !ctx.p1d.reversed { nlev - 1 } else { 0 };

    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let ps_j = ctx.ps.map(|s| s[j]);
        if let Some((et, eb, _)) = resolve_col_bounds(
            col_top,
            col_bot,
            ctx.p_top,
            ctx.p_bottom,
            ps_j,
            ctx.is_full,
            j,
        ) {
            sc.et_tile[lj] = et;
            sc.eb_tile[lj] = eb;
            sc.col_valid[lj] = true;
            sc.acc0[lj] = 0.0;
            sc.acc1[lj] = 0.0;
        } else {
            sc.col_valid[lj] = false;
            sc.acc0[lj] = f64::NAN;
        }
    }
    let v_base = o * nlev * n_inner + col_start;
    for k in 0..nlev {
        let lo = ctx.p1d.p_lo[k];
        let hi = ctx.p1d.p_hi[k];
        let row = ctx
            .values
            .read_slice_f64(v_base + k * n_inner, tile_cols, &mut sc.buf0);
        for lj in 0..tile_cols {
            if !sc.col_valid[lj] {
                continue;
            }
            let effective_hi = if ctx.is_full && k == bottom_k {
                if let Some(ps_s) = ctx.ps {
                    let p_s = ps_s[o * n_inner + col_start + lj];
                    if p_s > hi {
                        p_s
                    } else {
                        hi
                    }
                } else {
                    hi
                }
            } else {
                hi
            };
            let w = layer_overlap(lo, effective_hi, sc.et_tile[lj], sc.eb_tile[lj]);
            if w > 0.0 {
                let v = row[lj];
                if v.is_finite() {
                    sc.acc0[lj] += v * w;
                    sc.acc1[lj] += 1.0;
                } else if !ctx.skipna {
                    sc.acc0[lj] = f64::NAN;
                    sc.col_valid[lj] = false;
                }
            }
        }
    }
    for lj in 0..tile_cols {
        let val = if ctx.skipna
            && sc.col_valid[lj]
            && sc.acc1[lj] == 0.0
            && sc.et_tile[lj] < sc.eb_tile[lj]
        {
            f64::NAN
        } else {
            finalize_scalar(sc.acc0[lj], ctx.divide_by_g, ctx.rg)
        };
        out_seg.set_f64(lj, val);
    }
    Ok(())
}

struct ColNdCtx<'a> {
    values: FloatSlice<'a>,
    p_half: FloatSlice<'a>,
    is_full: bool,
    p_nlev: usize,
    ps: Option<&'a [f64]>,
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    nlev: usize,
    n_inner: usize,
    has_bounds: bool,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
}

#[inline(never)]
fn run_col_nd_1d_tile(
    ctx: &ColNdCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    out_chunk: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let p_nlev = ctx.p_nlev;
    for lj in 0..out_chunk.len() {
        let j = col_start + lj;
        let p_col = ctx.p_half.read_slice_f64(j * p_nlev, p_nlev, &mut sc.buf1);
        let status = if ctx.is_full {
            prepare_nd_full_col(p_col, nlev, ctx.skipna, &mut sc.nd)?
        } else {
            prepare_nd_half_col(p_col, nlev, ctx.skipna, &mut sc.nd)?
        };
        if matches!(status, NdColStatus::AllMasked) {
            out_chunk.set_f64(lj, f64::NAN);
            continue;
        }
        let ps_j = ctx.ps.map(|s| s[j]);
        let col = ctx.values.read_slice_f64(j * nlev, nlev, &mut sc.buf0);

        if matches!(status, NdColStatus::AllValid { .. }) && !ctx.has_bounds && ps_j.is_none() {
            let mut sum = 0.0_f64;
            for k in 0..nlev {
                sum += col[k] * sc.nd.dp[k];
            }
            if !sum.is_finite() {
                if ctx.skipna {
                    let mut s2 = 0.0_f64;
                    let mut any = false;
                    for k in 0..nlev {
                        let v = col[k];
                        if v.is_finite() {
                            s2 += v * sc.nd.dp[k];
                            any = true;
                        }
                    }
                    sum = if any { s2 } else { f64::NAN };
                } else {
                    sum = f64::NAN;
                }
            }
            out_chunk.set_f64(lj, finalize_scalar(sum, ctx.divide_by_g, ctx.rg));
        } else {
            if compute_pressure_weights_inplace(
                &sc.nd.p_lo,
                &sc.nd.p_hi,
                ctx.is_full,
                ctx.p_top,
                ctx.p_bottom,
                ps_j,
                j,
                &mut sc.nd.dp,
            )
            .is_none()
            {
                out_chunk.set_f64(lj, f64::NAN);
                continue;
            }
            out_chunk.set_f64(
                lj,
                integrate_col_with_weights(col, &sc.nd.dp, ctx.skipna, ctx.divide_by_g, ctx.rg),
            );
        }
    }
    Ok(())
}

#[inline(never)]
fn run_col_nd_strided_tile(
    ctx: &ColNdCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    out_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let p_nlev = ctx.p_nlev;
    let tile_cols = out_seg.len();
    ctx.p_half
        .gather_nd_tile(o, col_start, tile_cols, p_nlev, n_inner, &mut sc.p_row);
    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let p_col = &sc.p_row[lj * p_nlev..(lj + 1) * p_nlev];
        let status = if ctx.is_full {
            prepare_nd_full_col(p_col, nlev, ctx.skipna, &mut sc.nd)?
        } else {
            prepare_nd_half_col(p_col, nlev, ctx.skipna, &mut sc.nd)?
        };
        if matches!(status, NdColStatus::AllMasked) {
            out_seg.set_f64(lj, f64::NAN);
            continue;
        }
        let ps_j = ctx.ps.map(|s| s[j]);
        if (ctx.has_bounds || ps_j.is_some())
            && compute_pressure_weights_inplace(
                &sc.nd.p_lo,
                &sc.nd.p_hi,
                ctx.is_full,
                ctx.p_top,
                ctx.p_bottom,
                ps_j,
                j,
                &mut sc.nd.dp,
            )
            .is_none()
        {
            out_seg.set_f64(lj, f64::NAN);
            continue;
        }
        let mut sum = 0.0_f64;
        let mut any = 0_u8;
        let mut any_pos = false;
        let mut nan_hit = 0_u8;
        for (k, &wk) in sc.nd.dp.iter().enumerate().take(nlev) {
            if !wk.is_finite() {
                if !ctx.skipna {
                    nan_hit = 1;
                    break;
                }
                continue;
            }
            if wk > 0.0 {
                any_pos = true;
                let v = ctx
                    .values
                    .get_f64((o * nlev + k) * n_inner + col_start + lj);
                if !step_scalar_layer(v, wk, ctx.skipna, &mut sum, &mut any, &mut nan_hit) {
                    break;
                }
            }
        }
        let res = if nan_hit != 0 || (ctx.skipna && any_pos && any == 0) {
            f64::NAN
        } else {
            finalize_scalar(sum, ctx.divide_by_g, ctx.rg)
        };
        out_seg.set_f64(lj, res);
    }
    Ok(())
}

/// Core generic strided column integral `(1/g) * integral_{p_top}^{p_bottom} X dp`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral_strided<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
) -> Result<Vec<T>> {
    column_integral_strided_with_constants(
        values,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        config,
        &ThermodynamicConstants::default(),
    )
}

/// Core generic strided column integral `(1/g) * integral_{p_top}^{p_bottom} X dp` with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let thermo = constants.into_effective_custom()?;
    let out = column_integral_strided_core(
        FloatSlice::from_slice(values),
        n_outer,
        nlev,
        n_inner,
        ColVerticalCoord::from_coord(coord),
        p_top,
        p_bottom,
        config,
        thermo,
        ColOutBuf::zeroed::<T>,
    )?;
    out.into_vec()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn column_integral_strided_core(
    values: FloatSlice<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: ColVerticalCoord<'_>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    thermo: CustomThermo,
    alloc_out: fn(usize) -> ColOutBuf,
) -> Result<ColOutBuf> {
    let rg = thermo.g();
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, values.len(), "column_integral")?;
    validate_bound_pair(p_top, p_bottom, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok(alloc_out(0));
    }

    let mut out = alloc_out(ncol);
    let divide_by_g = config.divide_by_g;
    let skipna = config.skipna;
    let has_bounds = !p_top.is_none() || !p_bottom.is_none();

    match coord {
        ColVerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridPrecomp::new(ak, bk, nlev, ps, ncol, thermo.top_pressure())?;
            let ctx = ColHybCtx {
                values,
                hyb: &hyb,
                ps,
                p_top,
                p_bottom,
                nlev,
                n_inner,
                has_bounds,
                skipna,
                divide_by_g,
                rg,
            };
            if n_inner == 1 {
                run_scalar_1d_tiles(
                    &mut out,
                    ncol,
                    nlev,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, 0),
                    run_col_hyb_1d_tile,
                )?;
            } else {
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                run_scalar_strided_tiles(
                    &mut out,
                    n_outer,
                    nlev,
                    n_inner,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, strided_tile),
                    run_col_hyb_strided_tile,
                )?;
            }
            Ok(out)
        }

        ColVerticalCoord::HalfPressures {
            p_half,
            is_1d: true,
            ps,
        }
        | ColVerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: true,
            ps,
        } => {
            let is_full = matches!(coord, ColVerticalCoord::FullPressures { .. });
            let p1d = prepare_1d_pressure_coord(p_half, is_full, ps, ncol, nlev, p_top, p_bottom)?;

            if let Some((weights, (k_start, k_end))) = p1d.fast_weights(has_bounds, ps.is_some()) {
                if p1d.scalar_bounds_nan {
                    out.fill_nan();
                    return Ok(out);
                }
                let ctx = ColP1dFastCtx {
                    values,
                    weights,
                    k_start,
                    k_end,
                    nlev,
                    n_inner,
                    skipna,
                    divide_by_g,
                    rg,
                };
                if n_inner == 1 {
                    run_scalar_1d_tiles(
                        &mut out,
                        ncol,
                        nlev,
                        &ctx,
                        || IntegralScratch::new(nlev, false, false, 0),
                        run_col_p1d_fast_1d_tile,
                    )?;
                } else {
                    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                    run_scalar_strided_tiles(
                        &mut out,
                        n_outer,
                        nlev,
                        n_inner,
                        &ctx,
                        || IntegralScratch::new(nlev, false, false, strided_tile),
                        run_col_p1d_fast_strided_tile,
                    )?;
                }
                return Ok(out);
            }

            let ctx = ColP1dGenCtx {
                values,
                p1d: &p1d,
                is_full,
                ps,
                p_top,
                p_bottom,
                nlev,
                n_inner,
                skipna,
                divide_by_g,
                rg,
            };
            if n_inner == 1 {
                run_scalar_1d_tiles(
                    &mut out,
                    ncol,
                    nlev,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, 0),
                    run_col_p1d_gen_1d_tile,
                )?;
            } else {
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                run_scalar_strided_tiles(
                    &mut out,
                    n_outer,
                    nlev,
                    n_inner,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, strided_tile),
                    run_col_p1d_gen_strided_tile,
                )?;
            }
            Ok(out)
        }

        ColVerticalCoord::HalfPressures {
            p_half,
            is_1d: false,
            ps,
        }
        | ColVerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: false,
            ps,
        } => {
            let is_full = matches!(coord, ColVerticalCoord::FullPressures { .. });
            let p_nlev = validate_nd_pressure_coord(p_half, is_full, ps, ncol, nlev)?;

            let ctx = ColNdCtx {
                values,
                p_half,
                is_full,
                p_nlev,
                ps,
                p_top,
                p_bottom,
                nlev,
                n_inner,
                has_bounds,
                skipna,
                divide_by_g,
                rg,
            };
            if n_inner == 1 {
                run_scalar_1d_tiles(
                    &mut out,
                    ncol,
                    nlev,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, 0),
                    run_col_nd_1d_tile,
                )?;
            } else {
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                run_scalar_strided_tiles(
                    &mut out,
                    n_outer,
                    nlev,
                    n_inner,
                    &ctx,
                    || IntegralScratch::new(nlev, true, !is_full, strided_tile),
                    run_col_nd_strided_tile,
                )?;
            }
            Ok(out)
        }
    }
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`column_integral_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
) -> Result<Vec<T>> {
    column_integral_strided(values, ncol, nlev, 1, coord, p_top, p_bottom, config)
}

/// Fused Total Column Water Vapor `TCWV = (1/g) * integral q dp` [`kg m-2`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv_strided<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<Vec<T>> {
    column_integral_strided(
        q,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        ColumnIntegralConfig {
            divide_by_g: true,
            skipna,
        },
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_tcwv_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<Vec<T>> {
    diagnose_tcwv_strided(q, ncol, nlev, 1, coord, p_top, p_bottom, skipna)
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`column_integral_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    column_integral_strided_with_constants(
        values, ncol, nlev, 1, coord, p_top, p_bottom, config, constants,
    )
}

/// Fused Total Column Water Vapor `TCWV = (1/g) * integral q dp` [`kg m-2`] with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    column_integral_strided_with_constants(
        q,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        ColumnIntegralConfig {
            divide_by_g: true,
            skipna,
        },
        constants,
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_tcwv_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    diagnose_tcwv_strided_with_constants(
        q, ncol, nlev, 1, coord, p_top, p_bottom, skipna, constants,
    )
}

#[inline]
fn write_ivt_tile(
    su_seg: &mut ColOutMut<'_>,
    sv_seg: &mut ColOutMut<'_>,
    sm_seg: &mut ColOutMut<'_>,
    acc0: &[f64],
    acc1: &[f64],
    rg: f64,
) {
    match (su_seg, sv_seg, sm_seg) {
        (ColOutMut::F64(du), ColOutMut::F64(dv), ColOutMut::F64(dm)) => {
            for lj in 0..acc0.len() {
                let iu = acc0[lj] / rg;
                let iv = acc1[lj] / rg;
                du[lj] = iu;
                dv[lj] = iv;
                dm[lj] = iu.hypot(iv);
            }
        }
        (ColOutMut::F32(du), ColOutMut::F32(dv), ColOutMut::F32(dm)) => {
            for lj in 0..acc0.len() {
                let iu = acc0[lj] / rg;
                let iv = acc1[lj] / rg;
                du[lj] = iu as f32;
                dv[lj] = iv as f32;
                dm[lj] = iu.hypot(iv) as f32;
            }
        }
        _ => unreachable!("mismatched IVT output buffer types"),
    }
}

struct IvtHybCtx<'a> {
    q: FloatSlice<'a>,
    u: FloatSlice<'a>,
    v: FloatSlice<'a>,
    hyb: &'a HybridPrecomp<'a>,
    ps: &'a [f64],
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    nlev: usize,
    n_inner: usize,
    has_bounds: bool,
    skipna: bool,
    rg: f64,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_ivt_coupled_col(
    q: FloatSlice<'_>,
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    nlev: usize,
    n_inner: usize,
    o: usize,
    col_start: usize,
    lj: usize,
    k_start: usize,
    k_end: usize,
    skipna: bool,
    weight_at: impl Fn(usize) -> f64,
) -> (f64, f64) {
    let mut su = 0.0_f64;
    let mut sv = 0.0_f64;
    let mut any = false;
    let mut any_pos = false;
    let mut nan_hit = false;
    let col_base = if n_inner == 1 {
        (col_start + lj) * nlev
    } else {
        o * nlev * n_inner + col_start + lj
    };
    for k in k_start..k_end {
        let w = weight_at(k);
        if w > 0.0 {
            any_pos = true;
            let idx = col_base + k * n_inner;
            if !step_ivt_coupled_layer(
                q.get_f64(idx),
                u.get_f64(idx),
                v.get_f64(idx),
                w,
                skipna,
                &mut su,
                &mut sv,
                &mut any,
                &mut nan_hit,
            ) {
                break;
            }
        }
    }
    if nan_hit || (skipna && any_pos && !any) {
        (f64::NAN, f64::NAN)
    } else {
        (su, sv)
    }
}

#[inline(never)]
fn run_ivt_hyb_1d_tile(
    ctx: &IvtHybCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    cu: &mut ColOutMut<'_>,
    cv: &mut ColOutMut<'_>,
    cm: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let da = &ctx.hyb.da;
    let db = &ctx.hyb.db;
    let tile_cols = cu.len();
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let ps_j = ctx.ps[j];
        let off = j * nlev;
        let qf = ctx.q.read_slice_f64(off, nlev, &mut sc.buf0);
        let uf = ctx.u.read_slice_f64(off, nlev, &mut sc.buf1);
        let vf = ctx.v.read_slice_f64(off, nlev, &mut sc.buf2);

        if !ctx.has_bounds {
            let mut su = 0.0_f64;
            let mut sv = 0.0_f64;
            for k in 0..nlev {
                let wq = qf[k] * (da[k] + db[k] * ps_j);
                su += wq * uf[k];
                sv += wq * vf[k];
            }
            if !su.is_finite() || !sv.is_finite() {
                (su, sv) = eval_ivt_coupled_col(
                    ctx.q,
                    ctx.u,
                    ctx.v,
                    nlev,
                    1,
                    0,
                    col_start,
                    lj,
                    0,
                    nlev,
                    ctx.skipna,
                    |k| da[k] + db[k] * ps_j,
                );
            }
            write_ivt_col(cu, cv, cm, lj, su, sv, ctx.rg);
        } else {
            let Some((et, eb, _)) =
                resolve_hyb_col_bounds(ctx.hyb, nlev, ps_j, ctx.p_top, ctx.p_bottom, j)
            else {
                write_ivt_nan(cu, cv, cm, lj);
                continue;
            };
            let mut su = 0.0_f64;
            let mut sv = 0.0_f64;
            let mut any = false;
            let mut nan_hit = false;
            for k in 0..nlev {
                let (lo, hi) = ctx.hyb.layer_bounds(k, ps_j);
                let w = layer_overlap(lo, hi, et, eb);
                if !step_ivt_coupled_layer(
                    qf[k],
                    uf[k],
                    vf[k],
                    w,
                    ctx.skipna,
                    &mut su,
                    &mut sv,
                    &mut any,
                    &mut nan_hit,
                ) {
                    break;
                }
            }
            if nan_hit || (ctx.skipna && !any && et < eb) {
                write_ivt_nan(cu, cv, cm, lj);
            } else {
                write_ivt_col(cu, cv, cm, lj, su, sv, ctx.rg);
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn run_ivt_hyb_strided_tile(
    ctx: &IvtHybCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    su_seg: &mut ColOutMut<'_>,
    sv_seg: &mut ColOutMut<'_>,
    sm_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = su_seg.len();
    let ps_row = &ctx.ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let da = &ctx.hyb.da;
    let db = &ctx.hyb.db;
    let ak = ctx.hyb.ak;
    let bk = ctx.hyb.bk;
    let base = o * nlev * n_inner + col_start;

    if !ctx.has_bounds {
        sc.acc0[..tile_cols].fill(0.0);
        sc.acc1[..tile_cols].fill(0.0);
        for k in 0..nlev {
            let da_k = da[k];
            let db_k = db[k];
            let off = base + k * n_inner;
            let qf = ctx.q.read_slice_f64(off, tile_cols, &mut sc.buf0);
            let uf = ctx.u.read_slice_f64(off, tile_cols, &mut sc.buf1);
            let vf = ctx.v.read_slice_f64(off, tile_cols, &mut sc.buf2);
            for lj in 0..tile_cols {
                let wq = qf[lj] * (da_k + db_k * ps_row[lj]);
                sc.acc0[lj] += wq * uf[lj];
                sc.acc1[lj] += wq * vf[lj];
            }
        }
        for lj in 0..tile_cols {
            if !sc.acc0[lj].is_finite() || !sc.acc1[lj].is_finite() {
                let ps_j = ps_row[lj];
                (sc.acc0[lj], sc.acc1[lj]) = eval_ivt_coupled_col(
                    ctx.q,
                    ctx.u,
                    ctx.v,
                    nlev,
                    n_inner,
                    o,
                    col_start,
                    lj,
                    0,
                    nlev,
                    ctx.skipna,
                    |k| da[k] + db[k] * ps_j,
                );
            }
        }
        write_ivt_tile(
            su_seg,
            sv_seg,
            sm_seg,
            &sc.acc0[..tile_cols],
            &sc.acc1[..tile_cols],
            ctx.rg,
        );
    } else {
        for lj in 0..tile_cols {
            let j = o * n_inner + col_start + lj;
            if let Some((et, eb, _)) =
                resolve_hyb_col_bounds(ctx.hyb, nlev, ps_row[lj], ctx.p_top, ctx.p_bottom, j)
            {
                sc.et_tile[lj] = et;
                sc.eb_tile[lj] = eb;
                sc.col_valid[lj] = true;
                sc.acc0[lj] = 0.0;
                sc.acc1[lj] = 0.0;
                sc.acc2[lj] = 0.0;
            } else {
                sc.col_valid[lj] = false;
                sc.acc0[lj] = f64::NAN;
                sc.acc1[lj] = f64::NAN;
            }
        }
        for k in 0..nlev {
            let a0 = ak[k];
            let b0 = bk[k];
            let a1 = ak[k + 1];
            let b1 = bk[k + 1];
            let off = base + k * n_inner;
            let qf = ctx.q.read_slice_f64(off, tile_cols, &mut sc.buf0);
            let uf = ctx.u.read_slice_f64(off, tile_cols, &mut sc.buf1);
            let vf = ctx.v.read_slice_f64(off, tile_cols, &mut sc.buf2);
            for lj in 0..tile_cols {
                if !sc.col_valid[lj] {
                    continue;
                }
                let ps_j = ps_row[lj];
                let p0 = a0 + b0 * ps_j;
                let p1 = a1 + b1 * ps_j;
                let (lo, hi) = if !ctx.hyb.reversed {
                    (p0, p1)
                } else {
                    (p1, p0)
                };
                let w = layer_overlap(lo, hi, sc.et_tile[lj], sc.eb_tile[lj]);
                if w > 0.0 {
                    let qk = qf[lj];
                    let uk = uf[lj];
                    let vk = vf[lj];
                    if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                        let wq = qk * w;
                        sc.acc0[lj] += wq * uk;
                        sc.acc1[lj] += wq * vk;
                        sc.acc2[lj] += 1.0;
                    } else if !ctx.skipna {
                        sc.acc0[lj] = f64::NAN;
                        sc.acc1[lj] = f64::NAN;
                        sc.col_valid[lj] = false;
                    }
                }
            }
        }
        for lj in 0..tile_cols {
            if ctx.skipna
                && sc.col_valid[lj]
                && sc.acc2[lj] == 0.0
                && sc.et_tile[lj] < sc.eb_tile[lj]
            {
                write_ivt_nan(su_seg, sv_seg, sm_seg, lj);
            } else {
                write_ivt_col(su_seg, sv_seg, sm_seg, lj, sc.acc0[lj], sc.acc1[lj], ctx.rg);
            }
        }
    }
    Ok(())
}

struct IvtP1dFastCtx<'a> {
    q: FloatSlice<'a>,
    u: FloatSlice<'a>,
    v: FloatSlice<'a>,
    weights: &'a [f64],
    k_start: usize,
    k_end: usize,
    nlev: usize,
    n_inner: usize,
    skipna: bool,
    rg: f64,
}

#[inline(never)]
fn run_ivt_p1d_fast_1d_tile(
    ctx: &IvtP1dFastCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    cu: &mut ColOutMut<'_>,
    cv: &mut ColOutMut<'_>,
    cm: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let weights = ctx.weights;
    for lj in 0..cu.len() {
        let j = col_start + lj;
        let off = j * nlev;
        let qf = ctx.q.read_slice_f64(off, nlev, &mut sc.buf0);
        let uf = ctx.u.read_slice_f64(off, nlev, &mut sc.buf1);
        let vf = ctx.v.read_slice_f64(off, nlev, &mut sc.buf2);
        let mut su = 0.0_f64;
        let mut sv = 0.0_f64;
        for k in ctx.k_start..ctx.k_end {
            let wq = qf[k] * weights[k];
            su += wq * uf[k];
            sv += wq * vf[k];
        }
        if !su.is_finite() || !sv.is_finite() {
            (su, sv) = eval_ivt_coupled_col(
                ctx.q,
                ctx.u,
                ctx.v,
                nlev,
                1,
                0,
                col_start,
                lj,
                ctx.k_start,
                ctx.k_end,
                ctx.skipna,
                |k| weights[k],
            );
        }
        write_ivt_col(cu, cv, cm, lj, su, sv, ctx.rg);
    }
    Ok(())
}

#[inline(never)]
fn run_ivt_p1d_fast_strided_tile(
    ctx: &IvtP1dFastCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    su_seg: &mut ColOutMut<'_>,
    sv_seg: &mut ColOutMut<'_>,
    sm_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let weights = ctx.weights;
    let tile_cols = su_seg.len();
    sc.acc0[..tile_cols].fill(0.0);
    sc.acc1[..tile_cols].fill(0.0);
    let base = o * nlev * n_inner + col_start;
    for (k, &wk) in weights.iter().enumerate().take(ctx.k_end).skip(ctx.k_start) {
        if wk == 0.0 {
            continue;
        }
        let off = base + k * n_inner;
        let qf = ctx.q.read_slice_f64(off, tile_cols, &mut sc.buf0);
        let uf = ctx.u.read_slice_f64(off, tile_cols, &mut sc.buf1);
        let vf = ctx.v.read_slice_f64(off, tile_cols, &mut sc.buf2);
        for lj in 0..tile_cols {
            let wq = qf[lj] * wk;
            sc.acc0[lj] += wq * uf[lj];
            sc.acc1[lj] += wq * vf[lj];
        }
    }
    for lj in 0..tile_cols {
        if !sc.acc0[lj].is_finite() || !sc.acc1[lj].is_finite() {
            (sc.acc0[lj], sc.acc1[lj]) = eval_ivt_coupled_col(
                ctx.q,
                ctx.u,
                ctx.v,
                nlev,
                n_inner,
                o,
                col_start,
                lj,
                ctx.k_start,
                ctx.k_end,
                ctx.skipna,
                |k| weights[k],
            );
        }
    }
    write_ivt_tile(
        su_seg,
        sv_seg,
        sm_seg,
        &sc.acc0[..tile_cols],
        &sc.acc1[..tile_cols],
        ctx.rg,
    );
    Ok(())
}

struct IvtP1dGenCtx<'a> {
    q: FloatSlice<'a>,
    u: FloatSlice<'a>,
    v: FloatSlice<'a>,
    p1d: &'a Pressure1D,
    is_full: bool,
    ps: Option<&'a [f64]>,
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    nlev: usize,
    n_inner: usize,
    skipna: bool,
    rg: f64,
}

#[inline(never)]
fn run_ivt_p1d_gen_strided_tile(
    ctx: &IvtP1dGenCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    su_seg: &mut ColOutMut<'_>,
    sv_seg: &mut ColOutMut<'_>,
    sm_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = su_seg.len();
    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let ps_j = ctx.ps.map(|s| s[j]);
        if compute_pressure_weights_inplace(
            &ctx.p1d.p_lo,
            &ctx.p1d.p_hi,
            ctx.is_full,
            ctx.p_top,
            ctx.p_bottom,
            ps_j,
            j,
            &mut sc.nd.dp,
        )
        .is_none()
        {
            write_ivt_nan(su_seg, sv_seg, sm_seg, lj);
            continue;
        }
        let mut su = 0.0_f64;
        let mut sv = 0.0_f64;
        let mut any = false;
        let mut any_pos = false;
        let mut nan_hit = false;
        for (k, &wk) in sc.nd.dp.iter().enumerate().take(nlev) {
            if wk > 0.0 {
                any_pos = true;
                let idx = (o * nlev + k) * n_inner + col_start + lj;
                if !step_ivt_coupled_layer(
                    ctx.q.get_f64(idx),
                    ctx.u.get_f64(idx),
                    ctx.v.get_f64(idx),
                    wk,
                    ctx.skipna,
                    &mut su,
                    &mut sv,
                    &mut any,
                    &mut nan_hit,
                ) {
                    break;
                }
            }
        }
        if nan_hit || (ctx.skipna && any_pos && !any) {
            write_ivt_nan(su_seg, sv_seg, sm_seg, lj);
        } else {
            write_ivt_col(su_seg, sv_seg, sm_seg, lj, su, sv, ctx.rg);
        }
    }
    Ok(())
}

struct IvtNdCtx<'a> {
    q: FloatSlice<'a>,
    u: FloatSlice<'a>,
    v: FloatSlice<'a>,
    p_half: FloatSlice<'a>,
    is_full: bool,
    p_nlev: usize,
    ps: Option<&'a [f64]>,
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    nlev: usize,
    n_inner: usize,
    has_bounds: bool,
    skipna: bool,
    rg: f64,
}

#[inline(never)]
fn run_ivt_nd_strided_tile(
    ctx: &IvtNdCtx<'_>,
    sc: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    su_seg: &mut ColOutMut<'_>,
    sv_seg: &mut ColOutMut<'_>,
    sm_seg: &mut ColOutMut<'_>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let p_nlev = ctx.p_nlev;
    let tile_cols = su_seg.len();
    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let p_col: &[f64] = if n_inner == 1 {
            ctx.p_half.read_slice_f64(j * p_nlev, p_nlev, &mut sc.buf3)
        } else {
            for k in 0..p_nlev {
                sc.p_col_tmp[k] = ctx
                    .p_half
                    .get_f64((o * p_nlev + k) * n_inner + col_start + lj);
            }
            &sc.p_col_tmp
        };
        let status = if ctx.is_full {
            prepare_nd_full_col(p_col, nlev, ctx.skipna, &mut sc.nd)?
        } else {
            prepare_nd_half_col(p_col, nlev, ctx.skipna, &mut sc.nd)?
        };
        if matches!(status, NdColStatus::AllMasked) {
            write_ivt_nan(su_seg, sv_seg, sm_seg, lj);
            continue;
        }
        let ps_j = ctx.ps.map(|s| s[j]);
        if (ctx.has_bounds || ps_j.is_some())
            && compute_pressure_weights_inplace(
                &sc.nd.p_lo,
                &sc.nd.p_hi,
                ctx.is_full,
                ctx.p_top,
                ctx.p_bottom,
                ps_j,
                j,
                &mut sc.nd.dp,
            )
            .is_none()
        {
            write_ivt_nan(su_seg, sv_seg, sm_seg, lj);
            continue;
        }
        let mut su = 0.0_f64;
        let mut sv = 0.0_f64;
        let mut any = false;
        let mut any_pos = false;
        let mut nan_hit = false;
        for (k, &wk) in sc.nd.dp.iter().enumerate().take(nlev) {
            if !wk.is_finite() {
                if !ctx.skipna {
                    nan_hit = true;
                    break;
                }
                continue;
            }
            if wk > 0.0 {
                any_pos = true;
                let idx = (o * nlev + k) * n_inner + col_start + lj;
                if !step_ivt_coupled_layer(
                    ctx.q.get_f64(idx),
                    ctx.u.get_f64(idx),
                    ctx.v.get_f64(idx),
                    wk,
                    ctx.skipna,
                    &mut su,
                    &mut sv,
                    &mut any,
                    &mut nan_hit,
                ) {
                    break;
                }
            }
        }
        if nan_hit || (ctx.skipna && any_pos && !any) {
            write_ivt_nan(su_seg, sv_seg, sm_seg, lj);
        } else {
            write_ivt_col(su_seg, sv_seg, sm_seg, lj, su, sv, ctx.rg);
        }
    }
    Ok(())
}

/// Fused single-pass Integrated Vapor Transport `(ivt_u, ivt_v, ivt)` [`kg m-1 s-1`]
/// in ONE pass over `(q, u, v)` with zero intermediate 3D `q*u` / `q*v` buffers.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt_strided<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    diagnose_ivt_strided_with_constants(
        q,
        u,
        v,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        skipna,
        &ThermodynamicConstants::default(),
    )
}

/// Fused single-pass Integrated Vapor Transport with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    let thermo = constants.into_effective_custom()?;
    let (out_u, out_v, out_mag) = diagnose_ivt_strided_core(
        FloatSlice::from_slice(q),
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        n_outer,
        nlev,
        n_inner,
        ColVerticalCoord::from_coord(coord),
        p_top,
        p_bottom,
        skipna,
        thermo,
        ColOutBuf::zeroed::<T>,
    )?;
    Ok((out_u.into_vec()?, out_v.into_vec()?, out_mag.into_vec()?))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_ivt_strided_core(
    q: FloatSlice<'_>,
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: ColVerticalCoord<'_>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    thermo: CustomThermo,
    alloc_out: fn(usize) -> ColOutBuf,
) -> Result<(ColOutBuf, ColOutBuf, ColOutBuf)> {
    let rg = thermo.g();
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, q.len(), "diagnose_ivt (q)")?;
    if u.len() != q.len() {
        return Err(FullposError::DimensionMismatch {
            expected: format!("u len {}", q.len()),
            actual: u.len().to_string(),
        });
    }
    if v.len() != q.len() {
        return Err(FullposError::DimensionMismatch {
            expected: format!("v len {}", q.len()),
            actual: v.len().to_string(),
        });
    }
    validate_bound_pair(p_top, p_bottom, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok((alloc_out(0), alloc_out(0), alloc_out(0)));
    }

    let mut out_u = alloc_out(ncol);
    let mut out_v = alloc_out(ncol);
    let mut out_mag = alloc_out(ncol);
    let has_bounds = !p_top.is_none() || !p_bottom.is_none();

    match coord {
        ColVerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridPrecomp::new(ak, bk, nlev, ps, ncol, thermo.top_pressure())?;
            let ctx = IvtHybCtx {
                q,
                u,
                v,
                hyb: &hyb,
                ps,
                p_top,
                p_bottom,
                nlev,
                n_inner,
                has_bounds,
                skipna,
                rg,
            };
            if n_inner == 1 {
                run_ivt_1d_tiles(
                    &mut out_u,
                    &mut out_v,
                    &mut out_mag,
                    ncol,
                    nlev,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, 0),
                    run_ivt_hyb_1d_tile,
                )?;
            } else {
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                run_ivt_strided_tiles(
                    &mut out_u,
                    &mut out_v,
                    &mut out_mag,
                    n_outer,
                    nlev,
                    n_inner,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, strided_tile),
                    run_ivt_hyb_strided_tile,
                )?;
            }
            Ok((out_u, out_v, out_mag))
        }

        ColVerticalCoord::HalfPressures {
            p_half,
            is_1d: true,
            ps,
        }
        | ColVerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: true,
            ps,
        } => {
            let is_full = matches!(coord, ColVerticalCoord::FullPressures { .. });
            let p1d = prepare_1d_pressure_coord(p_half, is_full, ps, ncol, nlev, p_top, p_bottom)?;

            if let Some((weights, (k_start, k_end))) = p1d.fast_weights(has_bounds, ps.is_some()) {
                if p1d.scalar_bounds_nan {
                    out_u.fill_nan();
                    out_v.fill_nan();
                    out_mag.fill_nan();
                    return Ok((out_u, out_v, out_mag));
                }

                let ctx = IvtP1dFastCtx {
                    q,
                    u,
                    v,
                    weights,
                    k_start,
                    k_end,
                    nlev,
                    n_inner,
                    skipna,
                    rg,
                };
                if n_inner == 1 {
                    run_ivt_1d_tiles(
                        &mut out_u,
                        &mut out_v,
                        &mut out_mag,
                        ncol,
                        nlev,
                        &ctx,
                        || IntegralScratch::new(nlev, false, false, 0),
                        run_ivt_p1d_fast_1d_tile,
                    )?;
                } else {
                    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                    run_ivt_strided_tiles(
                        &mut out_u,
                        &mut out_v,
                        &mut out_mag,
                        n_outer,
                        nlev,
                        n_inner,
                        &ctx,
                        || IntegralScratch::new(nlev, false, false, strided_tile),
                        run_ivt_p1d_fast_strided_tile,
                    )?;
                }
                return Ok((out_u, out_v, out_mag));
            }

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let ctx = IvtP1dGenCtx {
                q,
                u,
                v,
                p1d: &p1d,
                is_full,
                ps,
                p_top,
                p_bottom,
                nlev,
                n_inner,
                skipna,
                rg,
            };
            run_ivt_strided_tiles(
                &mut out_u,
                &mut out_v,
                &mut out_mag,
                n_outer,
                nlev,
                n_inner,
                &ctx,
                || IntegralScratch::new(nlev, false, false, strided_tile),
                run_ivt_p1d_gen_strided_tile,
            )?;
            Ok((out_u, out_v, out_mag))
        }

        ColVerticalCoord::HalfPressures {
            p_half,
            is_1d: false,
            ps,
        }
        | ColVerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: false,
            ps,
        } => {
            let is_full = matches!(coord, ColVerticalCoord::FullPressures { .. });
            let p_nlev = validate_nd_pressure_coord(p_half, is_full, ps, ncol, nlev)?;

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let ctx = IvtNdCtx {
                q,
                u,
                v,
                p_half,
                is_full,
                p_nlev,
                ps,
                p_top,
                p_bottom,
                nlev,
                n_inner,
                has_bounds,
                skipna,
                rg,
            };
            run_ivt_strided_tiles(
                &mut out_u,
                &mut out_v,
                &mut out_mag,
                n_outer,
                nlev,
                n_inner,
                &ctx,
                || IntegralScratch::new(nlev, true, !is_full, strided_tile),
                run_ivt_nd_strided_tile,
            )?;
            Ok((out_u, out_v, out_mag))
        }
    }
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_ivt_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    diagnose_ivt_strided(q, u, v, ncol, nlev, 1, coord, p_top, p_bottom, skipna)
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_ivt_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    diagnose_ivt_strided_with_constants(
        q, u, v, ncol, nlev, 1, coord, p_top, p_bottom, skipna, constants,
    )
}

#[inline]
fn fill_nan_opt(opt: &mut Option<ColOutBuf>) {
    if let Some(buf) = opt.as_mut() {
        buf.fill_nan();
    }
}

#[inline]
fn next_opt_col_chunk<'a>(
    chunks: &mut Option<std::vec::IntoIter<ColOutMut<'a>>>,
    label: &str,
) -> Result<Option<ColOutMut<'a>>> {
    chunks
        .as_mut()
        .map(|it| {
            it.next().ok_or_else(|| {
                FullposError::InvalidArgument(format!("missing {label} output chunk"))
            })
        })
        .transpose()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_energy_1d_tiles<C: Sync, S: Send>(
    out_dse: &mut ColOutBuf,
    out_mse: &mut Option<ColOutBuf>,
    out_ke: &mut Option<ColOutBuf>,
    ncol: usize,
    nlev: usize,
    ctx: &C,
    init_sc: impl Fn() -> S + Send + Sync,
    run_tile: fn(
        &C,
        &mut S,
        usize,
        &mut ColOutMut<'_>,
        &mut Option<ColOutMut<'_>>,
        &mut Option<ColOutMut<'_>>,
    ),
) -> Result<()> {
    if should_parallelize(ncol * nlev) {
        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
        let d_chunks = out_dse.as_mut().into_chunks(vertical_tile);
        let mut m_chunks = out_mse
            .as_mut()
            .map(|b| b.as_mut().into_chunks(vertical_tile).into_iter());
        let mut k_chunks = out_ke
            .as_mut()
            .map(|b| b.as_mut().into_chunks(vertical_tile).into_iter());
        let mut tiles: Vec<(
            usize,
            ColOutMut<'_>,
            Option<ColOutMut<'_>>,
            Option<ColOutMut<'_>>,
        )> = Vec::with_capacity(d_chunks.len());
        for (t, cd) in d_chunks.into_iter().enumerate() {
            let cm = next_opt_col_chunk(&mut m_chunks, "mse")?;
            let ck = next_opt_col_chunk(&mut k_chunks, "ke")?;
            tiles.push((t * vertical_tile, cd, cm, ck));
        }
        par_for_each_vec_with_scratch(
            tiles,
            true,
            init_sc,
            |(col_start, mut cd, mut cm, mut ck), sc| {
                run_tile(ctx, sc, col_start, &mut cd, &mut cm, &mut ck);
            },
        );
    } else {
        let mut sc = init_sc();
        let mut cm = out_mse.as_mut().map(ColOutBuf::as_mut);
        let mut ck = out_ke.as_mut().map(ColOutBuf::as_mut);
        run_tile(ctx, &mut sc, 0, &mut out_dse.as_mut(), &mut cm, &mut ck);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_energy_strided_tiles<C: Sync, S: Send>(
    out_dse: &mut ColOutBuf,
    out_mse: &mut Option<ColOutBuf>,
    out_ke: &mut Option<ColOutBuf>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ctx: &C,
    init_sc: impl Fn() -> S + Send + Sync,
    run_tile: fn(
        &C,
        &mut S,
        usize,
        usize,
        &mut ColOutMut<'_>,
        &mut Option<ColOutMut<'_>>,
        &mut Option<ColOutMut<'_>>,
    ) -> Result<()>,
) -> Result<()> {
    let ncol = n_outer * n_inner;
    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let d_rows = out_dse.as_mut().into_rows(n_inner);
    let mut m_rows = out_mse
        .as_mut()
        .map(|b| b.as_mut().into_rows(n_inner).into_iter());
    let mut k_rows = out_ke
        .as_mut()
        .map(|b| b.as_mut().into_rows(n_inner).into_iter());

    if should_parallelize(ncol * nlev) {
        let mut tiles: Vec<(
            usize,
            usize,
            ColOutMut<'_>,
            Option<ColOutMut<'_>>,
            Option<ColOutMut<'_>>,
        )> = Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
        for (o, od) in d_rows.into_iter().enumerate() {
            let om = next_opt_col_chunk(&mut m_rows, "mse row")?;
            let ok = next_opt_col_chunk(&mut k_rows, "ke row")?;
            let d_segs = od.into_chunks(strided_tile);
            let mut m_segs = om.map(|s| s.into_chunks(strided_tile).into_iter());
            let mut k_segs = ok.map(|s| s.into_chunks(strided_tile).into_iter());
            for (t_idx, ds) in d_segs.into_iter().enumerate() {
                let ms = next_opt_col_chunk(&mut m_segs, "mse seg")?;
                let ks = next_opt_col_chunk(&mut k_segs, "ke seg")?;
                tiles.push((o, t_idx * strided_tile, ds, ms, ks));
            }
        }
        try_par_for_each_vec_with_scratch(
            tiles,
            true,
            init_sc,
            |(o, col_start, mut ds, mut ms, mut ks), sc| {
                run_tile(ctx, sc, o, col_start, &mut ds, &mut ms, &mut ks)
            },
        )
    } else {
        let mut sc = init_sc();
        for (o, od) in d_rows.into_iter().enumerate() {
            let om = next_opt_col_chunk(&mut m_rows, "mse row")?;
            let ok = next_opt_col_chunk(&mut k_rows, "ke row")?;
            let d_segs = od.into_chunks(strided_tile);
            let mut m_segs = om.map(|s| s.into_chunks(strided_tile).into_iter());
            let mut k_segs = ok.map(|s| s.into_chunks(strided_tile).into_iter());
            for (t_idx, mut ds) in d_segs.into_iter().enumerate() {
                let mut ms = next_opt_col_chunk(&mut m_segs, "mse seg")?;
                let mut ks = next_opt_col_chunk(&mut k_segs, "ke seg")?;
                run_tile(
                    ctx,
                    &mut sc,
                    o,
                    t_idx * strided_tile,
                    &mut ds,
                    &mut ms,
                    &mut ks,
                )?;
            }
        }
        Ok(())
    }
}

struct EnergyHydro4Scratch {
    t4: Row4Buf,
    q4: Row4Buf,
    u4: Row4Buf,
    v4: Row4Buf,
}

impl EnergyHydro4Scratch {
    fn new() -> Self {
        Self {
            t4: Row4Buf::new(),
            q4: Row4Buf::new(),
            u4: Row4Buf::new(),
            v4: Row4Buf::new(),
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_energy_finalized(
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
    lj: usize,
    s_dse: f64,
    any_d: u8,
    nan_d: u8,
    s_mse: f64,
    any_m: u8,
    nan_m: u8,
    s_ke: f64,
    any_k: u8,
    nan_k: u8,
    any_w: bool,
    skipna: bool,
    g: f64,
) {
    write_energy_col(
        sd,
        sm,
        sk,
        lj,
        finalize_energy_val(s_dse, any_d, nan_d, any_w, skipna, g),
        finalize_energy_val(s_mse, any_m, nan_m, any_w, skipna, g),
        finalize_energy_val(s_ke, any_k, nan_k, any_w, skipna, g),
    );
}

#[allow(clippy::too_many_arguments)]
fn eval_explicit_col_skipna(
    t_col: &[f64],
    phi_col: &[f64],
    q_col: Option<&[f64]>,
    u_col: Option<&[f64]>,
    v_col: Option<&[f64]>,
    mut weight_fn: impl FnMut(usize) -> f64,
    skipna: bool,
    thermo: CustomThermo,
) -> (f64, f64, f64) {
    let nlev = t_col.len();
    let has_q = q_col.is_some();
    let has_ke = u_col.is_some() && v_col.is_some();
    let mut s_dse = 0.0_f64;
    let mut s_mse = 0.0_f64;
    let mut s_ke = 0.0_f64;
    let (mut any_d, mut any_m, mut any_k) = (0_u8, 0_u8, 0_u8);
    let (mut nan_d, mut nan_m, mut nan_k) = (0_u8, 0_u8, 0_u8);
    let mut any_w = false;

    for k in 0..nlev {
        let w = weight_fn(k);
        if !w.is_finite() {
            if !skipna {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            continue;
        }
        if w > 0.0 {
            any_w = true;
            let uv = match (u_col, v_col) {
                (Some(uc), Some(vc)) => Some((uc[k], vc[k])),
                _ => None,
            };
            step_energy_layer(
                w,
                t_col[k],
                q_col.map_or(0.0, |qc| qc[k]),
                phi_col[k],
                has_q,
                uv,
                skipna,
                thermo,
                &mut s_dse,
                &mut any_d,
                &mut nan_d,
                if has_q { Some(&mut s_mse) } else { None },
                if has_q { Some(&mut any_m) } else { None },
                if has_q { Some(&mut nan_m) } else { None },
                if has_ke { Some(&mut s_ke) } else { None },
                if has_ke { Some(&mut any_k) } else { None },
                if has_ke { Some(&mut nan_k) } else { None },
            );
        }
    }

    let g = thermo.g();
    (
        finalize_energy_val(s_dse, any_d, nan_d, any_w, skipna, g),
        finalize_energy_val(s_mse, any_m, nan_m, any_w, skipna, g),
        finalize_energy_val(s_ke, any_k, nan_k, any_w, skipna, g),
    )
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn eval_hybrid_hydrostatic_1d_scalar(
    j: usize,
    lj: usize,
    t: FloatSlice<'_>,
    q: Option<FloatSlice<'_>>,
    u: Option<FloatSlice<'_>>,
    v: Option<FloatSlice<'_>>,
    orog: BoundSpec<'_>,
    hyb: &HybridPrecomp<'_>,
    ps: &[f64],
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    has_bounds: bool,
    skipna: bool,
    nlev: usize,
    cdse: &mut ColOutMut<'_>,
    cmse: &mut Option<ColOutMut<'_>>,
    cke: &mut Option<ColOutMut<'_>>,
    thermo: CustomThermo,
) {
    let ps_j = ps[j];
    let off = j * nlev;
    let orog_j = orog.get(j).unwrap_or(0.0);

    let bounds_opt = if has_bounds {
        resolve_hyb_col_bounds(hyb, nlev, ps_j, p_top, p_bottom, j)
    } else {
        Some((0.0, f64::INFINITY, f64::INFINITY))
    };

    let Some((et, eb, _)) = bounds_opt else {
        write_energy_nan(cdse, cmse, cke, lj);
        return;
    };

    if !orog_j.is_finite() {
        write_energy_nan(cdse, cmse, cke, lj);
        return;
    }

    let has_q = q.is_some();
    let has_ke = u.is_some() && v.is_some();
    let mut phi_bot = orog_j;
    let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut any_d, mut any_m, mut any_k) = (0_u8, 0_u8, 0_u8);
    let (mut nan_d, mut nan_m, mut nan_k) = (0_u8, 0_u8, 0_u8);
    let mut any_w = false;

    let mut step = |k: usize| {
        let (p_t, p_b) = hyb.layer_bounds(k, ps_j);
        let (dp, lnpr, alph) = if !hyb.reversed && k < hyb.n_pure_p {
            (hyb.prefix_dp[k], hyb.prefix_lnpr[k], hyb.prefix_alph[k])
        } else {
            let is_top = if !hyb.reversed { k == 0 } else { k == nlev - 1 };
            let (lp, al) =
                eval_gphpre_layer_fast(p_t, p_b, is_top, hyb.has_zero_top, thermo.top_pressure());
            (p_b - p_t, lp, al)
        };
        let tk = t.get_f64(off + k);
        let qk = q.map_or(0.0, |qc| qc.get_f64(off + k));
        let phi_k = if skipna && !tk.is_finite() {
            step_hydrostatic_phi_nan_fallback(
                nlev,
                k,
                hyb.reversed,
                qk,
                has_q,
                lnpr,
                thermo,
                &mut phi_bot,
                &mut |m| t.get_f64(off + m),
                &mut |m| {
                    let (mt, mb) = hyb.layer_bounds(m, ps_j);
                    (0.5 * (mt + mb)).ln()
                },
            )
        } else {
            step_hydrostatic_phi_layer(tk, qk, has_q, lnpr, alph, skipna, thermo, &mut phi_bot)
        };

        let w = if has_bounds {
            layer_overlap(p_t, p_b, et, eb)
        } else {
            dp
        };
        if w > 0.0 {
            any_w = true;
            let uv = match (u, v) {
                (Some(uc), Some(vc)) => Some((uc.get_f64(off + k), vc.get_f64(off + k))),
                _ => None,
            };
            step_energy_layer(
                w,
                tk,
                qk,
                phi_k,
                has_q,
                uv,
                skipna,
                thermo,
                &mut s_dse,
                &mut any_d,
                &mut nan_d,
                if has_q { Some(&mut s_mse) } else { None },
                if has_q { Some(&mut any_m) } else { None },
                if has_q { Some(&mut nan_m) } else { None },
                if has_ke { Some(&mut s_ke) } else { None },
                if has_ke { Some(&mut any_k) } else { None },
                if has_ke { Some(&mut nan_k) } else { None },
            );
        }
    };

    if !hyb.reversed {
        for k in (0..nlev).rev() {
            step(k);
        }
    } else {
        for k in 0..nlev {
            step(k);
        }
    }

    write_energy_finalized(
        cdse,
        cmse,
        cke,
        lj,
        s_dse,
        any_d,
        nan_d,
        s_mse,
        any_m,
        nan_m,
        s_ke,
        any_k,
        nan_k,
        any_w,
        skipna,
        thermo.g(),
    );
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn eval_energy_1d_explicit_exact(
    t: FloatSlice<'_>,
    q: Option<FloatSlice<'_>>,
    phi: FloatSlice<'_>,
    u: Option<FloatSlice<'_>>,
    v: Option<FloatSlice<'_>>,
    weights: &[f64],
    k_start: usize,
    k_end: usize,
    skipna: bool,
    o: usize,
    nlev: usize,
    n_inner: usize,
    col_start: usize,
    lj: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
    thermo: CustomThermo,
) {
    let has_q = q.is_some();
    let has_ke = u.is_some() && v.is_some();
    let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut any_d, mut any_m, mut any_k) = (0_u8, 0_u8, 0_u8);
    let (mut nan_d, mut nan_m, mut nan_k) = (0_u8, 0_u8, 0_u8);
    let mut any_w = false;

    let col_base = if n_inner == 1 {
        (col_start + lj) * nlev
    } else {
        o * nlev * n_inner + col_start + lj
    };
    for (k, &w) in weights.iter().enumerate().take(k_end).skip(k_start) {
        if w > 0.0 {
            any_w = true;
            let idx = col_base + k * n_inner;
            let uv = match (u, v) {
                (Some(us), Some(vs)) => Some((us.get_f64(idx), vs.get_f64(idx))),
                _ => None,
            };
            step_energy_layer(
                w,
                t.get_f64(idx),
                q.map_or(0.0, |qs| qs.get_f64(idx)),
                phi.get_f64(idx),
                has_q,
                uv,
                skipna,
                thermo,
                &mut s_dse,
                &mut any_d,
                &mut nan_d,
                if has_q { Some(&mut s_mse) } else { None },
                if has_q { Some(&mut any_m) } else { None },
                if has_q { Some(&mut nan_m) } else { None },
                if has_ke { Some(&mut s_ke) } else { None },
                if has_ke { Some(&mut any_k) } else { None },
                if has_ke { Some(&mut nan_k) } else { None },
            );
        }
    }

    write_energy_finalized(
        sd,
        sm,
        sk,
        lj,
        s_dse,
        any_d,
        nan_d,
        s_mse,
        any_m,
        nan_m,
        s_ke,
        any_k,
        nan_k,
        any_w,
        skipna,
        thermo.g(),
    );
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn eval_energy_1d_hydro_exact(
    t: FloatSlice<'_>,
    q: Option<FloatSlice<'_>>,
    u: Option<FloatSlice<'_>>,
    v: Option<FloatSlice<'_>>,
    orog: BoundSpec<'_>,
    weights: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    reversed: bool,
    skipna: bool,
    o: usize,
    nlev: usize,
    n_inner: usize,
    col_start: usize,
    lj: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
    thermo: CustomThermo,
) {
    let j = o * n_inner + col_start + lj;
    let orog_j = orog.get(j).unwrap_or(0.0);
    if !orog_j.is_finite() {
        write_energy_nan(sd, sm, sk, lj);
        return;
    }
    let has_q = q.is_some();
    let has_ke = u.is_some() && v.is_some();
    let mut phi_bot = orog_j;
    let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut any_d, mut any_m, mut any_k) = (0_u8, 0_u8, 0_u8);
    let (mut nan_d, mut nan_m, mut nan_k) = (0_u8, 0_u8, 0_u8);
    let mut any_w = false;

    let col_base = if n_inner == 1 {
        j * nlev
    } else {
        o * nlev * n_inner + col_start + lj
    };
    let mut step = |k: usize| {
        let idx = col_base + k * n_inner;
        let tk = t.get_f64(idx);
        let qk = q.map_or(0.0, |qs| qs.get_f64(idx));
        let phi_k = if skipna && !tk.is_finite() {
            step_hydrostatic_phi_nan_fallback(
                nlev,
                k,
                reversed,
                qk,
                has_q,
                lnpr[k],
                thermo,
                &mut phi_bot,
                &mut |m| t.get_f64(col_base + m * n_inner),
                &mut |m| {
                    let mut lnp = 0.0_f64;
                    if !reversed {
                        for i in 0..=m {
                            lnp += lnpr[i];
                        }
                    } else {
                        for i in (m..nlev).rev() {
                            lnp += lnpr[i];
                        }
                    }
                    lnp - 0.5 * lnpr[m]
                },
            )
        } else {
            step_hydrostatic_phi_layer(
                tk,
                qk,
                has_q,
                lnpr[k],
                alph[k],
                skipna,
                thermo,
                &mut phi_bot,
            )
        };
        let w = weights[k];
        if w > 0.0 {
            any_w = true;
            let uv = match (u, v) {
                (Some(us), Some(vs)) => Some((us.get_f64(idx), vs.get_f64(idx))),
                _ => None,
            };
            step_energy_layer(
                w,
                tk,
                qk,
                phi_k,
                has_q,
                uv,
                skipna,
                thermo,
                &mut s_dse,
                &mut any_d,
                &mut nan_d,
                if has_q { Some(&mut s_mse) } else { None },
                if has_q { Some(&mut any_m) } else { None },
                if has_q { Some(&mut nan_m) } else { None },
                if has_ke { Some(&mut s_ke) } else { None },
                if has_ke { Some(&mut any_k) } else { None },
                if has_ke { Some(&mut nan_k) } else { None },
            );
        }
    };

    if !reversed {
        for k in (0..nlev).rev() {
            step(k);
        }
    } else {
        for k in 0..nlev {
            step(k);
        }
    }

    write_energy_finalized(
        sd,
        sm,
        sk,
        lj,
        s_dse,
        any_d,
        nan_d,
        s_mse,
        any_m,
        nan_m,
        s_ke,
        any_k,
        nan_k,
        any_w,
        skipna,
        thermo.g(),
    );
}

struct EnergyHybExplicitCtx<'a> {
    t: FloatSlice<'a>,
    q: Option<FloatSlice<'a>>,
    phi: FloatSlice<'a>,
    u: Option<FloatSlice<'a>>,
    v: Option<FloatSlice<'a>>,
    hyb: &'a HybridPrecomp<'a>,
    ps: &'a [f64],
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    has_bounds: bool,
    has_ke: bool,
    skipna: bool,
    nlev: usize,
    n_inner: usize,
    thermo: CustomThermo,
}

#[inline(never)]
fn run_energy_hyb_explicit_1d_tile(
    ctx: &EnergyHybExplicitCtx<'_>,
    sc: &mut IntegralScratch,
    col_start: usize,
    cdse: &mut ColOutMut<'_>,
    cmse: &mut Option<ColOutMut<'_>>,
    cke: &mut Option<ColOutMut<'_>>,
) {
    let nlev = ctx.nlev;
    let da = &ctx.hyb.da;
    let db = &ctx.hyb.db;
    for lj in 0..cdse.len() {
        let j = col_start + lj;
        let ps_j = ctx.ps[j];
        let off = j * nlev;
        let t_col = ctx.t.read_slice_f64(off, nlev, &mut sc.buf0);
        let phi_col = ctx.phi.read_slice_f64(off, nlev, &mut sc.buf1);
        let q_col = ctx.q.map(|s| s.read_slice_f64(off, nlev, &mut sc.buf2));
        let u_col = ctx.u.map(|s| s.read_slice_f64(off, nlev, &mut sc.buf3));
        let v_col = ctx.v.map(|s| s.read_slice_f64(off, nlev, &mut sc.buf4));

        let bounds_opt = if ctx.has_bounds {
            resolve_hyb_col_bounds(ctx.hyb, nlev, ps_j, ctx.p_top, ctx.p_bottom, j)
        } else {
            Some((0.0, f64::INFINITY, f64::INFINITY))
        };

        let Some((et, eb, _)) = bounds_opt else {
            write_energy_nan(cdse, cmse, cke, lj);
            continue;
        };

        if !ctx.has_bounds {
            let mut s_dse = 0.0_f64;
            let mut s_q = 0.0_f64;
            let mut s_ke = 0.0_f64;
            for k in 0..nlev {
                let w = da[k] + db[k] * ps_j;
                let dse_k = ctx.thermo.cp_dry() * t_col[k] + phi_col[k];
                s_dse += dse_k * w;
                if let Some(qc) = q_col {
                    s_q += qc[k] * w;
                }
                if let (Some(uc), Some(vc)) = (u_col, v_col) {
                    let uk = uc[k];
                    let vk = vc[k];
                    s_ke += 0.5 * (uk * uk + vk * vk) * w;
                }
            }
            if !s_dse.is_finite()
                || (q_col.is_some() && !s_q.is_finite())
                || (ctx.has_ke && !s_ke.is_finite())
            {
                let (d, m, ke_v) = eval_explicit_col_skipna(
                    t_col,
                    phi_col,
                    q_col,
                    u_col,
                    v_col,
                    |k| da[k] + db[k] * ps_j,
                    ctx.skipna,
                    ctx.thermo,
                );
                write_energy_col(cdse, cmse, cke, lj, d, m, ke_v);
            } else {
                write_energy_col(
                    cdse,
                    cmse,
                    cke,
                    lj,
                    s_dse / ctx.thermo.g(),
                    (s_dse + ctx.thermo.lv() * s_q) / ctx.thermo.g(),
                    s_ke / ctx.thermo.g(),
                );
            }
        } else {
            let (d, m, ke_v) = eval_explicit_col_skipna(
                t_col,
                phi_col,
                q_col,
                u_col,
                v_col,
                |k| {
                    let (lo, hi) = ctx.hyb.layer_bounds(k, ps_j);
                    layer_overlap(lo, hi, et, eb)
                },
                ctx.skipna,
                ctx.thermo,
            );
            write_energy_col(cdse, cmse, cke, lj, d, m, ke_v);
        }
    }
}

#[inline(never)]
fn run_energy_hyb_explicit_strided_tile(
    ctx: &EnergyHybExplicitCtx<'_>,
    scratch: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = sd.len();
    let ps_row = &ctx.ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let base = o * nlev * n_inner + col_start;
    let da = &ctx.hyb.da;
    let db = &ctx.hyb.db;
    let ak = ctx.hyb.ak;
    let bk = ctx.hyb.bk;

    if !ctx.has_bounds {
        scratch.acc0[..tile_cols].fill(0.0);
        scratch.acc1[..tile_cols].fill(0.0);
        scratch.acc2[..tile_cols].fill(0.0);
        for k in 0..nlev {
            let da_k = da[k];
            let db_k = db[k];
            let off = base + k * n_inner;
            let tr = ctx.t.read_slice_f64(off, tile_cols, &mut scratch.buf0);
            let pr = ctx.phi.read_slice_f64(off, tile_cols, &mut scratch.buf1);
            for lj in 0..tile_cols {
                let w = da_k + db_k * ps_row[lj];
                scratch.acc0[lj] += (ctx.thermo.cp_dry() * tr[lj] + pr[lj]) * w;
            }
            if let Some(qs) = ctx.q {
                let qr = qs.read_slice_f64(off, tile_cols, &mut scratch.buf2);
                for lj in 0..tile_cols {
                    let w = da_k + db_k * ps_row[lj];
                    scratch.acc1[lj] += qr[lj] * w;
                }
            }
            if let (Some(us), Some(vs)) = (ctx.u, ctx.v) {
                let ur = us.read_slice_f64(off, tile_cols, &mut scratch.buf2);
                let vr = vs.read_slice_f64(off, tile_cols, &mut scratch.buf3);
                for lj in 0..tile_cols {
                    let w = da_k + db_k * ps_row[lj];
                    let uk = ur[lj];
                    let vk = vr[lj];
                    scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * w;
                }
            }
        }
        for lj in 0..tile_cols {
            if !scratch.acc0[lj].is_finite()
                || (sm.is_some() && !scratch.acc1[lj].is_finite())
                || (sk.is_some() && !scratch.acc2[lj].is_finite())
            {
                if ctx.skipna {
                    let ps_j = ps_row[lj];
                    let mut sdse = 0.0_f64;
                    let mut smse = 0.0_f64;
                    let mut ske = 0.0_f64;
                    let (mut ad, mut am, mut ak_f) = (false, false, false);
                    for k in 0..nlev {
                        let idx = (o * nlev + k) * n_inner + col_start + lj;
                        let w = da[k] + db[k] * ps_j;
                        let tk = ctx.t.get_f64(idx);
                        let pk = ctx.phi.get_f64(idx);
                        if tk.is_finite() && pk.is_finite() {
                            sdse += (ctx.thermo.cp_dry() * tk + pk) * w;
                            ad = true;
                            if let Some(qs) = ctx.q {
                                let qk = qs.get_f64(idx);
                                if qk.is_finite() {
                                    smse +=
                                        (ctx.thermo.cp_dry() * tk + pk + ctx.thermo.lv() * qk) * w;
                                    am = true;
                                }
                            }
                        }
                        if let (Some(us), Some(vs)) = (ctx.u, ctx.v) {
                            let uk = us.get_f64(idx);
                            let vk = vs.get_f64(idx);
                            if uk.is_finite() && vk.is_finite() {
                                ske += 0.5 * (uk * uk + vk * vk) * w;
                                ak_f = true;
                            }
                        }
                    }
                    write_energy_col(
                        sd,
                        sm,
                        sk,
                        lj,
                        if ad { sdse / ctx.thermo.g() } else { f64::NAN },
                        if am { smse / ctx.thermo.g() } else { f64::NAN },
                        if ak_f { ske / ctx.thermo.g() } else { f64::NAN },
                    );
                } else {
                    let a0 = scratch.acc0[lj];
                    let a1 = scratch.acc1[lj];
                    let a2 = scratch.acc2[lj];
                    let dse_v = if a0.is_finite() {
                        a0 / ctx.thermo.g()
                    } else {
                        f64::NAN
                    };
                    let mse_v = if a0.is_finite() && a1.is_finite() {
                        (a0 + ctx.thermo.lv() * a1) / ctx.thermo.g()
                    } else {
                        f64::NAN
                    };
                    let ke_v = if a2.is_finite() {
                        a2 / ctx.thermo.g()
                    } else {
                        f64::NAN
                    };
                    write_energy_col(sd, sm, sk, lj, dse_v, mse_v, ke_v);
                }
            } else {
                write_energy_col(
                    sd,
                    sm,
                    sk,
                    lj,
                    scratch.acc0[lj] / ctx.thermo.g(),
                    (scratch.acc0[lj] + ctx.thermo.lv() * scratch.acc1[lj]) / ctx.thermo.g(),
                    scratch.acc2[lj] / ctx.thermo.g(),
                );
            }
        }
        return Ok(());
    }

    // Bounded strided explicit phi
    let has_q = ctx.q.is_some();
    let has_ke = ctx.u.is_some() && ctx.v.is_some();
    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let ps_j = ps_row[lj];
        let Some((et, eb, _)) =
            resolve_hyb_col_bounds(ctx.hyb, nlev, ps_j, ctx.p_top, ctx.p_bottom, j)
        else {
            write_energy_nan(sd, sm, sk, lj);
            continue;
        };
        let mut sdse = 0.0_f64;
        let mut smse = 0.0_f64;
        let mut ske = 0.0_f64;
        let (mut ad, mut am, mut ak_f) = (0_u8, 0_u8, 0_u8);
        let (mut nd, mut nm, mut nk) = (0_u8, 0_u8, 0_u8);
        let mut any_w = false;
        for k in 0..nlev {
            let p0 = ak[k] + bk[k] * ps_j;
            let p1 = ak[k + 1] + bk[k + 1] * ps_j;
            let (lo, hi) = if !ctx.hyb.reversed {
                (p0, p1)
            } else {
                (p1, p0)
            };
            let w = layer_overlap(lo, hi, et, eb);
            if w > 0.0 {
                any_w = true;
                let idx = (o * nlev + k) * n_inner + col_start + lj;
                let uv = match (ctx.u, ctx.v) {
                    (Some(us), Some(vs)) => Some((us.get_f64(idx), vs.get_f64(idx))),
                    _ => None,
                };
                step_energy_layer(
                    w,
                    ctx.t.get_f64(idx),
                    ctx.q.map_or(0.0, |qs| qs.get_f64(idx)),
                    ctx.phi.get_f64(idx),
                    has_q,
                    uv,
                    ctx.skipna,
                    ctx.thermo,
                    &mut sdse,
                    &mut ad,
                    &mut nd,
                    if has_q { Some(&mut smse) } else { None },
                    if has_q { Some(&mut am) } else { None },
                    if has_q { Some(&mut nm) } else { None },
                    if has_ke { Some(&mut ske) } else { None },
                    if has_ke { Some(&mut ak_f) } else { None },
                    if has_ke { Some(&mut nk) } else { None },
                );
            }
        }
        write_energy_finalized(
            sd,
            sm,
            sk,
            lj,
            sdse,
            ad,
            nd,
            smse,
            am,
            nm,
            ske,
            ak_f,
            nk,
            any_w,
            ctx.skipna,
            ctx.thermo.g(),
        );
    }
    Ok(())
}

struct EnergyHybHydroCtx<'a> {
    t: FloatSlice<'a>,
    q: Option<FloatSlice<'a>>,
    u: Option<FloatSlice<'a>>,
    v: Option<FloatSlice<'a>>,
    orog: BoundSpec<'a>,
    hyb: &'a HybridPrecomp<'a>,
    ps: &'a [f64],
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    has_bounds: bool,
    skipna: bool,
    nlev: usize,
    n_inner: usize,
    thermo: CustomThermo,
}

#[inline(never)]
fn run_energy_hyb_hydro_1d_tile(
    ctx: &EnergyHybHydroCtx<'_>,
    sc: &mut EnergyHydro4Scratch,
    col_start: usize,
    cdse: &mut ColOutMut<'_>,
    cmse: &mut Option<ColOutMut<'_>>,
    cke: &mut Option<ColOutMut<'_>>,
) {
    let nlev = ctx.nlev;
    let ak = ctx.hyb.ak;
    let bk = ctx.hyb.bk;
    let tile_cols = cdse.len();
    let mut lj = 0usize;

    if !ctx.has_bounds && !ctx.hyb.reversed && nlev > 0 {
        let pure_end = ctx.hyb.n_pure_p;
        let dyn_start = pure_end.max(1);
        let ps_check_k = dyn_start.min(nlev);

        while lj + 4 <= tile_cols {
            let j0 = col_start + lj;
            let ps4 = [ctx.ps[j0], ctx.ps[j0 + 1], ctx.ps[j0 + 2], ctx.ps[j0 + 3]];
            let orog4 = [
                ctx.orog.get(j0).unwrap_or(0.0),
                ctx.orog.get(j0 + 1).unwrap_or(0.0),
                ctx.orog.get(j0 + 2).unwrap_or(0.0),
                ctx.orog.get(j0 + 3).unwrap_or(0.0),
            ];
            let min_pt = (0..4)
                .map(|m| ak[ps_check_k] + bk[ps_check_k] * ps4[m])
                .fold(f64::INFINITY, f64::min);

            if orog4.iter().all(|v| v.is_finite()) && min_pt > 1.0e-290 {
                let mut phi_bot = orog4;
                let mut s_dse = [0.0_f64; 4];
                let mut s_q = [0.0_f64; 4];
                let mut s_ke = [0.0_f64; 4];

                let off0 = j0 * nlev;
                let (t0, t1, t2, t3) = ctx.t.read_4cols_f64(off0, nlev, &mut sc.t4);
                let qs = ctx.q.map(|s| s.read_4cols_f64(off0, nlev, &mut sc.q4));
                let uvs = match (ctx.u, ctx.v) {
                    (Some(us), Some(vs)) => {
                        let (u0, u1, u2, u3) = us.read_4cols_f64(off0, nlev, &mut sc.u4);
                        let (v0, v1, v2, v3) = vs.read_4cols_f64(off0, nlev, &mut sc.v4);
                        Some((u0, u1, u2, u3, v0, v1, v2, v3))
                    }
                    _ => None,
                };

                for k in (dyn_start..nlev).rev() {
                    let a0 = ak[k];
                    let b0 = bk[k];
                    let a1 = ak[k + 1];
                    let b1 = bk[k + 1];
                    let pt = [
                        a0 + b0 * ps4[0],
                        a0 + b0 * ps4[1],
                        a0 + b0 * ps4[2],
                        a0 + b0 * ps4[3],
                    ];
                    let pb = [
                        a1 + b1 * ps4[0],
                        a1 + b1 * ps4[1],
                        a1 + b1 * ps4[2],
                        a1 + b1 * ps4[3],
                    ];
                    let dp = [pb[0] - pt[0], pb[1] - pt[1], pb[2] - pt[2], pb[3] - pt[3]];
                    let lnpr =
                        fast_ln_f64x4([pb[0] / pt[0], pb[1] / pt[1], pb[2] / pt[2], pb[3] / pt[3]]);
                    let tk = [t0[k], t1[k], t2[k], t3[k]];
                    let qk = match qs {
                        Some((q0, q1, q2, q3)) => [q0[k], q1[k], q2[k], q3[k]],
                        None => [0.0; 4],
                    };
                    for m in 0..4 {
                        let alph = 1.0 - (pt[m] / dp[m]) * lnpr[m];
                        let r_moist = if qs.is_some() {
                            ctx.thermo.r_moist(qk[m])
                        } else {
                            ctx.thermo.rd()
                        };
                        let rt = r_moist * tk[m];
                        let phi_k = phi_bot[m] + alph * rt;
                        phi_bot[m] += rt * lnpr[m];
                        s_dse[m] += (ctx.thermo.cp_dry() * tk[m] + phi_k) * dp[m];
                        if qs.is_some() {
                            s_q[m] += qk[m] * dp[m];
                        }
                    }
                    if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                        let uk = [u0[k], u1[k], u2[k], u3[k]];
                        let vk = [v0[k], v1[k], v2[k], v3[k]];
                        for m in 0..4 {
                            s_ke[m] += 0.5 * (uk[m] * uk[m] + vk[m] * vk[m]) * dp[m];
                        }
                    }
                }

                if pure_end == 0 {
                    let a0 = ak[0];
                    let b0 = bk[0];
                    let a1 = ak[1];
                    let b1 = bk[1];
                    for m in 0..4 {
                        let pt = a0 + b0 * ps4[m];
                        let pb = a1 + b1 * ps4[m];
                        let dp = pb - pt;
                        let (_lnpr, alph) = eval_gphpre_layer_fast(
                            pt,
                            pb,
                            true,
                            ctx.hyb.has_zero_top,
                            ctx.thermo.top_pressure(),
                        );
                        let tkm = match m {
                            0 => t0[0],
                            1 => t1[0],
                            2 => t2[0],
                            _ => t3[0],
                        };
                        let qkm = match qs {
                            Some((q0, q1, q2, q3)) => match m {
                                0 => q0[0],
                                1 => q1[0],
                                2 => q2[0],
                                _ => q3[0],
                            },
                            None => 0.0,
                        };
                        let r_moist = if qs.is_some() {
                            ctx.thermo.r_moist(qkm)
                        } else {
                            ctx.thermo.rd()
                        };
                        let phi_k = phi_bot[m] + alph * r_moist * tkm;
                        s_dse[m] += (ctx.thermo.cp_dry() * tkm + phi_k) * dp;
                        if qs.is_some() {
                            s_q[m] += qkm * dp;
                        }
                        if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                            let ukm = match m {
                                0 => u0[0],
                                1 => u1[0],
                                2 => u2[0],
                                _ => u3[0],
                            };
                            let vkm = match m {
                                0 => v0[0],
                                1 => v1[0],
                                2 => v2[0],
                                _ => v3[0],
                            };
                            s_ke[m] += 0.5 * (ukm * ukm + vkm * vkm) * dp;
                        }
                    }
                } else {
                    for k in (0..pure_end).rev() {
                        let dp = ctx.hyb.prefix_dp[k];
                        let lnpr = ctx.hyb.prefix_lnpr[k];
                        let alph = ctx.hyb.prefix_alph[k];
                        let tk = [t0[k], t1[k], t2[k], t3[k]];
                        let qk = match qs {
                            Some((q0, q1, q2, q3)) => [q0[k], q1[k], q2[k], q3[k]],
                            None => [0.0; 4],
                        };
                        for m in 0..4 {
                            let r_moist = if qs.is_some() {
                                ctx.thermo.r_moist(qk[m])
                            } else {
                                ctx.thermo.rd()
                            };
                            let rt = r_moist * tk[m];
                            let phi_k = phi_bot[m] + alph * rt;
                            phi_bot[m] += rt * lnpr;
                            s_dse[m] += (ctx.thermo.cp_dry() * tk[m] + phi_k) * dp;
                            if qs.is_some() {
                                s_q[m] += qk[m] * dp;
                            }
                        }
                        if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                            let uk = [u0[k], u1[k], u2[k], u3[k]];
                            let vk = [v0[k], v1[k], v2[k], v3[k]];
                            for m in 0..4 {
                                s_ke[m] += 0.5 * (uk[m] * uk[m] + vk[m] * vk[m]) * dp;
                            }
                        }
                    }
                }

                for m in 0..4 {
                    let finite_ok = s_dse[m].is_finite()
                        && (cmse.is_none() || s_q[m].is_finite())
                        && (cke.is_none() || s_ke[m].is_finite());
                    if finite_ok {
                        write_energy_col(
                            cdse,
                            cmse,
                            cke,
                            lj + m,
                            s_dse[m] / ctx.thermo.g(),
                            (s_dse[m] + ctx.thermo.lv() * s_q[m]) / ctx.thermo.g(),
                            s_ke[m] / ctx.thermo.g(),
                        );
                    } else {
                        eval_hybrid_hydrostatic_1d_scalar(
                            col_start + lj + m,
                            lj + m,
                            ctx.t,
                            ctx.q,
                            ctx.u,
                            ctx.v,
                            ctx.orog,
                            ctx.hyb,
                            ctx.ps,
                            ctx.p_top,
                            ctx.p_bottom,
                            ctx.has_bounds,
                            ctx.skipna,
                            nlev,
                            cdse,
                            cmse,
                            cke,
                            ctx.thermo,
                        );
                    }
                }
                lj += 4;
                continue;
            }

            for m in 0..4 {
                eval_hybrid_hydrostatic_1d_scalar(
                    col_start + lj + m,
                    lj + m,
                    ctx.t,
                    ctx.q,
                    ctx.u,
                    ctx.v,
                    ctx.orog,
                    ctx.hyb,
                    ctx.ps,
                    ctx.p_top,
                    ctx.p_bottom,
                    ctx.has_bounds,
                    ctx.skipna,
                    nlev,
                    cdse,
                    cmse,
                    cke,
                    ctx.thermo,
                );
            }
            lj += 4;
        }
    }

    while lj < tile_cols {
        eval_hybrid_hydrostatic_1d_scalar(
            col_start + lj,
            lj,
            ctx.t,
            ctx.q,
            ctx.u,
            ctx.v,
            ctx.orog,
            ctx.hyb,
            ctx.ps,
            ctx.p_top,
            ctx.p_bottom,
            ctx.has_bounds,
            ctx.skipna,
            nlev,
            cdse,
            cmse,
            cke,
            ctx.thermo,
        );
        lj += 1;
    }
}

#[inline(never)]
fn run_energy_hyb_hydro_strided_tile(
    ctx: &EnergyHybHydroCtx<'_>,
    scratch: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = sd.len();
    let ps_row = &ctx.ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let ak = ctx.hyb.ak;
    let bk = ctx.hyb.bk;

    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let orog_j = ctx.orog.get(j).unwrap_or(0.0);
        scratch.phi_bot[lj] = orog_j;
        scratch.acc0[lj] = 0.0;
        scratch.acc1[lj] = 0.0;
        scratch.acc2[lj] = 0.0;

        if !orog_j.is_finite() {
            scratch.col_valid[lj] = false;
            continue;
        }
        if ctx.has_bounds {
            let ps_j = ps_row[lj];
            if let Some((et, eb, _)) =
                resolve_hyb_col_bounds(ctx.hyb, nlev, ps_j, ctx.p_top, ctx.p_bottom, j)
            {
                scratch.et_tile[lj] = et;
                scratch.eb_tile[lj] = eb;
                scratch.col_valid[lj] = true;
            } else {
                scratch.col_valid[lj] = false;
            }
        } else {
            scratch.et_tile[lj] = 0.0;
            scratch.eb_tile[lj] = f64::INFINITY;
            scratch.col_valid[lj] = true;
        }
    }

    let base = o * nlev * n_inner + col_start;
    let step_k = |k: usize, scratch: &mut IntegralScratch| {
        let off = base + k * n_inner;
        let tr = ctx.t.read_slice_f64(off, tile_cols, &mut scratch.buf0);
        let qr = ctx
            .q
            .map(|qs| qs.read_slice_f64(off, tile_cols, &mut scratch.buf1));
        let ur = ctx
            .u
            .map(|us| us.read_slice_f64(off, tile_cols, &mut scratch.buf2));
        let vr = ctx
            .v
            .map(|vs| vs.read_slice_f64(off, tile_cols, &mut scratch.buf3));
        let is_top = if !ctx.hyb.reversed {
            k == 0
        } else {
            k == nlev - 1
        };

        if !ctx.hyb.reversed && k < ctx.hyb.n_pure_p {
            let dp = ctx.hyb.prefix_dp[k];
            let lnpr = ctx.hyb.prefix_lnpr[k];
            let alph = ctx.hyb.prefix_alph[k];
            let p_t = ak[k];
            let p_b = ak[k + 1];
            for lj in 0..tile_cols {
                if !scratch.col_valid[lj] {
                    continue;
                }
                let tk = tr[lj];
                let qk = qr.map_or(0.0, |r| r[lj]);
                let r_moist = if qr.is_some() {
                    ctx.thermo.r_moist(qk)
                } else {
                    ctx.thermo.rd()
                };
                let rt = r_moist * tk;
                let phi_k = scratch.phi_bot[lj] + alph * rt;
                scratch.phi_bot[lj] += rt * lnpr;
                let w = if ctx.has_bounds {
                    layer_overlap(p_t, p_b, scratch.et_tile[lj], scratch.eb_tile[lj])
                } else {
                    dp
                };
                if w > 0.0 {
                    scratch.acc0[lj] += (ctx.thermo.cp_dry() * tk + phi_k) * w;
                    if qr.is_some() {
                        scratch.acc1[lj] += qk * w;
                    }
                    if let (Some(u_r), Some(v_r)) = (ur, vr) {
                        let uk = u_r[lj];
                        let vk = v_r[lj];
                        scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * w;
                    }
                }
            }
        } else {
            let a0 = ak[k];
            let b0 = bk[k];
            let a1 = ak[k + 1];
            let b1 = bk[k + 1];
            for lj in 0..tile_cols {
                if !scratch.col_valid[lj] {
                    continue;
                }
                let ps_j = ps_row[lj];
                let p0 = a0 + b0 * ps_j;
                let p1 = a1 + b1 * ps_j;
                let (p_t, p_b) = if !ctx.hyb.reversed {
                    (p0, p1)
                } else {
                    (p1, p0)
                };
                let dp = p_b - p_t;
                let (lnpr, alph) = eval_gphpre_layer_fast(
                    p_t,
                    p_b,
                    is_top,
                    ctx.hyb.has_zero_top,
                    ctx.thermo.top_pressure(),
                );
                let tk = tr[lj];
                let qk = qr.map_or(0.0, |r| r[lj]);
                let r_moist = if qr.is_some() {
                    ctx.thermo.r_moist(qk)
                } else {
                    ctx.thermo.rd()
                };
                let rt = r_moist * tk;
                let phi_k = scratch.phi_bot[lj] + alph * rt;
                scratch.phi_bot[lj] += rt * lnpr;
                let w = if ctx.has_bounds {
                    layer_overlap(p_t, p_b, scratch.et_tile[lj], scratch.eb_tile[lj])
                } else {
                    dp
                };
                if w > 0.0 {
                    scratch.acc0[lj] += (ctx.thermo.cp_dry() * tk + phi_k) * w;
                    if qr.is_some() {
                        scratch.acc1[lj] += qk * w;
                    }
                    if let (Some(u_r), Some(v_r)) = (ur, vr) {
                        let uk = u_r[lj];
                        let vk = v_r[lj];
                        scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * w;
                    }
                }
            }
        }
    };

    if !ctx.hyb.reversed {
        for k in (0..nlev).rev() {
            step_k(k, scratch);
        }
    } else {
        for k in 0..nlev {
            step_k(k, scratch);
        }
    }

    for lj in 0..tile_cols {
        if !scratch.col_valid[lj] {
            write_energy_nan(sd, sm, sk, lj);
            continue;
        }
        if !scratch.acc0[lj].is_finite()
            || (sm.is_some() && !scratch.acc1[lj].is_finite())
            || (sk.is_some() && !scratch.acc2[lj].is_finite())
        {
            let j = o * n_inner + col_start + lj;
            let ps_j = ps_row[lj];
            let has_q = ctx.q.is_some();
            let has_ke = ctx.u.is_some() && ctx.v.is_some();
            let mut phi_bot = ctx.orog.get(j).unwrap_or(0.0);
            let (mut sdse, mut smse, mut ske) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut ad, mut am, mut ak_f) = (0_u8, 0_u8, 0_u8);
            let (mut nd, mut nm, mut nk) = (0_u8, 0_u8, 0_u8);
            let mut any_w = false;
            let mut step_skip = |k: usize| {
                let idx = (o * nlev + k) * n_inner + col_start + lj;
                let (p_t, p_b) = ctx.hyb.layer_bounds(k, ps_j);
                let is_top = if !ctx.hyb.reversed {
                    k == 0
                } else {
                    k == nlev - 1
                };
                let (lnpr, alph) = eval_gphpre_layer_fast(
                    p_t,
                    p_b,
                    is_top,
                    ctx.hyb.has_zero_top,
                    ctx.thermo.top_pressure(),
                );
                let tk = ctx.t.get_f64(idx);
                let qk = ctx.q.map_or(0.0, |qs| qs.get_f64(idx));
                let phi_k = if ctx.skipna && !tk.is_finite() {
                    step_hydrostatic_phi_nan_fallback(
                        nlev,
                        k,
                        ctx.hyb.reversed,
                        qk,
                        has_q,
                        lnpr,
                        ctx.thermo,
                        &mut phi_bot,
                        &mut |m| ctx.t.get_f64((o * nlev + m) * n_inner + col_start + lj),
                        &mut |m| {
                            let (mt, mb) = ctx.hyb.layer_bounds(m, ps_j);
                            (0.5 * (mt + mb)).ln()
                        },
                    )
                } else {
                    step_hydrostatic_phi_layer(
                        tk,
                        qk,
                        has_q,
                        lnpr,
                        alph,
                        ctx.skipna,
                        ctx.thermo,
                        &mut phi_bot,
                    )
                };
                let w = if ctx.has_bounds {
                    layer_overlap(p_t, p_b, scratch.et_tile[lj], scratch.eb_tile[lj])
                } else {
                    p_b - p_t
                };
                if w > 0.0 {
                    any_w = true;
                    let uv = match (ctx.u, ctx.v) {
                        (Some(us), Some(vs)) => Some((us.get_f64(idx), vs.get_f64(idx))),
                        _ => None,
                    };
                    step_energy_layer(
                        w,
                        tk,
                        qk,
                        phi_k,
                        has_q,
                        uv,
                        ctx.skipna,
                        ctx.thermo,
                        &mut sdse,
                        &mut ad,
                        &mut nd,
                        if has_q { Some(&mut smse) } else { None },
                        if has_q { Some(&mut am) } else { None },
                        if has_q { Some(&mut nm) } else { None },
                        if has_ke { Some(&mut ske) } else { None },
                        if has_ke { Some(&mut ak_f) } else { None },
                        if has_ke { Some(&mut nk) } else { None },
                    );
                }
            };
            if !ctx.hyb.reversed {
                for k in (0..nlev).rev() {
                    step_skip(k);
                }
            } else {
                for k in 0..nlev {
                    step_skip(k);
                }
            }
            write_energy_finalized(
                sd,
                sm,
                sk,
                lj,
                sdse,
                ad,
                nd,
                smse,
                am,
                nm,
                ske,
                ak_f,
                nk,
                any_w,
                ctx.skipna,
                ctx.thermo.g(),
            );
        } else {
            write_energy_col(
                sd,
                sm,
                sk,
                lj,
                scratch.acc0[lj] / ctx.thermo.g(),
                (scratch.acc0[lj] + ctx.thermo.lv() * scratch.acc1[lj]) / ctx.thermo.g(),
                scratch.acc2[lj] / ctx.thermo.g(),
            );
        }
    }
    Ok(())
}

struct EnergyP1dFastCtx<'a, Phi> {
    t: FloatSlice<'a>,
    q: Option<FloatSlice<'a>>,
    phi: Phi,
    u: Option<FloatSlice<'a>>,
    v: Option<FloatSlice<'a>>,
    orog: BoundSpec<'a>,
    weights: &'a [f64],
    lnpr: &'a [f64],
    alph: &'a [f64],
    reversed: bool,
    k_start: usize,
    k_end: usize,
    skipna: bool,
    nlev: usize,
    n_inner: usize,
    thermo: CustomThermo,
}

#[inline(never)]
fn run_energy_p1d_fast_explicit_1d_tile(
    ctx: &EnergyP1dFastCtx<'_, FloatSlice<'_>>,
    sc: &mut IntegralScratch,
    col_start: usize,
    cdse: &mut ColOutMut<'_>,
    cmse: &mut Option<ColOutMut<'_>>,
    cke: &mut Option<ColOutMut<'_>>,
) {
    let nlev = ctx.nlev;
    let phi_slice = ctx.phi;
    for lj in 0..cdse.len() {
        let j = col_start + lj;
        let off = j * nlev;
        let tc = ctx.t.read_slice_f64(off, nlev, &mut sc.buf0);
        let pc = phi_slice.read_slice_f64(off, nlev, &mut sc.buf1);
        let qc = ctx.q.map(|s| s.read_slice_f64(off, nlev, &mut sc.buf2));
        let uc = ctx.u.map(|s| s.read_slice_f64(off, nlev, &mut sc.buf3));
        let vc = ctx.v.map(|s| s.read_slice_f64(off, nlev, &mut sc.buf4));

        let (mut s_dse, mut s_q, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
        for k in ctx.k_start..ctx.k_end {
            let w = ctx.weights[k];
            s_dse += (ctx.thermo.cp_dry() * tc[k] + pc[k]) * w;
            if let Some(qcol) = qc {
                s_q += qcol[k] * w;
            }
            if let (Some(ucol), Some(vcol)) = (uc, vc) {
                let uk = ucol[k];
                let vk = vcol[k];
                s_ke += 0.5 * (uk * uk + vk * vk) * w;
            }
        }
        let ok = s_dse.is_finite()
            && (cmse.is_none() || s_q.is_finite())
            && (cke.is_none() || s_ke.is_finite());
        if ok {
            write_energy_col(
                cdse,
                cmse,
                cke,
                lj,
                s_dse / ctx.thermo.g(),
                (s_dse + ctx.thermo.lv() * s_q) / ctx.thermo.g(),
                s_ke / ctx.thermo.g(),
            );
        } else {
            eval_energy_1d_explicit_exact(
                ctx.t,
                ctx.q,
                phi_slice,
                ctx.u,
                ctx.v,
                ctx.weights,
                ctx.k_start,
                ctx.k_end,
                ctx.skipna,
                0,
                nlev,
                1,
                col_start,
                lj,
                cdse,
                cmse,
                cke,
                ctx.thermo,
            );
        }
    }
}

#[inline(never)]
fn run_energy_p1d_fast_explicit_strided_tile(
    ctx: &EnergyP1dFastCtx<'_, FloatSlice<'_>>,
    scratch: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let phi_slice = ctx.phi;
    let tile_cols = sd.len();
    scratch.acc0[..tile_cols].fill(0.0);
    scratch.acc1[..tile_cols].fill(0.0);
    scratch.acc2[..tile_cols].fill(0.0);
    let base = o * nlev * n_inner + col_start;
    for (k, &wk) in ctx
        .weights
        .iter()
        .enumerate()
        .take(ctx.k_end)
        .skip(ctx.k_start)
    {
        if wk == 0.0 {
            continue;
        }
        let off = base + k * n_inner;
        let tr = ctx.t.read_slice_f64(off, tile_cols, &mut scratch.buf0);
        let pr = phi_slice.read_slice_f64(off, tile_cols, &mut scratch.buf1);
        for lj in 0..tile_cols {
            scratch.acc0[lj] += (ctx.thermo.cp_dry() * tr[lj] + pr[lj]) * wk;
        }
        if let Some(qs) = ctx.q {
            let qr = qs.read_slice_f64(off, tile_cols, &mut scratch.buf2);
            for lj in 0..tile_cols {
                scratch.acc1[lj] += qr[lj] * wk;
            }
        }
        if let (Some(us), Some(vs)) = (ctx.u, ctx.v) {
            let ur = us.read_slice_f64(off, tile_cols, &mut scratch.buf2);
            let vr = vs.read_slice_f64(off, tile_cols, &mut scratch.buf3);
            for lj in 0..tile_cols {
                let uk = ur[lj];
                let vk = vr[lj];
                scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * wk;
            }
        }
    }
    for lj in 0..tile_cols {
        let ok = scratch.acc0[lj].is_finite()
            && (sm.is_none() || scratch.acc1[lj].is_finite())
            && (sk.is_none() || scratch.acc2[lj].is_finite());
        if ok {
            write_energy_col(
                sd,
                sm,
                sk,
                lj,
                scratch.acc0[lj] / ctx.thermo.g(),
                (scratch.acc0[lj] + ctx.thermo.lv() * scratch.acc1[lj]) / ctx.thermo.g(),
                scratch.acc2[lj] / ctx.thermo.g(),
            );
        } else {
            eval_energy_1d_explicit_exact(
                ctx.t,
                ctx.q,
                phi_slice,
                ctx.u,
                ctx.v,
                ctx.weights,
                ctx.k_start,
                ctx.k_end,
                ctx.skipna,
                o,
                nlev,
                n_inner,
                col_start,
                lj,
                sd,
                sm,
                sk,
                ctx.thermo,
            );
        }
    }
    Ok(())
}

#[inline(never)]
fn run_energy_p1d_fast_hydro_1d_tile(
    ctx: &EnergyP1dFastCtx<'_, ()>,
    sc: &mut EnergyHydro4Scratch,
    col_start: usize,
    cdse: &mut ColOutMut<'_>,
    cmse: &mut Option<ColOutMut<'_>>,
    cke: &mut Option<ColOutMut<'_>>,
) {
    let nlev = ctx.nlev;
    let tile_cols = cdse.len();
    let mut lj = 0usize;
    while lj + 4 <= tile_cols {
        let j0 = col_start + lj;
        let orog4 = [
            ctx.orog.get(j0).unwrap_or(0.0),
            ctx.orog.get(j0 + 1).unwrap_or(0.0),
            ctx.orog.get(j0 + 2).unwrap_or(0.0),
            ctx.orog.get(j0 + 3).unwrap_or(0.0),
        ];
        if orog4.iter().all(|v| v.is_finite()) {
            let mut phi_bot = orog4;
            let mut s_dse = [0.0_f64; 4];
            let mut s_q = [0.0_f64; 4];
            let mut s_ke = [0.0_f64; 4];
            let off0 = j0 * nlev;
            let (t0, t1, t2, t3) = ctx.t.read_4cols_f64(off0, nlev, &mut sc.t4);
            let qs = ctx.q.map(|s| s.read_4cols_f64(off0, nlev, &mut sc.q4));
            let uvs = match (ctx.u, ctx.v) {
                (Some(us), Some(vs)) => {
                    let (u0, u1, u2, u3) = us.read_4cols_f64(off0, nlev, &mut sc.u4);
                    let (v0, v1, v2, v3) = vs.read_4cols_f64(off0, nlev, &mut sc.v4);
                    Some((u0, u1, u2, u3, v0, v1, v2, v3))
                }
                _ => None,
            };

            let mut step_k = |k: usize| {
                let wk = ctx.weights[k];
                let lk = ctx.lnpr[k];
                let ak = ctx.alph[k];
                let tk = [t0[k], t1[k], t2[k], t3[k]];
                let qk = match qs {
                    Some((q0, q1, q2, q3)) => [q0[k], q1[k], q2[k], q3[k]],
                    None => [0.0; 4],
                };
                if wk > 0.0 {
                    for m in 0..4 {
                        let r_moist = if qs.is_some() {
                            ctx.thermo.r_moist(qk[m])
                        } else {
                            ctx.thermo.rd()
                        };
                        let rt = r_moist * tk[m];
                        let phi_k = phi_bot[m] + ak * rt;
                        phi_bot[m] += rt * lk;
                        s_dse[m] += (ctx.thermo.cp_dry() * tk[m] + phi_k) * wk;
                        if qs.is_some() {
                            s_q[m] += qk[m] * wk;
                        }
                    }
                    if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                        let uk = [u0[k], u1[k], u2[k], u3[k]];
                        let vk = [v0[k], v1[k], v2[k], v3[k]];
                        for m in 0..4 {
                            s_ke[m] += 0.5 * (uk[m] * uk[m] + vk[m] * vk[m]) * wk;
                        }
                    }
                } else {
                    for m in 0..4 {
                        let r_moist = if qs.is_some() {
                            ctx.thermo.r_moist(qk[m])
                        } else {
                            ctx.thermo.rd()
                        };
                        phi_bot[m] += r_moist * tk[m] * lk;
                    }
                }
            };
            if !ctx.reversed {
                for k in (0..nlev).rev() {
                    step_k(k);
                }
            } else {
                for k in 0..nlev {
                    step_k(k);
                }
            }

            for m in 0..4 {
                let ok = s_dse[m].is_finite()
                    && (cmse.is_none() || s_q[m].is_finite())
                    && (cke.is_none() || s_ke[m].is_finite());
                if ok {
                    write_energy_col(
                        cdse,
                        cmse,
                        cke,
                        lj + m,
                        s_dse[m] / ctx.thermo.g(),
                        (s_dse[m] + ctx.thermo.lv() * s_q[m]) / ctx.thermo.g(),
                        s_ke[m] / ctx.thermo.g(),
                    );
                } else {
                    eval_energy_1d_hydro_exact(
                        ctx.t,
                        ctx.q,
                        ctx.u,
                        ctx.v,
                        ctx.orog,
                        ctx.weights,
                        ctx.lnpr,
                        ctx.alph,
                        ctx.reversed,
                        ctx.skipna,
                        0,
                        nlev,
                        1,
                        col_start,
                        lj + m,
                        cdse,
                        cmse,
                        cke,
                        ctx.thermo,
                    );
                }
            }
            lj += 4;
            continue;
        }
        for m in 0..4 {
            eval_energy_1d_hydro_exact(
                ctx.t,
                ctx.q,
                ctx.u,
                ctx.v,
                ctx.orog,
                ctx.weights,
                ctx.lnpr,
                ctx.alph,
                ctx.reversed,
                ctx.skipna,
                0,
                nlev,
                1,
                col_start,
                lj + m,
                cdse,
                cmse,
                cke,
                ctx.thermo,
            );
        }
        lj += 4;
    }
    while lj < tile_cols {
        eval_energy_1d_hydro_exact(
            ctx.t,
            ctx.q,
            ctx.u,
            ctx.v,
            ctx.orog,
            ctx.weights,
            ctx.lnpr,
            ctx.alph,
            ctx.reversed,
            ctx.skipna,
            0,
            nlev,
            1,
            col_start,
            lj,
            cdse,
            cmse,
            cke,
            ctx.thermo,
        );
        lj += 1;
    }
}

#[inline(never)]
fn run_energy_p1d_fast_hydro_strided_tile(
    ctx: &EnergyP1dFastCtx<'_, ()>,
    scratch: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let tile_cols = sd.len();
    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let orog_j = ctx.orog.get(j).unwrap_or(0.0);
        scratch.phi_bot[lj] = orog_j;
        scratch.acc0[lj] = 0.0;
        scratch.acc1[lj] = 0.0;
        scratch.acc2[lj] = 0.0;
        scratch.col_valid[lj] = orog_j.is_finite();
    }
    let base = o * nlev * n_inner + col_start;
    let step_k = |k: usize, scratch: &mut IntegralScratch| {
        let off = base + k * n_inner;
        let tr = ctx.t.read_slice_f64(off, tile_cols, &mut scratch.buf0);
        let qr = ctx
            .q
            .map(|qs| qs.read_slice_f64(off, tile_cols, &mut scratch.buf1));
        let wk = ctx.weights[k];
        let lk = ctx.lnpr[k];
        let ak = ctx.alph[k];
        if wk > 0.0 {
            for lj in 0..tile_cols {
                let tk = tr[lj];
                let qk = qr.map_or(0.0, |r| r[lj]);
                let r_moist = if qr.is_some() {
                    ctx.thermo.r_moist(qk)
                } else {
                    ctx.thermo.rd()
                };
                let rt = r_moist * tk;
                let phi_k = scratch.phi_bot[lj] + ak * rt;
                scratch.phi_bot[lj] += rt * lk;
                scratch.acc0[lj] += (ctx.thermo.cp_dry() * tk + phi_k) * wk;
                if qr.is_some() {
                    scratch.acc1[lj] += qk * wk;
                }
            }
            if let (Some(us), Some(vs)) = (ctx.u, ctx.v) {
                let ur = us.read_slice_f64(off, tile_cols, &mut scratch.buf2);
                let vr = vs.read_slice_f64(off, tile_cols, &mut scratch.buf3);
                for lj in 0..tile_cols {
                    let uk = ur[lj];
                    let vk = vr[lj];
                    scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * wk;
                }
            }
        } else {
            for lj in 0..tile_cols {
                let tk = tr[lj];
                let qk = qr.map_or(0.0, |r| r[lj]);
                let r_moist = if qr.is_some() {
                    ctx.thermo.r_moist(qk)
                } else {
                    ctx.thermo.rd()
                };
                scratch.phi_bot[lj] += r_moist * tk * lk;
            }
        }
    };
    if !ctx.reversed {
        for k in (0..nlev).rev() {
            step_k(k, scratch);
        }
    } else {
        for k in 0..nlev {
            step_k(k, scratch);
        }
    }

    for lj in 0..tile_cols {
        let ok = scratch.col_valid[lj]
            && scratch.acc0[lj].is_finite()
            && (sm.is_none() || scratch.acc1[lj].is_finite())
            && (sk.is_none() || scratch.acc2[lj].is_finite());
        if ok {
            write_energy_col(
                sd,
                sm,
                sk,
                lj,
                scratch.acc0[lj] / ctx.thermo.g(),
                (scratch.acc0[lj] + ctx.thermo.lv() * scratch.acc1[lj]) / ctx.thermo.g(),
                scratch.acc2[lj] / ctx.thermo.g(),
            );
        } else {
            eval_energy_1d_hydro_exact(
                ctx.t,
                ctx.q,
                ctx.u,
                ctx.v,
                ctx.orog,
                ctx.weights,
                ctx.lnpr,
                ctx.alph,
                ctx.reversed,
                ctx.skipna,
                o,
                nlev,
                n_inner,
                col_start,
                lj,
                sd,
                sm,
                sk,
                ctx.thermo,
            );
        }
    }
    Ok(())
}

struct EnergyPressureGenCtx<'a> {
    t: FloatSlice<'a>,
    q: Option<FloatSlice<'a>>,
    phi: Option<FloatSlice<'a>>,
    u: Option<FloatSlice<'a>>,
    v: Option<FloatSlice<'a>>,
    orog: BoundSpec<'a>,
    p1d_opt: Option<&'a Pressure1D>,
    p_nd: FloatSlice<'a>,
    is_full: bool,
    p_nlev: usize,
    ps: Option<&'a [f64]>,
    p_top: BoundSpec<'a>,
    p_bottom: BoundSpec<'a>,
    has_bounds: bool,
    skipna: bool,
    nlev: usize,
    n_inner: usize,
    thermo: CustomThermo,
}

#[inline(never)]
fn run_energy_pressure_gen_tile(
    ctx: &EnergyPressureGenCtx<'_>,
    scratch: &mut IntegralScratch,
    o: usize,
    col_start: usize,
    sd: &mut ColOutMut<'_>,
    sm: &mut Option<ColOutMut<'_>>,
    sk: &mut Option<ColOutMut<'_>>,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let p_nlev = ctx.p_nlev;
    let tile_cols = sd.len();

    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        let ps_j = ctx.ps.map(|s| s[j]);

        let (p_lo_slice, p_hi_slice, reversed): (&[f64], &[f64], bool) = if let Some(p1d) =
            ctx.p1d_opt
        {
            (&p1d.p_lo, &p1d.p_hi, p1d.reversed)
        } else {
            let p_col: &[f64] = if n_inner == 1 {
                ctx.p_nd
                    .read_slice_f64(j * p_nlev, p_nlev, &mut scratch.buf3)
            } else {
                for k in 0..p_nlev {
                    scratch.p_col_tmp[k] = ctx
                        .p_nd
                        .get_f64((o * p_nlev + k) * n_inner + col_start + lj);
                }
                &scratch.p_col_tmp
            };
            let status = if ctx.is_full {
                prepare_nd_full_col(p_col, nlev, ctx.skipna, &mut scratch.nd)?
            } else {
                prepare_nd_half_col(p_col, nlev, ctx.skipna, &mut scratch.nd)?
            };
            match status {
                NdColStatus::AllMasked => {
                    write_energy_nan(sd, sm, sk, lj);
                    continue;
                }
                NdColStatus::AllValid { reversed } | NdColStatus::HasMaskedLayers { reversed } => {
                    (&scratch.nd.p_lo, &scratch.nd.p_hi, reversed)
                }
            }
        };

        let (mut col_top, mut col_bot) = (f64::INFINITY, 0.0_f64);
        let mut bottom_k = nlev;
        for k in 0..nlev {
            let lo = p_lo_slice[k];
            let hi = p_hi_slice[k];
            if lo.is_finite() && hi.is_finite() {
                if lo < col_top {
                    col_top = lo;
                }
                if hi >= col_bot {
                    col_bot = hi;
                    bottom_k = k;
                }
            }
        }
        if bottom_k == nlev {
            write_energy_nan(sd, sm, sk, lj);
            continue;
        }
        let Some((et, eb, _)) = resolve_col_bounds(
            col_top,
            col_bot,
            ctx.p_top,
            ctx.p_bottom,
            ps_j,
            ctx.is_full,
            j,
        ) else {
            write_energy_nan(sd, sm, sk, lj);
            continue;
        };

        let has_q = ctx.q.is_some();
        let has_ke = ctx.u.is_some() && ctx.v.is_some();
        let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut any_d, mut any_m, mut any_k) = (0_u8, 0_u8, 0_u8);
        let (mut nan_d, mut nan_m, mut nan_k) = (0_u8, 0_u8, 0_u8);
        let mut any_w = false;

        if let Some(phi_slice) = ctx.phi {
            for k in 0..nlev {
                let lo = p_lo_slice[k];
                let hi = p_hi_slice[k];
                if !lo.is_finite() || !hi.is_finite() {
                    if !ctx.skipna {
                        nan_d = 1;
                        nan_m = 1;
                        nan_k = 1;
                        break;
                    }
                    continue;
                }
                let eff_hi = if ctx.is_full && k == bottom_k {
                    if let Some(p_s) = ps_j {
                        if p_s > hi {
                            p_s
                        } else {
                            hi
                        }
                    } else {
                        hi
                    }
                } else {
                    hi
                };
                let w = if ctx.has_bounds || ps_j.is_some() {
                    layer_overlap(lo, eff_hi, et, eb)
                } else {
                    eff_hi - lo
                };
                if w > 0.0 {
                    any_w = true;
                    let idx = (o * nlev + k) * n_inner + col_start + lj;
                    let uv = match (ctx.u, ctx.v) {
                        (Some(us), Some(vs)) => Some((us.get_f64(idx), vs.get_f64(idx))),
                        _ => None,
                    };
                    step_energy_layer(
                        w,
                        ctx.t.get_f64(idx),
                        ctx.q.map_or(0.0, |qs| qs.get_f64(idx)),
                        phi_slice.get_f64(idx),
                        has_q,
                        uv,
                        ctx.skipna,
                        ctx.thermo,
                        &mut s_dse,
                        &mut any_d,
                        &mut nan_d,
                        if has_q { Some(&mut s_mse) } else { None },
                        if has_q { Some(&mut any_m) } else { None },
                        if has_q { Some(&mut nan_m) } else { None },
                        if has_ke { Some(&mut s_ke) } else { None },
                        if has_ke { Some(&mut any_k) } else { None },
                        if has_ke { Some(&mut nan_k) } else { None },
                    );
                }
            }
        } else {
            let orog_j = ctx.orog.get(j).unwrap_or(0.0);
            if !orog_j.is_finite() {
                write_energy_nan(sd, sm, sk, lj);
                continue;
            }
            let mut phi_bot = orog_j;
            let top_pressure = ctx.thermo.top_pressure();
            let has_zero_top = col_top <= top_pressure;
            let mut step_p = |k: usize| {
                let lo = p_lo_slice[k];
                let hi = p_hi_slice[k];
                if !lo.is_finite() || !hi.is_finite() {
                    if !ctx.skipna {
                        nan_d = 1;
                        nan_m = 1;
                        nan_k = 1;
                    }
                    return;
                }
                let eff_hi = if ctx.is_full && k == bottom_k {
                    if let Some(p_s) = ps_j {
                        if p_s > hi {
                            p_s
                        } else {
                            hi
                        }
                    } else {
                        hi
                    }
                } else {
                    hi
                };
                let (hydro_hi, hydro_valid) = if let Some(p_s) = ps_j {
                    if lo >= p_s {
                        (eff_hi, false)
                    } else {
                        (fmin_fast(eff_hi, p_s), true)
                    }
                } else {
                    (eff_hi, true)
                };
                let idx = (o * nlev + k) * n_inner + col_start + lj;
                let tk = ctx.t.get_f64(idx);
                let qk = ctx.q.map_or(0.0, |qs| qs.get_f64(idx));

                let phi_k = if hydro_valid {
                    let is_top = (lo - col_top).abs() <= 1.0e-12;
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(lo, hydro_hi, is_top, has_zero_top, top_pressure);
                    if ctx.skipna && !tk.is_finite() {
                        step_hydrostatic_phi_nan_fallback(
                            nlev,
                            k,
                            reversed,
                            qk,
                            has_q,
                            lnpr,
                            ctx.thermo,
                            &mut phi_bot,
                            &mut |m| ctx.t.get_f64((o * nlev + m) * n_inner + col_start + lj),
                            &mut |m| (0.5 * (p_lo_slice[m] + p_hi_slice[m])).ln(),
                        )
                    } else {
                        step_hydrostatic_phi_layer(
                            tk,
                            qk,
                            has_q,
                            lnpr,
                            alph,
                            ctx.skipna,
                            ctx.thermo,
                            &mut phi_bot,
                        )
                    }
                } else {
                    0.0
                };

                let w = if ctx.has_bounds || ps_j.is_some() {
                    layer_overlap(lo, eff_hi, et, eb)
                } else {
                    eff_hi - lo
                };
                if w > 0.0 {
                    any_w = true;
                    let uv = match (ctx.u, ctx.v) {
                        (Some(us), Some(vs)) => Some((us.get_f64(idx), vs.get_f64(idx))),
                        _ => None,
                    };
                    step_energy_layer(
                        w,
                        tk,
                        qk,
                        phi_k,
                        has_q,
                        uv,
                        ctx.skipna,
                        ctx.thermo,
                        &mut s_dse,
                        &mut any_d,
                        &mut nan_d,
                        if has_q { Some(&mut s_mse) } else { None },
                        if has_q { Some(&mut any_m) } else { None },
                        if has_q { Some(&mut nan_m) } else { None },
                        if has_ke { Some(&mut s_ke) } else { None },
                        if has_ke { Some(&mut any_k) } else { None },
                        if has_ke { Some(&mut nan_k) } else { None },
                    );
                }
            };

            if !reversed {
                for k in (0..nlev).rev() {
                    step_p(k);
                }
            } else {
                for k in 0..nlev {
                    step_p(k);
                }
            }
        }

        write_energy_finalized(
            sd,
            sm,
            sk,
            lj,
            s_dse,
            any_d,
            nan_d,
            s_mse,
            any_m,
            nan_m,
            s_ke,
            any_k,
            nan_k,
            any_w,
            ctx.skipna,
            ctx.thermo.g(),
        );
    }
    Ok(())
}

/// Fused single-pass Dry Static Energy (`DSE = c_p T + Phi`), Moist Static Energy
/// (`MSE = c_p T + Phi + L_v q`), and optional Kinetic Energy (`0.5 * (u^2 + v^2)`)
/// column integrals [`J m-2`] using OpenIFS `YOMCST` constants (`RCPD`, `RLVTT`, `RG`).
///
/// When `phi` (geopotential) is `None`, hydrostatic `Phi_k` is computed on the fly inside
/// each tile (`GPHPRE` + `GPGEO` using [`fast_ln_f64x4`]) starting from `orog` (`0.0` if
/// `BoundSpec::None`) with zero 3D `Phi` allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy_strided<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<ColumnEnergyResult<T>> {
    diagnose_column_energy_strided_with_constants(
        t,
        q,
        phi,
        u,
        v,
        orog,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        skipna,
        &ThermodynamicConstants::default(),
    )
}

/// Fused single-pass DSE/MSE/KE column integrals with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<ColumnEnergyResult<T>> {
    let thermo = constants.into_effective_custom()?;
    let (out_dse, out_mse, out_ke) = diagnose_column_energy_strided_core(
        FloatSlice::from_slice(t),
        q.map(FloatSlice::from_slice),
        phi.map(FloatSlice::from_slice),
        u.map(FloatSlice::from_slice),
        v.map(FloatSlice::from_slice),
        orog,
        n_outer,
        nlev,
        n_inner,
        ColVerticalCoord::from_coord(coord),
        p_top,
        p_bottom,
        skipna,
        thermo,
        ColOutBuf::zeroed::<T>,
    )?;
    Ok(ColumnEnergyResult {
        dse: out_dse.into_vec()?,
        mse: out_mse.map(ColOutBuf::into_vec).transpose()?,
        ke: out_ke.map(ColOutBuf::into_vec).transpose()?,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_column_energy_strided_core(
    t: FloatSlice<'_>,
    q: Option<FloatSlice<'_>>,
    phi: Option<FloatSlice<'_>>,
    u: Option<FloatSlice<'_>>,
    v: Option<FloatSlice<'_>>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: ColVerticalCoord<'_>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    thermo: CustomThermo,
    alloc_out: fn(usize) -> ColOutBuf,
) -> Result<(ColOutBuf, Option<ColOutBuf>, Option<ColOutBuf>)> {
    let ncol = validate_strided_dims(
        n_outer,
        nlev,
        n_inner,
        t.len(),
        "diagnose_column_energy (t)",
    )?;
    if let Some(q_s) = q {
        if q_s.len() != t.len() {
            return Err(FullposError::DimensionMismatch {
                expected: format!("specific_humidity len {}", t.len()),
                actual: q_s.len().to_string(),
            });
        }
    }
    if let Some(phi_s) = phi {
        if phi_s.len() != t.len() {
            return Err(FullposError::DimensionMismatch {
                expected: format!("geopotential len {}", t.len()),
                actual: phi_s.len().to_string(),
            });
        }
    }
    let has_ke = match (u, v) {
        (Some(u_s), Some(v_s)) => {
            if u_s.len() != t.len() || v_s.len() != t.len() {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("u/v len {}", t.len()),
                    actual: format!("u={}, v={}", u_s.len(), v_s.len()),
                });
            }
            true
        }
        (None, None) => false,
        _ => {
            return Err(FullposError::InvalidArgument(
                "u and v must both be provided together to compute kinetic energy".to_string(),
            ));
        }
    };
    validate_bound_pair(p_top, p_bottom, ncol)?;
    validate_orog_spec(orog, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok((
            alloc_out(0),
            q.map(|_| alloc_out(0)),
            if has_ke { Some(alloc_out(0)) } else { None },
        ));
    }

    let mut out_dse = alloc_out(ncol);
    let mut out_mse = q.map(|_| alloc_out(ncol));
    let mut out_ke = if has_ke { Some(alloc_out(ncol)) } else { None };
    let has_bounds = !p_top.is_none() || !p_bottom.is_none();

    match coord {
        ColVerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridPrecomp::new(ak, bk, nlev, ps, ncol, thermo.top_pressure())?;

            if let Some(phi_slice) = phi {
                let ctx = EnergyHybExplicitCtx {
                    t,
                    q,
                    phi: phi_slice,
                    u,
                    v,
                    hyb: &hyb,
                    ps,
                    p_top,
                    p_bottom,
                    has_bounds,
                    has_ke,
                    skipna,
                    nlev,
                    n_inner,
                    thermo,
                };
                if n_inner == 1 {
                    run_energy_1d_tiles(
                        &mut out_dse,
                        &mut out_mse,
                        &mut out_ke,
                        ncol,
                        nlev,
                        &ctx,
                        || IntegralScratch::new(nlev, false, false, 0),
                        run_energy_hyb_explicit_1d_tile,
                    )?;
                } else {
                    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                    run_energy_strided_tiles(
                        &mut out_dse,
                        &mut out_mse,
                        &mut out_ke,
                        n_outer,
                        nlev,
                        n_inner,
                        &ctx,
                        || IntegralScratch::new(nlev, false, false, strided_tile),
                        run_energy_hyb_explicit_strided_tile,
                    )?;
                }
                return Ok((out_dse, out_mse, out_ke));
            }

            let ctx = EnergyHybHydroCtx {
                t,
                q,
                u,
                v,
                orog,
                hyb: &hyb,
                ps,
                p_top,
                p_bottom,
                has_bounds,
                skipna,
                nlev,
                n_inner,
                thermo,
            };
            if n_inner == 1 {
                run_energy_1d_tiles(
                    &mut out_dse,
                    &mut out_mse,
                    &mut out_ke,
                    ncol,
                    nlev,
                    &ctx,
                    || EnergyHydro4Scratch::new(),
                    run_energy_hyb_hydro_1d_tile,
                )?;
            } else {
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                run_energy_strided_tiles(
                    &mut out_dse,
                    &mut out_mse,
                    &mut out_ke,
                    n_outer,
                    nlev,
                    n_inner,
                    &ctx,
                    || IntegralScratch::new(nlev, false, false, strided_tile),
                    run_energy_hyb_hydro_strided_tile,
                )?;
            }
            Ok((out_dse, out_mse, out_ke))
        }

        ColVerticalCoord::HalfPressures { p_half, is_1d, ps }
        | ColVerticalCoord::FullPressures {
            p_full: p_half,
            is_1d,
            ps,
        } => {
            let is_full = matches!(coord, ColVerticalCoord::FullPressures { .. });
            let (p1d_opt, p_nlev) = if is_1d {
                (
                    Some(prepare_1d_pressure_coord(
                        p_half, is_full, ps, ncol, nlev, p_top, p_bottom,
                    )?),
                    nlev + usize::from(!is_full),
                )
            } else {
                (
                    None,
                    validate_nd_pressure_coord(p_half, is_full, ps, ncol, nlev)?,
                )
            };

            if let Some(ref p1d) = p1d_opt {
                if let Some((weights, (k_start, k_end))) =
                    p1d.fast_weights(has_bounds, ps.is_some())
                {
                    if p1d.scalar_bounds_nan {
                        out_dse.fill_nan();
                        fill_nan_opt(&mut out_mse);
                        fill_nan_opt(&mut out_ke);
                        return Ok((out_dse, out_mse, out_ke));
                    }
                    if let Some(phi_slice) = phi {
                        let ctx = EnergyP1dFastCtx {
                            t,
                            q,
                            phi: phi_slice,
                            u,
                            v,
                            orog,
                            weights,
                            lnpr: &[],
                            alph: &[],
                            reversed: p1d.reversed,
                            k_start,
                            k_end,
                            skipna,
                            nlev,
                            n_inner,
                            thermo,
                        };
                        if n_inner == 1 {
                            run_energy_1d_tiles(
                                &mut out_dse,
                                &mut out_mse,
                                &mut out_ke,
                                ncol,
                                nlev,
                                &ctx,
                                || IntegralScratch::new(nlev, false, false, 0),
                                run_energy_p1d_fast_explicit_1d_tile,
                            )?;
                        } else {
                            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                            run_energy_strided_tiles(
                                &mut out_dse,
                                &mut out_mse,
                                &mut out_ke,
                                n_outer,
                                nlev,
                                n_inner,
                                &ctx,
                                || IntegralScratch::new(nlev, false, false, strided_tile),
                                run_energy_p1d_fast_explicit_strided_tile,
                            )?;
                        }
                        return Ok((out_dse, out_mse, out_ke));
                    }

                    let col_top = if !p1d.reversed {
                        p1d.p_lo[0]
                    } else {
                        p1d.p_lo[nlev - 1]
                    };
                    let top_pressure = thermo.top_pressure();
                    let has_zero_top = col_top <= top_pressure;
                    let top_k = if !p1d.reversed { 0 } else { nlev - 1 };
                    let mut lnpr = Vec::with_capacity(nlev);
                    let mut alph = Vec::with_capacity(nlev);
                    for k in 0..nlev {
                        let (lp, al) = eval_gphpre_layer_fast(
                            p1d.p_lo[k],
                            p1d.p_hi[k],
                            k == top_k,
                            has_zero_top,
                            top_pressure,
                        );
                        lnpr.push(lp);
                        alph.push(al);
                    }
                    let ctx = EnergyP1dFastCtx {
                        t,
                        q,
                        phi: (),
                        u,
                        v,
                        orog,
                        weights,
                        lnpr: &lnpr,
                        alph: &alph,
                        reversed: p1d.reversed,
                        k_start,
                        k_end,
                        skipna,
                        nlev,
                        n_inner,
                        thermo,
                    };
                    if n_inner == 1 {
                        run_energy_1d_tiles(
                            &mut out_dse,
                            &mut out_mse,
                            &mut out_ke,
                            ncol,
                            nlev,
                            &ctx,
                            || EnergyHydro4Scratch::new(),
                            run_energy_p1d_fast_hydro_1d_tile,
                        )?;
                    } else {
                        let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                        run_energy_strided_tiles(
                            &mut out_dse,
                            &mut out_mse,
                            &mut out_ke,
                            n_outer,
                            nlev,
                            n_inner,
                            &ctx,
                            || IntegralScratch::new(nlev, false, false, strided_tile),
                            run_energy_p1d_fast_hydro_strided_tile,
                        )?;
                    }
                    return Ok((out_dse, out_mse, out_ke));
                }
            }

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let ctx = EnergyPressureGenCtx {
                t,
                q,
                phi,
                u,
                v,
                orog,
                p1d_opt: p1d_opt.as_ref(),
                p_nd: p_half,
                is_full,
                p_nlev,
                ps,
                p_top,
                p_bottom,
                has_bounds,
                skipna,
                nlev,
                n_inner,
                thermo,
            };
            run_energy_strided_tiles(
                &mut out_dse,
                &mut out_mse,
                &mut out_ke,
                n_outer,
                nlev,
                n_inner,
                &ctx,
                || IntegralScratch::new(nlev, !is_1d, !is_full, strided_tile),
                run_energy_pressure_gen_tile,
            )?;
            Ok((out_dse, out_mse, out_ke))
        }
    }
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_column_energy_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<ColumnEnergyResult<T>> {
    diagnose_column_energy_strided(
        t, q, phi, u, v, orog, ncol, nlev, 1, coord, p_top, p_bottom, skipna,
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_column_energy_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<ColumnEnergyResult<T>> {
    diagnose_column_energy_strided_with_constants(
        t, q, phi, u, v, orog, ncol, nlev, 1, coord, p_top, p_bottom, skipna, constants,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydrostatic::{gpgeo, gphpre, gprcp};
    use fullpos_core::constants::{RG, RLVTT};

    #[test]
    fn test_constant_field_discrete_mass_conservation() {
        let ak = [0.0, 10_000.0, 20_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.1, 0.3, 0.7, 1.0];
        let ps = [101_325.0_f64, 85_000.0, 98_500.0];
        let ncol = ps.len();
        let nlev = 4;
        let vals = vec![2.5_f64; ncol * nlev];
        let out = column_integral(
            &vals,
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        for (j, &p_s) in ps.iter().enumerate() {
            let expected = 2.5 * p_s / RG;
            assert!((out[j] - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_strided_axis0_matches_axis_last_and_partial_bounds() {
        let n_outer = 2;
        let nlev = 5;
        let n_inner = 4;
        let ncol = n_outer * n_inner;
        let p_half = [10_000.0, 25_000.0, 50_000.0, 75_000.0, 90_000.0, 100_000.0];
        let p_half_rev: Vec<f64> = p_half.iter().copied().rev().collect();

        let mut q_last = vec![0.0_f64; ncol * nlev];
        let mut q_strided = vec![0.0_f64; n_outer * nlev * n_inner];
        for o in 0..n_outer {
            for i in 0..n_inner {
                let j = o * n_inner + i;
                for k in 0..nlev {
                    let val = 1.0e-3 * (1.0 + k as f64 + 0.3 * j as f64);
                    q_last[j * nlev + k] = val;
                    q_strided[(o * nlev + k) * n_inner + i] = val;
                }
            }
        }
        let mut q_last_rev = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                q_last_rev[j * nlev + (nlev - 1 - k)] = q_last[j * nlev + k];
            }
        }

        let res_last = column_integral_strided(
            &q_last,
            ncol,
            nlev,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(30_000.0),
            BoundSpec::Scalar(85_000.0),
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        let res_strided = column_integral_strided(
            &q_strided,
            n_outer,
            nlev,
            n_inner,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(30_000.0),
            BoundSpec::Scalar(85_000.0),
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        let res_rev = column_integral_strided(
            &q_last_rev,
            ncol,
            nlev,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half_rev,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(30_000.0),
            BoundSpec::Scalar(85_000.0),
            ColumnIntegralConfig::default(),
        )
        .unwrap();

        for j in 0..ncol {
            assert!((res_last[j] - res_strided[j]).abs() < 1.0e-14);
            assert!((res_last[j] - res_rev[j]).abs() < 1.0e-14);
        }
    }

    #[test]
    fn test_terrain_masked_nan_endpoints_nd() {
        let ncol = 2;
        let nlev = 4;
        // Descending N-D full pressures with NaN at surface endpoint in col 0 and TOA endpoint in col 1
        let p_full = [
            f64::NAN,
            80_000.0,
            50_000.0,
            20_000.0,
            90_000.0,
            70_000.0,
            40_000.0,
            f64::NAN,
        ];
        let vals = [f64::NAN, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, f64::NAN];

        let out_prop = column_integral(
            &vals,
            ncol,
            nlev,
            VerticalCoord::FullPressures {
                p_full: &p_full,
                is_1d: false,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig {
                divide_by_g: true,
                skipna: false,
            },
        )
        .unwrap();
        assert!(out_prop[0].is_nan() && out_prop[1].is_nan());

        let out_skip = column_integral(
            &vals,
            ncol,
            nlev,
            VerticalCoord::FullPressures {
                p_full: &p_full,
                is_1d: false,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig {
                divide_by_g: true,
                skipna: true,
            },
        )
        .unwrap();
        // Col 0 finite levels [20000, 50000, 80000] -> edges [5000, 35000, 65000, 95000] -> dp = 90000
        assert!((out_skip[0] - 90_000.0 / RG).abs() < 1.0e-11);
        // Col 1 finite levels [40000, 70000, 90000] -> edges [25000, 55000, 80000, 100000] -> dp = 75000
        assert!((out_skip[1] - 75_000.0 / RG).abs() < 1.0e-11);
    }

    #[test]
    fn test_diagnose_column_energy_matches_gphpre_gpgeo_and_mse_identity() {
        let ak = [0.0, 5_000.0, 15_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.05, 0.25, 0.65, 1.0];
        let ps = [101_325.0_f64, 96_000.0];
        let orog = [0.0_f64, 2_500.0];
        let ncol = 2;
        let nlev = 4;
        let t = [215.0, 235.0, 265.0, 290.0, 212.0, 230.0, 260.0, 282.0];
        let q = [1e-6, 1e-4, 3e-3, 1.2e-2, 1e-6, 1e-4, 2e-3, 8e-3];
        let u = [15.0, 22.0, 10.0, 4.0, -5.0, 12.0, 8.0, 2.0];
        let v = [3.0, -4.0, 5.0, 1.0, 2.0, 3.0, -2.0, 4.0];

        let hfp = gphpre(&ak, &bk, &ps).unwrap();
        let thermo = gprcp(&q, ncol, nlev).unwrap();
        let geo = gpgeo(&t, &thermo.r, &hfp, &orog).unwrap();

        let res_hydro = diagnose_column_energy(
            &t,
            Some(&q),
            None,
            Some(&u),
            Some(&v),
            BoundSpec::PerColumn(&orog),
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        let res_explicit = diagnose_column_energy(
            &t,
            Some(&q),
            Some(&geo.phi_full),
            Some(&u),
            Some(&v),
            BoundSpec::None,
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        let tcwv = diagnose_tcwv(
            &q,
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();

        let mse_h = res_hydro.mse.as_ref().unwrap();
        let mse_e = res_explicit.mse.as_ref().unwrap();
        let ke_h = res_hydro.ke.as_ref().unwrap();
        let ke_e = res_explicit.ke.as_ref().unwrap();

        for j in 0..ncol {
            assert!((res_hydro.dse[j] - res_explicit.dse[j]).abs() / res_explicit.dse[j] < 1.0e-14);
            assert!((mse_h[j] - mse_e[j]).abs() / mse_e[j] < 1.0e-14);
            assert!((ke_h[j] - ke_e[j]).abs() < 1.0e-12);
            let expected_mse = res_hydro.dse[j] + RLVTT * tcwv[j];
            assert!((mse_h[j] - expected_mse).abs() / expected_mse < 1.0e-14);
        }
    }

    #[test]
    fn test_diagnose_ivt_fast_vs_general_partial_nan_and_bounds() {
        let p_full = [20_000.0, 50_000.0, 85_000.0];
        let p_half = [10_000.0, 40_000.0, 70_000.0, 100_000.0];
        let ak = [0.0, 20_000.0, 50_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 1.0];
        let ps_noop = [102_500.0, 102_500.0];
        let ps = [100_000.0, 100_000.0];

        // 2 columns x 3 levels; col 0 has v[1]=NaN, col 1 is all-finite.
        let q = [1e-3, 5e-3, 1e-2, 1e-3, 5e-3, 1e-2];
        let u = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
        let v = [5.0, f64::NAN, 5.0, 5.0, 5.0, 5.0];

        for skipna in [false, true] {
            let (u_fast, v_fast, m_fast) = diagnose_ivt(
                &q,
                &u,
                &v,
                2,
                3,
                VerticalCoord::<f64>::FullPressures {
                    p_full: &p_full,
                    is_1d: true,
                    ps: None,
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();
            let (u_fast_b, v_fast_b, m_fast_b) = diagnose_ivt(
                &q,
                &u,
                &v,
                2,
                3,
                VerticalCoord::<f64>::FullPressures {
                    p_full: &p_full,
                    is_1d: true,
                    ps: None,
                },
                BoundSpec::Scalar(0.0),
                BoundSpec::None,
                skipna,
            )
            .unwrap();
            let (u_gen, v_gen, m_gen) = diagnose_ivt(
                &q,
                &u,
                &v,
                2,
                3,
                VerticalCoord::<f64>::FullPressures {
                    p_full: &p_full,
                    is_1d: true,
                    ps: Some(&ps_noop),
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();
            let (u_clip, v_clip, m_clip) = diagnose_ivt(
                &q,
                &u,
                &v,
                2,
                3,
                VerticalCoord::<f64>::FullPressures {
                    p_full: &p_full,
                    is_1d: true,
                    ps: Some(&ps),
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();
            let (u_hyb, v_hyb, m_hyb) = diagnose_ivt(
                &q,
                &u,
                &v,
                2,
                3,
                VerticalCoord::<f64>::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();
            let (u_hyb_b, v_hyb_b, m_hyb_b) = diagnose_ivt(
                &q,
                &u,
                &v,
                2,
                3,
                VerticalCoord::<f64>::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                },
                BoundSpec::Scalar(0.0),
                BoundSpec::None,
                skipna,
            )
            .unwrap();

            for j in 0..2 {
                if !skipna && j == 0 {
                    assert!(u_fast[j].is_nan() && v_fast[j].is_nan() && m_fast[j].is_nan());
                    assert!(u_fast_b[j].is_nan() && v_fast_b[j].is_nan() && m_fast_b[j].is_nan());
                    assert!(u_gen[j].is_nan() && v_gen[j].is_nan() && m_gen[j].is_nan());
                    assert!(u_clip[j].is_nan() && v_clip[j].is_nan() && m_clip[j].is_nan());
                    assert!(u_hyb[j].is_nan() && v_hyb[j].is_nan() && m_hyb[j].is_nan());
                    assert!(u_hyb_b[j].is_nan() && v_hyb_b[j].is_nan() && m_hyb_b[j].is_nan());
                } else {
                    assert!((u_fast[j] - u_fast_b[j]).abs() < 1.0e-12);
                    assert!((v_fast[j] - v_fast_b[j]).abs() < 1.0e-12);
                    assert!((m_fast[j] - m_fast_b[j]).abs() < 1.0e-12);
                    assert!((u_fast[j] - u_gen[j]).abs() < 1.0e-12);
                    assert!((v_fast[j] - v_gen[j]).abs() < 1.0e-12);
                    assert!((m_fast[j] - m_gen[j]).abs() < 1.0e-12);
                    assert!(
                        u_clip[j].is_finite() && v_clip[j].is_finite() && m_clip[j].is_finite()
                    );
                    assert!((u_hyb[j] - u_hyb_b[j]).abs() < 1.0e-12);
                    assert!((v_hyb[j] - v_hyb_b[j]).abs() < 1.0e-12);
                    assert!((m_hyb[j] - m_hyb_b[j]).abs() < 1.0e-12);
                }
            }
        }

        // Strided layout partial-NaN + outside-bounds NaN * 0.0 guard
        let q3 = [f64::NAN, 5e-3, 1e-2, f64::NAN, 5e-3, 1e-2];
        let (u_ob_fast, v_ob_fast, m_ob_fast) = diagnose_ivt(
            &q3,
            &u,
            &[5.0; 6],
            2,
            3,
            VerticalCoord::<f64>::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(40_000.0),
            BoundSpec::None,
            false,
        )
        .unwrap();
        let (u_ob_gen, v_ob_gen, m_ob_gen) = diagnose_ivt(
            &q3,
            &u,
            &[5.0; 6],
            2,
            3,
            VerticalCoord::<f64>::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: Some(&ps),
            },
            BoundSpec::Scalar(40_000.0),
            BoundSpec::None,
            false,
        )
        .unwrap();
        for j in 0..2 {
            assert!(u_ob_fast[j].is_finite());
            assert!((u_ob_fast[j] - u_ob_gen[j]).abs() < 1.0e-12);
            assert!((v_ob_fast[j] - v_ob_gen[j]).abs() < 1.0e-12);
            assert!((m_ob_fast[j] - m_ob_gen[j]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_column_integral_inf_with_skipna_false_returns_nan() {
        let ak = [0.0, 20_000.0, 30_000.0, 0.0];
        let bk = [0.0, 0.0, 0.4, 1.0];
        let p_half = [0.0, 25_000.0, 60_000.0, 100_000.0];
        let ps = [100_000.0, 100_000.0];
        let vals_1d = [1.0, f64::INFINITY, 2.0, 1.0, f64::NEG_INFINITY, 2.0];
        let vals_strided = [1.0, 1.0, f64::INFINITY, f64::NEG_INFINITY, 2.0, 2.0];
        let cfg = ColumnIntegralConfig {
            skipna: false,
            ..ColumnIntegralConfig::default()
        };

        let out_hyb = column_integral(
            &vals_1d,
            2,
            3,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            cfg,
        )
        .unwrap();
        assert!(out_hyb.iter().all(|v| v.is_nan()));

        let out_hyb_s = column_integral_strided(
            &vals_strided,
            1,
            3,
            2,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            cfg,
        )
        .unwrap();
        assert!(out_hyb_s.iter().all(|v| v.is_nan()));

        let out_hp = column_integral(
            &vals_1d,
            2,
            3,
            VerticalCoord::<f64>::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            cfg,
        )
        .unwrap();
        assert!(out_hp.iter().all(|v| v.is_nan()));

        // Energy fast paths (explicit & hydrostatic, 1D & strided) must return NaN on Inf with skipna=false.
        let t_1d = [250.0, f64::INFINITY, 280.0, 250.0, 270.0, 285.0];
        let q_1d = [1e-3, 3e-3, 5e-3, 1e-3, 3e-3, 5e-3];
        let phi_1d = [90_000.0, 40_000.0, 5_000.0, 90_000.0, 40_000.0, 5_000.0];
        let u_1d = [10.0; 6];
        let v_1d = [5.0; 6];
        let e_1d = diagnose_column_energy(
            &t_1d,
            Some(&q_1d),
            Some(&phi_1d),
            Some(&u_1d),
            Some(&v_1d),
            BoundSpec::None,
            2,
            3,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        assert!(e_1d.dse[0].is_nan() && e_1d.mse.as_ref().unwrap()[0].is_nan());
        assert!(e_1d.ke.as_ref().unwrap()[0].is_finite());

        let t_str = [250.0, 250.0, f64::INFINITY, 270.0, 280.0, 285.0];
        let e_str_exp = diagnose_column_energy_strided(
            &t_str,
            Some(&q_1d),
            Some(&phi_1d),
            Some(&u_1d),
            Some(&v_1d),
            BoundSpec::None,
            1,
            3,
            2,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        assert!(e_str_exp.dse[0].is_nan() && e_str_exp.mse.as_ref().unwrap()[0].is_nan());
        assert!(e_str_exp.ke.as_ref().unwrap()[0].is_finite());

        let e_str_hyd = diagnose_column_energy_strided(
            &t_str,
            Some(&q_1d),
            None,
            Some(&u_1d),
            Some(&v_1d),
            BoundSpec::None,
            1,
            3,
            2,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        assert!(e_str_hyd.dse[0].is_nan() && e_str_hyd.mse.as_ref().unwrap()[0].is_nan());
        assert!(e_str_hyd.ke.as_ref().unwrap()[0].is_finite());
    }
}

//! Pure-Rust ECMWF OpenIFS CY49R1 weather diagnostic kernels:
//! - [`diagnose_freezing_level_hybrid`], [`diagnose_freezing_level_pressure`]:
//!   `FPZ0` 0°C isotherm / freezing level height (`m`) and pressure (`Pa`) with
//!   `"highest"`, `"lowest"`, and `"surface_zero"` multi-inversion modes.
//! - [`diagnose_wind_gust`]: `FPGUST` / `FG10` operational 10 m turbulent + stability +
//!   Bechtold–Bidlot deep-convective downdraft wind gust (`max_gust >= |u10|`).
//! - [`diagnose_precipitation_type_hybrid`], [`diagnose_precipitation_type_pressure`]:
//!   `PTYPE` thermodynamic / wet-bulb column classification into WMO code-table 4.201
//!   (`0=dry`, `1=rain`, `3=freezing_rain`, `5=snow`, `6=wet_snow`, `7=sleet`, `8=ice_pellets`).
//! - [`diagnose_cloud_base_hybrid`], [`diagnose_cloud_base_pressure`]:
//!   3D cloud-fraction base (`>= 0.01`) and BKN ceiling (`> 0.5` / 4 octas) heights
//!   with optional LCL thermodynamic fallback.
//!
//! All column kernels execute in 256-column cache-resident tiles
//! (`VERTICAL_TILE_COLS = 256`), reuse per-worker thread-local scratch via Rayon
//! `try_for_each_init` (zero per-tile or full-grid scratch allocations), support
//! native `f32`/`f64`, and handle arbitrary `(n_outer, nlev, n_inner)` strided layouts.

use std::any::Any;

use fullpos_core::constants::DEFAULT_GUST_STAB_RATIO;
use fullpos_core::{wind_gust_turbulent_term_with_ratio, FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::fast_math::{fast_exp_f64, fast_foew_and_fodlew_f64_with_tc, fast_ln_f64, foqs_with_tc};
use crate::hydrostatic::{gprcp_point_with, validate_hybrid_ab, HybridTopPrefix};
use crate::ocean::{StridedLayout, SurfaceLayout};
use crate::pp_chain::{ppsta_t_fast_with_tc, should_parallelize};
use crate::stream_state::{
    eval_gphpre_layer_fast, validate_hybrid_coeffs, validate_hybrid_monotonicity_range, FloatSlice,
    RowBuf,
};

/// Multi-inversion crossing mode for OpenIFS `FPZ0` freezing-level diagnosis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreezingCrossingMode {
    /// Highest (top-most) freezing crossing in the column (OpenIFS default).
    Highest,
    /// Lowest (bottom-most) freezing crossing above the surface.
    Lowest,
    /// Return surface elevation/pressure immediately whenever lowest level <= `target_temp`,
    /// otherwise return the lowest crossing upward from the surface.
    SurfaceZero,
}

/// Handling of columns that are sub-freezing everywhere (`max(T) < target_temp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubfreezingMode {
    /// Return `NaN` when the column has no crossing and is sub-freezing everywhere.
    Nan,
    /// Clamp to surface elevation and surface pressure (`0 m AGL`).
    Surface,
}

/// Output buffers for OpenIFS `FPZ0` freezing-level diagnosis.
#[derive(Debug, Clone)]
pub struct FreezingLevelResult<T> {
    /// Freezing-level height above sea level \[m\] (`z_sfc + height_above_orography`).
    pub height: Vec<T>,
    /// Freezing-level height above surface/orography \[m\].
    pub height_above_orography: Vec<T>,
    /// Freezing-level pressure \[Pa\].
    pub pressure: Vec<T>,
}

/// Output buffers for cloud base and BKN ceiling diagnosis.
#[derive(Debug, Clone)]
pub struct CloudBaseResult<T> {
    /// Cloud base height above sea level \[m\] (`NaN` where clear sky unless LCL fallback).
    pub cloud_base: Vec<T>,
    /// Broken-sky (BKN, > 4 octas) ceiling height above sea level \[m\] (`NaN` where absent).
    pub ceiling: Vec<T>,
    /// Cloud base height above surface/orography \[m\].
    pub cloud_base_above_orography: Vec<T>,
    /// Broken-sky ceiling height above surface/orography \[m\].
    pub ceiling_above_orography: Vec<T>,
    /// Cloud base pressure \[Pa\] when pressure levels or hybrid coordinates are supplied.
    pub cloud_base_pressure: Option<Vec<T>>,
    /// Broken-sky ceiling pressure \[Pa\] when pressure levels or hybrid coordinates are supplied.
    pub ceiling_pressure: Option<Vec<T>>,
}

// ===========================================================================
// Strided / Surface Layout & Fast Math Helpers
// ===========================================================================

/// Detect whether a pressure column is bottom-to-top (`p_first > p_last`), ignoring leading/trailing `NaN`s.
#[inline]
fn detect_reversed_descending_pressure(p_col: &[f64]) -> bool {
    let mut first = None;
    let mut last = None;
    for &v in p_col {
        if v.is_finite() && v > 0.0 {
            if first.is_none() {
                first = Some(v);
            }
            last = Some(v);
        }
    }
    matches!((first, last), (Some(a), Some(b)) if a > b)
}

/// Detect whether a height column is bottom-to-top (`h_first < h_last`), ignoring leading/trailing `NaN`s.
#[inline]
fn detect_reversed_ascending_height(h_col: &[f64]) -> bool {
    let mut first = None;
    let mut last = None;
    for &v in h_col {
        if v.is_finite() {
            if first.is_none() {
                first = Some(v);
            }
            last = Some(v);
        }
    }
    matches!((first, last), (Some(a), Some(b)) if a < b)
}

#[inline]
fn alloc_subtile_vec<T: Copy>(cap: usize, fill: T) -> Vec<T> {
    if cap > 0 {
        vec![fill; cap]
    } else {
        Vec::new()
    }
}

#[derive(Clone, Copy)]
enum WeatherStrided<'a> {
    Uniform1D(FloatSlice<'a>),
    Spatial2D(FloatSlice<'a>),
    Full3D(FloatSlice<'a>),
}

impl<'a> WeatherStrided<'a> {
    #[inline]
    fn from_layout<T: FullposFloat>(layout: StridedLayout<'a, T>) -> Self {
        match layout {
            StridedLayout::Uniform1D(s) => Self::Uniform1D(FloatSlice::from_slice(s)),
            StridedLayout::Spatial2D(s) => Self::Spatial2D(FloatSlice::from_slice(s)),
            StridedLayout::Full3D(s) => Self::Full3D(FloatSlice::from_slice(s)),
        }
    }

    fn validate(&self, n_outer: usize, nlev: usize, n_inner: usize, name: &str) -> Result<()> {
        let expected = match self {
            Self::Uniform1D(_) => nlev,
            Self::Spatial2D(_) => nlev * n_inner,
            Self::Full3D(_) => n_outer * nlev * n_inner,
        };
        let actual = match self {
            Self::Uniform1D(s) | Self::Spatial2D(s) | Self::Full3D(s) => s.len(),
        };
        if actual != expected {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {expected}"),
                actual.to_string(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn gather_tile_broadcast(
        &self,
        outer: usize,
        col_start: usize,
        tile_len: usize,
        nlev: usize,
        n_inner: usize,
        dst: &mut [f64],
    ) {
        match *self {
            Self::Uniform1D(s) => {
                for local_j in 0..tile_len {
                    s.copy_col(0, nlev, &mut dst[local_j * nlev..(local_j + 1) * nlev]);
                }
            }
            Self::Spatial2D(s) => {
                if n_inner == 1 {
                    s.copy_col(0, nlev, dst);
                } else {
                    for k in 0..nlev {
                        s.copy_strided_row(k * n_inner + col_start, tile_len, nlev, dst, k);
                    }
                }
            }
            Self::Full3D(s) => {
                if n_inner == 1 {
                    s.copy_col(outer * nlev, nlev, dst);
                } else {
                    let outer_base = outer * nlev * n_inner;
                    for k in 0..nlev {
                        s.copy_strided_row(
                            outer_base + k * n_inner + col_start,
                            tile_len,
                            nlev,
                            dst,
                            k,
                        );
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn get_at(&self, outer: usize, k: usize, col: usize, nlev: usize, n_inner: usize) -> f64 {
        match *self {
            Self::Uniform1D(s) => s.get_f64(k),
            Self::Spatial2D(s) => s.get_f64(k * n_inner + col),
            Self::Full3D(s) => s.get_f64((outer * nlev + k) * n_inner + col),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn read_row_f64<'b>(
        &self,
        outer: usize,
        k: usize,
        col_start: usize,
        tile_len: usize,
        nlev: usize,
        n_inner: usize,
        buf: &'b mut RowBuf,
    ) -> &'b [f64]
    where
        'a: 'b,
    {
        match *self {
            Self::Uniform1D(_) => unreachable!("Uniform1D handled by scalar path"),
            Self::Spatial2D(s) => s.read_slice_f64(k * n_inner + col_start, tile_len, buf),
            Self::Full3D(s) => {
                let outer_base = outer * nlev * n_inner;
                s.read_slice_f64(outer_base + k * n_inner + col_start, tile_len, buf)
            }
        }
    }
}

/// Require hybrid half-level pressures `ak[k] + bk[k] * p_s` to be finite, non-negative and
/// strictly ascending (top-down, OpenIFS ordering) at both surface-pressure extremes.
pub(crate) fn validate_ascending_half_pressure_range(
    ak: &[f64],
    bk: &[f64],
    ps_min: f64,
    ps_max: f64,
) -> Result<()> {
    let nlev = ak.len().saturating_sub(1);
    for p_s in [ps_min, ps_max] {
        let mut prev = ak[0] + bk[0] * p_s;
        if !prev.is_finite() || prev < 0.0 {
            return Err(FullposError::InvalidArgument(
                "hybrid half-level pressures must be finite and non-negative".to_string(),
            ));
        }
        for k in 1..=nlev {
            let v = ak[k] + bk[k] * p_s;
            if !v.is_finite() || v <= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "hybrid half-level pressures must be strictly ascending (index {k}: {prev} -> {v})"
                )));
            }
            prev = v;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum WeatherSurface<'a> {
    Spatial1D(FloatSlice<'a>),
    Full2D(FloatSlice<'a>),
}

impl<'a> WeatherSurface<'a> {
    #[inline]
    fn from_layout<T: FullposFloat>(layout: SurfaceLayout<'a, T>) -> Self {
        match layout {
            SurfaceLayout::Spatial1D(s) => Self::Spatial1D(FloatSlice::from_slice(s)),
            SurfaceLayout::Full2D(s) => Self::Full2D(FloatSlice::from_slice(s)),
        }
    }

    fn validate(&self, n_outer: usize, n_inner: usize, name: &str) -> Result<()> {
        let expected = match self {
            Self::Spatial1D(_) => n_inner,
            Self::Full2D(_) => n_outer * n_inner,
        };
        let actual = match self {
            Self::Spatial1D(s) | Self::Full2D(s) => s.len(),
        };
        if actual != expected {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {expected}"),
                actual.to_string(),
            ));
        }
        Ok(())
    }

    /// `(min, max)` over finite positive values; `None` when no such value exists.
    fn finite_positive_range(&self) -> Option<(f64, f64)> {
        let (Self::Spatial1D(s) | Self::Full2D(s)) = *self;
        let mut range: Option<(f64, f64)> = None;
        for i in 0..s.len() {
            let p = s.get_f64(i);
            if p.is_finite() && p > 0.0 {
                range = Some(range.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))));
            }
        }
        range
    }

    #[inline(always)]
    fn get_f64(&self, outer: usize, col: usize, n_inner: usize) -> f64 {
        match *self {
            Self::Spatial1D(s) => s.get_f64(col),
            Self::Full2D(s) => s.get_f64(outer * n_inner + col),
        }
    }

    fn any_below_top(&self, ak0: f64, bk0: f64, top_pressure: f64) -> bool {
        match *self {
            Self::Spatial1D(FloatSlice::F64(s)) | Self::Full2D(FloatSlice::F64(s)) => {
                s.iter().any(|&v| ak0 + bk0 * v <= top_pressure)
            }
            Self::Spatial1D(FloatSlice::F32(s)) | Self::Full2D(FloatSlice::F32(s)) => {
                s.iter().any(|&v| ak0 + bk0 * f64::from(v) <= top_pressure)
            }
        }
    }
}

enum OutBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl OutBuf {
    #[inline]
    fn zeroed<T: FullposFloat>(len: usize) -> Self {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            Self::F64(vec![0.0_f64; len])
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            Self::F32(vec![0.0_f32; len])
        } else {
            unreachable!("FullposFloat is only implemented for f32 and f64")
        }
    }

    #[inline]
    fn into_vec<T: FullposFloat>(self) -> Result<Vec<T>> {
        let mut out = Vec::<T>::new();
        let out_any: &mut dyn Any = &mut out;
        match self {
            Self::F32(v) => {
                let dst = out_any.downcast_mut::<Vec<f32>>().ok_or_else(|| {
                    FullposError::InvalidArgument("OutBuf::F32 must match T = f32".to_string())
                })?;
                *dst = v;
            }
            Self::F64(v) => {
                let dst = out_any.downcast_mut::<Vec<f64>>().ok_or_else(|| {
                    FullposError::InvalidArgument("OutBuf::F64 must match T = f64".to_string())
                })?;
                *dst = v;
            }
        }
        Ok(out)
    }

    #[inline]
    fn as_mut(&mut self) -> OutSliceMut<'_> {
        match self {
            Self::F32(v) => OutSliceMut::F32(v.as_mut_slice()),
            Self::F64(v) => OutSliceMut::F64(v.as_mut_slice()),
        }
    }
}

enum OutSliceMut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl<'a> OutSliceMut<'a> {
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
    fn set_zero(&mut self, idx: usize) {
        match self {
            Self::F32(s) => s[idx] = 0.0,
            Self::F64(s) => s[idx] = 0.0,
        }
    }

    fn into_chunks(self, chunk_size: usize) -> Vec<OutSliceMut<'a>> {
        match self {
            Self::F32(s) => s.chunks_mut(chunk_size).map(OutSliceMut::F32).collect(),
            Self::F64(s) => s.chunks_mut(chunk_size).map(OutSliceMut::F64).collect(),
        }
    }
}

struct FreezingHybridScratch {
    first_valid: Vec<i32>,
    last_valid: Vec<i32>,
    gap: Vec<bool>,
    first_up: Vec<i32>,
    first_any: Vec<i32>,
    last_any: Vec<i32>,
    prev_t: Vec<f64>,
    row_buf: RowBuf,
}

impl FreezingHybridScratch {
    fn new(sub_tile: usize) -> Self {
        Self {
            first_valid: vec![-1; sub_tile],
            last_valid: vec![-1; sub_tile],
            gap: vec![false; sub_tile],
            first_up: vec![-1; sub_tile],
            first_any: vec![-1; sub_tile],
            last_any: vec![-1; sub_tile],
            prev_t: vec![f64::NAN; sub_tile],
            row_buf: RowBuf::new(),
        }
    }
}

/// Reusable per-worker scratch buffers allocated once per Rayon thread via `try_for_each_init`.
struct WeatherTileScratch {
    t_tile: Vec<f64>,
    p_tile: Vec<f64>,
    q_tile: Vec<f64>,
    h_tile: Vec<f64>,
    cc_tile: Vec<f64>,
    z_buf: Vec<f64>,
    wet_mask: Vec<bool>,
    kb_arr: Vec<i32>,
    k_base_arr: Vec<i32>,
    k_ceil_arr: Vec<i32>,
    cc_base_val: Vec<f64>,
    cc_ceil_val: Vec<f64>,
    row_buf: RowBuf,
}

impl WeatherTileScratch {
    fn new_pressure_fz(nlev: usize, has_gh: bool, has_q: bool, sub_tile: usize) -> Self {
        Self {
            t_tile: vec![0.0; sub_tile * nlev],
            p_tile: vec![0.0; sub_tile * nlev],
            q_tile: if has_q {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            h_tile: if has_gh {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            cc_tile: Vec::new(),
            z_buf: vec![0.0; nlev],
            wet_mask: Vec::new(),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
            row_buf: RowBuf::new(),
        }
    }

    fn new_hybrid_ptype(nlev: usize, sub_tile: usize) -> Self {
        Self {
            t_tile: vec![0.0; sub_tile * nlev],
            p_tile: Vec::new(),
            q_tile: Vec::new(),
            h_tile: Vec::new(),
            cc_tile: Vec::new(),
            z_buf: Vec::new(),
            wet_mask: alloc_subtile_vec(sub_tile, true),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
            row_buf: RowBuf::new(),
        }
    }

    fn new_pressure_ptype(nlev: usize, sub_tile: usize) -> Self {
        Self {
            t_tile: vec![0.0; sub_tile * nlev],
            p_tile: vec![0.0; sub_tile * nlev],
            q_tile: Vec::new(),
            h_tile: Vec::new(),
            cc_tile: Vec::new(),
            z_buf: Vec::new(),
            wet_mask: alloc_subtile_vec(sub_tile, true),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
            row_buf: RowBuf::new(),
        }
    }

    fn new_hybrid_cloud(sub_tile: usize) -> Self {
        Self {
            t_tile: Vec::new(),
            p_tile: Vec::new(),
            q_tile: Vec::new(),
            h_tile: Vec::new(),
            cc_tile: Vec::new(),
            z_buf: Vec::new(),
            wet_mask: Vec::new(),
            kb_arr: alloc_subtile_vec(sub_tile, -1),
            k_base_arr: alloc_subtile_vec(sub_tile, -1),
            k_ceil_arr: alloc_subtile_vec(sub_tile, -1),
            cc_base_val: alloc_subtile_vec(sub_tile, f64::NAN),
            cc_ceil_val: alloc_subtile_vec(sub_tile, f64::NAN),
            row_buf: RowBuf::new(),
        }
    }

    fn new_pressure_cloud(
        nlev: usize,
        has_p: bool,
        has_h: bool,
        has_t: bool,
        has_q: bool,
        sub_tile: usize,
    ) -> Self {
        Self {
            t_tile: if has_t {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            p_tile: if has_p {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            q_tile: if has_q {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            h_tile: if has_h {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            cc_tile: vec![0.0; sub_tile * nlev],
            z_buf: vec![0.0; nlev],
            wet_mask: Vec::new(),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
            row_buf: RowBuf::new(),
        }
    }
}

/// Process column-tiled sub-chunks across `(n_outer, n_inner)` with `tile_len <= sub_tile`.
#[inline]
fn tile_bounds(
    global_start: usize,
    chunk_len: usize,
    n_inner: usize,
    sub_tile: usize,
) -> (usize, usize, usize) {
    let outer = global_start / n_inner;
    let col_start = global_start % n_inner;
    let same_outer_rem = n_inner - col_start;
    let tile_len = chunk_len.min(same_outer_rem).min(sub_tile);
    (outer, col_start, tile_len)
}

#[inline]
fn write_nan_freezing(
    h: &mut OutSliceMut<'_>,
    h_agl: &mut OutSliceMut<'_>,
    p: &mut OutSliceMut<'_>,
    idx: usize,
) {
    h.set_f64(idx, f64::NAN);
    h_agl.set_f64(idx, f64::NAN);
    p.set_f64(idx, f64::NAN);
}

#[inline]
fn write_nan_cloud(
    base_c: &mut OutSliceMut<'_>,
    ceil_c: &mut OutSliceMut<'_>,
    bagl_c: &mut OutSliceMut<'_>,
    cagl_c: &mut OutSliceMut<'_>,
    pb_c: &mut Option<OutSliceMut<'_>>,
    pc_c: &mut Option<OutSliceMut<'_>>,
    idx: usize,
) {
    base_c.set_f64(idx, f64::NAN);
    ceil_c.set_f64(idx, f64::NAN);
    bagl_c.set_f64(idx, f64::NAN);
    cagl_c.set_f64(idx, f64::NAN);
    if let Some(ref mut pbs) = pb_c {
        pbs.set_f64(idx, f64::NAN);
    }
    if let Some(ref mut pcs) = pc_c {
        pcs.set_f64(idx, f64::NAN);
    }
}

fn build_weather_hybrid_prefix(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    surface_pressure: WeatherSurface<'_>,
    top_pressure: f64,
) -> Result<(bool, HybridTopPrefix)> {
    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let has_zero_top = surface_pressure.any_below_top(ak[0], bk[0], top_pressure);
    let prefix =
        HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, top_pressure, true)?;
    Ok((has_zero_top, prefix))
}

/// Compute single hybrid layer `(presf_k, lnpr_k, alph_k)` reusing `HybridTopPrefix` when `k < prefix.n_pure_p`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn hybrid_layer_hydrostatic(
    k: usize,
    ak: &[f64],
    bk: &[f64],
    ps: f64,
    p_bot: f64,
    has_zero_top: bool,
    top_pressure: f64,
    prefix: &HybridTopPrefix,
) -> Result<(f64, f64, f64, f64)> {
    if k < prefix.n_pure_p {
        return Ok((
            prefix.presh[k],
            prefix.presf[k],
            prefix.lnpr[k],
            prefix.alph[k],
        ));
    }
    let p_top = ak[k] + bk[k] * ps;
    if p_bot <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive half-level pressure at level {}: {p_bot}",
            k + 1
        )));
    }
    let dp = p_bot - p_top;
    if !p_top.is_finite() || !p_bot.is_finite() || !dp.is_finite() || dp <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive pressure thickness at layer {k}: {dp}"
        )));
    }
    if !(k == 0 && has_zero_top) && p_top <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive half-level pressure at level {k}: {p_top}"
        )));
    }
    let (lnpr_k, alph_k) = eval_gphpre_layer_fast(p_top, p_bot, k == 0, has_zero_top, top_pressure);
    let pf_k = 0.5 * (p_top + p_bot);
    Ok((p_top, pf_k, lnpr_k, alph_k))
}

// ===========================================================================
// 1. OpenIFS `FPZ0` — 0°C Isotherm / Freezing Level Height & Pressure
// ===========================================================================

/// Single-pass scan finding crossing bracket `[k, k+1]` and valid span `(k_top, k_bot)` from temperature alone.
#[inline]
fn find_freezing_bracket_t(
    t: &[f64],
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
) -> Option<(usize, usize, Option<usize>)> {
    let mut first_valid: Option<usize> = None;
    let mut last_valid: Option<usize> = None;
    let mut first_up: Option<usize> = None;
    let mut first_any: Option<usize> = None;
    let mut last_any: Option<usize> = None;
    let mut prev_t = f64::NAN;
    let mut prev_valid = false;

    for (k, &tv) in t.iter().enumerate() {
        if !tv.is_finite() {
            continue;
        }
        if first_valid.is_none() {
            first_valid = Some(k);
        } else if last_valid != Some(k - 1) {
            return None;
        }
        if prev_valid {
            if first_up.is_none() && prev_t <= target_temp && tv >= target_temp {
                first_up = Some(k - 1);
            }
            if (prev_t - target_temp) * (tv - target_temp) <= 0.0 {
                if first_any.is_none() {
                    first_any = Some(k - 1);
                }
                last_any = Some(k - 1);
            }
        }
        last_valid = Some(k);
        prev_t = tv;
        prev_valid = true;
    }

    let (k_top, k_bot) = match (first_valid, last_valid) {
        (Some(a), Some(b)) if b > a => (a, b),
        _ => return None,
    };

    if crossing_mode == FreezingCrossingMode::SurfaceZero && t[k_bot] <= target_temp {
        return Some((k_top, k_bot, None));
    }

    let bracket = match crossing_mode {
        FreezingCrossingMode::Highest => first_up.or(first_any),
        FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero => last_any,
    };
    Some((k_top, k_bot, bracket))
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_freezing_bracket(
    t0: f64,
    t1: f64,
    p0: f64,
    p1: f64,
    z0: f64,
    z1: f64,
    z_sfc: f64,
    target_temp: f64,
) -> (f64, f64, f64) {
    let dt = t1 - t0;
    let w = if dt.abs() <= 1.0e-12 {
        0.5
    } else {
        ((target_temp - t0) / dt).clamp(0.0, 1.0)
    };
    let ln_p0 = fast_ln_f64(p0);
    let ln_p1 = fast_ln_f64(p1);
    let p_iso = fast_exp_f64(ln_p0 + w * (ln_p1 - ln_p0));
    let z_iso = z0 + w * (z1 - z0);
    (z_iso, z_iso - z_sfc, p_iso)
}

#[inline(always)]
pub(crate) fn is_freezing_surface_zero(
    crossing_mode: FreezingCrossingMode,
    t_bot: f64,
    target_temp: f64,
) -> bool {
    crossing_mode == FreezingCrossingMode::SurfaceZero && t_bot.is_finite() && t_bot <= target_temp
}

#[inline(always)]
pub(crate) fn is_subfreezing_surface_fallback(
    subfreezing_mode: SubfreezingMode,
    t_bot: f64,
    target_temp: f64,
) -> bool {
    subfreezing_mode == SubfreezingMode::Surface && t_bot.is_finite() && t_bot < target_temp
}

#[inline(always)]
pub(crate) fn freezing_crossing_accept(
    crossing_mode: FreezingCrossingMode,
    t_upper: f64,
    t_lower: f64,
    target_temp: f64,
    already_found: bool,
    found_up: &mut u8,
) -> bool {
    match crossing_mode {
        FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero => !already_found,
        FreezingCrossingMode::Highest => {
            let is_up_cooling = t_lower >= target_temp && t_upper <= target_temp;
            if is_up_cooling {
                *found_up = 1;
                true
            } else {
                *found_up == 0
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_fz_sample(
    first_valid: &mut [i32],
    last_valid: &mut [i32],
    gap: &mut [bool],
    first_up: &mut [i32],
    first_any: &mut [i32],
    last_any: &mut [i32],
    prev_t: &mut [f64],
    local_j: usize,
    k_i: i32,
    tv: f64,
    target_temp: f64,
) {
    if !tv.is_finite() {
        return;
    }
    if first_valid[local_j] < 0 {
        first_valid[local_j] = k_i;
    } else if last_valid[local_j] != k_i - 1 {
        gap[local_j] = true;
    }
    if last_valid[local_j] >= 0 {
        let p = prev_t[local_j];
        if first_up[local_j] < 0 && p <= target_temp && tv >= target_temp {
            first_up[local_j] = k_i - 1;
        }
        if (p - target_temp) * (tv - target_temp) <= 0.0 {
            if first_any[local_j] < 0 {
                first_any[local_j] = k_i - 1;
            }
            last_any[local_j] = k_i - 1;
        }
    }
    last_valid[local_j] = k_i;
    prev_t[local_j] = tv;
}

#[allow(clippy::type_complexity)]
fn run_3_out_tiles<C: Sync, S>(
    out_a: &mut OutBuf,
    out_b: &mut OutBuf,
    out_c: &mut OutBuf,
    total_cols: usize,
    nlev: usize,
    ctx: &C,
    init_sc: impl Fn() -> S + Send + Sync,
    run_chunk: fn(
        &C,
        usize,
        &mut OutSliceMut<'_>,
        &mut OutSliceMut<'_>,
        &mut OutSliceMut<'_>,
        &mut S,
    ) -> Result<()>,
) -> Result<()> {
    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        let tiles: Vec<_> = out_a
            .as_mut()
            .into_chunks(tile_cols)
            .into_iter()
            .zip(out_b.as_mut().into_chunks(tile_cols))
            .zip(out_c.as_mut().into_chunks(tile_cols))
            .enumerate()
            .map(|(tile_idx, ((a, b), c))| (tile_idx * tile_cols, a, b, c))
            .collect();
        tiles.into_par_iter().try_for_each_init(
            init_sc,
            |sc, (global_start, mut a, mut b, mut c)| {
                run_chunk(ctx, global_start, &mut a, &mut b, &mut c, sc)
            },
        )
    } else {
        let mut sc = init_sc();
        run_chunk(
            ctx,
            0,
            &mut out_a.as_mut(),
            &mut out_b.as_mut(),
            &mut out_c.as_mut(),
            &mut sc,
        )
    }
}

struct FreezingHybridCtx<'a> {
    temperature: WeatherStrided<'a>,
    specific_humidity: Option<WeatherStrided<'a>>,
    ak: &'a [f64],
    bk: &'a [f64],
    surface_pressure: WeatherSurface<'a>,
    z_sfc: Option<WeatherSurface<'a>>,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    thermo: CustomThermo,
    rg: f64,
    inv_rg: f64,
    top_pressure: f64,
    has_zero_top: bool,
    reversed: bool,
    prefix: &'a HybridTopPrefix,
    sub_tile: usize,
}

#[inline(never)]
fn run_freezing_hybrid_chunk(
    ctx: &FreezingHybridCtx<'_>,
    global_start: usize,
    h_chunk: &mut OutSliceMut<'_>,
    agl_chunk: &mut OutSliceMut<'_>,
    p_chunk: &mut OutSliceMut<'_>,
    sc: &mut FreezingHybridScratch,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let target_temp = ctx.target_temp;
    let chunk_len = h_chunk.len();
    let mut offset = 0;

    while offset < chunk_len {
        let (outer, col_start, tile_len) = tile_bounds(
            global_start + offset,
            chunk_len - offset,
            n_inner,
            ctx.sub_tile,
        );

        sc.first_valid[..tile_len].fill(-1);
        sc.last_valid[..tile_len].fill(-1);
        sc.gap[..tile_len].fill(false);
        sc.first_up[..tile_len].fill(-1);
        sc.first_any[..tile_len].fill(-1);
        sc.last_any[..tile_len].fill(-1);
        sc.prev_t[..tile_len].fill(f64::NAN);

        let is_uniform_or_1col =
            matches!(ctx.temperature, WeatherStrided::Uniform1D(_)) || n_inner == 1;
        for k in 0..nlev {
            let k_i = k as i32;
            let phys_k = if ctx.reversed { nlev - 1 - k } else { k };
            if is_uniform_or_1col {
                let tv = ctx
                    .temperature
                    .get_at(outer, phys_k, col_start, nlev, n_inner);
                record_fz_sample(
                    &mut sc.first_valid,
                    &mut sc.last_valid,
                    &mut sc.gap,
                    &mut sc.first_up,
                    &mut sc.first_any,
                    &mut sc.last_any,
                    &mut sc.prev_t,
                    0,
                    k_i,
                    tv,
                    target_temp,
                );
            } else {
                let row = ctx.temperature.read_row_f64(
                    outer,
                    phys_k,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.row_buf,
                );
                for (local_j, &tv) in row.iter().enumerate() {
                    record_fz_sample(
                        &mut sc.first_valid,
                        &mut sc.last_valid,
                        &mut sc.gap,
                        &mut sc.first_up,
                        &mut sc.first_any,
                        &mut sc.last_any,
                        &mut sc.prev_t,
                        local_j,
                        k_i,
                        tv,
                        target_temp,
                    );
                }
            }
        }
        if matches!(ctx.temperature, WeatherStrided::Uniform1D(_)) && tile_len > 1 {
            let fv0 = sc.first_valid[0];
            let lv0 = sc.last_valid[0];
            let g0 = sc.gap[0];
            let fu0 = sc.first_up[0];
            let fa0 = sc.first_any[0];
            let la0 = sc.last_any[0];
            let pt0 = sc.prev_t[0];
            sc.first_valid[1..tile_len].fill(fv0);
            sc.last_valid[1..tile_len].fill(lv0);
            sc.gap[1..tile_len].fill(g0);
            sc.first_up[1..tile_len].fill(fu0);
            sc.first_any[1..tile_len].fill(fa0);
            sc.last_any[1..tile_len].fill(la0);
            sc.prev_t[1..tile_len].fill(pt0);
        }

        for local_j in 0..tile_len {
            let col = col_start + local_j;
            let idx = offset + local_j;
            let ps_val = ctx.surface_pressure.get_f64(outer, col, n_inner);
            let zs_val = ctx
                .z_sfc
                .as_ref()
                .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));

            if !ps_val.is_finite()
                || ps_val <= 0.0
                || !zs_val.is_finite()
                || sc.gap[local_j]
                || sc.first_valid[local_j] < 0
                || sc.last_valid[local_j] <= sc.first_valid[local_j]
            {
                write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                continue;
            }

            let t_bot = sc.prev_t[local_j];
            if is_freezing_surface_zero(ctx.crossing_mode, t_bot, target_temp) {
                h_chunk.set_f64(idx, zs_val);
                agl_chunk.set_zero(idx);
                p_chunk.set_f64(idx, ps_val);
                continue;
            }

            let bracket = match ctx.crossing_mode {
                FreezingCrossingMode::Highest => {
                    if sc.first_up[local_j] >= 0 {
                        Some(sc.first_up[local_j] as usize)
                    } else if sc.first_any[local_j] >= 0 {
                        Some(sc.first_any[local_j] as usize)
                    } else {
                        None
                    }
                }
                FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero => {
                    if sc.last_any[local_j] >= 0 {
                        Some(sc.last_any[local_j] as usize)
                    } else {
                        None
                    }
                }
            };

            let Some(k_iso) = bracket else {
                if is_subfreezing_surface_fallback(ctx.subfreezing_mode, t_bot, target_temp) {
                    h_chunk.set_f64(idx, zs_val);
                    agl_chunk.set_zero(idx);
                    p_chunk.set_f64(idx, ps_val);
                } else {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                }
                continue;
            };

            // Integrate GPHPRE + GPGEO bottom-up ONLY from nlev-1 down to k_iso
            let mut phi_h_bot = zs_val * ctx.rg;
            let mut p_bot = ctx.ak[nlev] + ctx.bk[nlev] * ps_val;
            let mut z_lo = 0.0_f64;
            let mut z_hi = 0.0_f64;
            let mut p_lo = 0.0_f64;
            let mut p_hi = 0.0_f64;
            let mut t_lo = 0.0_f64;
            let mut t_hi = 0.0_f64;

            for k in (k_iso..nlev).rev() {
                let (p_top, pf_k, lnpr_k, alph_k) = hybrid_layer_hydrostatic(
                    k,
                    ctx.ak,
                    ctx.bk,
                    ps_val,
                    p_bot,
                    ctx.has_zero_top,
                    ctx.top_pressure,
                    ctx.prefix,
                )?;
                let phys_k = if ctx.reversed { nlev - 1 - k } else { k };
                let t_k = ctx.temperature.get_at(outer, phys_k, col, nlev, n_inner);
                let r_k = if let Some(ref q_layout) = ctx.specific_humidity {
                    let qv = q_layout.get_at(outer, phys_k, col, nlev, n_inner);
                    let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                    gprcp_point_with(q_safe, ctx.thermo).0
                } else {
                    ctx.thermo.rd()
                };
                let rt = r_k * t_k;
                let phi_f = phi_h_bot + alph_k * rt;
                phi_h_bot += rt * lnpr_k;
                p_bot = p_top;

                if k == k_iso + 1 {
                    z_lo = phi_f * ctx.inv_rg;
                    p_lo = pf_k;
                    t_lo = t_k;
                } else if k == k_iso {
                    z_hi = phi_f * ctx.inv_rg;
                    p_hi = pf_k;
                    t_hi = t_k;
                }
            }

            let (z_iso, z_agl, p_iso) = interpolate_freezing_bracket(
                t_hi,
                t_lo,
                p_hi,
                p_lo,
                z_hi,
                z_lo,
                zs_val,
                target_temp,
            );
            h_chunk.set_f64(idx, z_iso);
            agl_chunk.set_f64(idx, z_agl);
            p_chunk.set_f64(idx, p_iso);
        }
        offset += tile_len;
    }
    Ok(())
}

/// Diagnose OpenIFS `FPZ0` 0°C (or `target_temp`) isotherm height (`m`) and pressure (`Pa`) on hybrid model levels.
///
/// Reconstructs half/full pressures and bottom-up `GPGEO` geopotential per 256-column tile
/// (sub-tiled to 64 columns for L2 residency) with zero 3D intermediate arrays, handling
/// multi-inversion profiles via `crossing_mode` and sub-freezing columns via `subfreezing_mode`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_hybrid<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
) -> Result<FreezingLevelResult<T>> {
    diagnose_freezing_level_hybrid_with_constants(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        &ThermodynamicConstants::default(),
    )
}

/// Diagnose OpenIFS `FPZ0` isotherm height and pressure on hybrid levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_hybrid_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    constants: &ThermodynamicConstants,
) -> Result<FreezingLevelResult<T>> {
    let total_cols = n_outer * n_inner;
    let mut out_h = OutBuf::zeroed::<T>(total_cols);
    let mut out_h_agl = OutBuf::zeroed::<T>(total_cols);
    let mut out_p = OutBuf::zeroed::<T>(total_cols);
    let thermo = constants.into_effective_custom()?;
    diagnose_freezing_level_hybrid_core(
        WeatherStrided::from_layout(temperature),
        specific_humidity.map(WeatherStrided::from_layout),
        ak,
        bk,
        WeatherSurface::from_layout(surface_pressure),
        z_sfc.map(WeatherSurface::from_layout),
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        thermo,
        &mut out_h,
        &mut out_h_agl,
        &mut out_p,
    )?;
    Ok(FreezingLevelResult {
        height: out_h.into_vec()?,
        height_above_orography: out_h_agl.into_vec()?,
        pressure: out_p.into_vec()?,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_freezing_level_hybrid_core(
    temperature: WeatherStrided<'_>,
    specific_humidity: Option<WeatherStrided<'_>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: WeatherSurface<'_>,
    z_sfc: Option<WeatherSurface<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    thermo: CustomThermo,
    out_h: &mut OutBuf,
    out_h_agl: &mut OutBuf,
    out_p: &mut OutBuf,
) -> Result<()> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_freezing_level_hybrid requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if !target_temp.is_finite() || target_temp <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "target_temp must be positive and finite [K], got {target_temp}"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    surface_pressure.validate(n_outer, n_inner, "surface_pressure")?;
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    validate_hybrid_coeffs(ak, bk, nlev)?;
    let reversed = if let Some((ps_min, ps_max)) = surface_pressure.finite_positive_range() {
        validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?
    } else {
        validate_hybrid_monotonicity_range(ak, bk, nlev, 101325.0, 101325.0)?
    };
    let (ak_rev_buf, bk_rev_buf): (Vec<f64>, Vec<f64>) = if reversed {
        (
            ak.iter().copied().rev().collect(),
            bk.iter().copied().rev().collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let (ak_eff, bk_eff): (&[f64], &[f64]) = if reversed {
        (&ak_rev_buf, &bk_rev_buf)
    } else {
        (ak, bk)
    };

    let top_pressure = thermo.top_pressure();
    let (has_zero_top, prefix) =
        build_weather_hybrid_prefix(ak_eff, bk_eff, nlev, surface_pressure, top_pressure)?;

    let total_cols = n_outer * n_inner;
    let rg = thermo.g();
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let ctx = FreezingHybridCtx {
        temperature,
        specific_humidity,
        ak: ak_eff,
        bk: bk_eff,
        surface_pressure,
        z_sfc,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        thermo,
        rg,
        inv_rg: 1.0 / rg,
        top_pressure,
        has_zero_top,
        reversed,
        prefix: &prefix,
        sub_tile,
    };

    run_3_out_tiles(
        out_h,
        out_h_agl,
        out_p,
        total_cols,
        nlev,
        &ctx,
        || FreezingHybridScratch::new(sub_tile),
        run_freezing_hybrid_chunk,
    )
}

struct FreezingPressureCtx<'a> {
    temperature: WeatherStrided<'a>,
    pressure: WeatherStrided<'a>,
    geopotential_height: Option<WeatherStrided<'a>>,
    specific_humidity: Option<WeatherStrided<'a>>,
    z_sfc: Option<WeatherSurface<'a>>,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    thermo: CustomThermo,
    has_gh: bool,
    has_q: bool,
    sub_tile: usize,
}

#[inline(never)]
fn run_freezing_pressure_chunk(
    ctx: &FreezingPressureCtx<'_>,
    global_start: usize,
    h_chunk: &mut OutSliceMut<'_>,
    agl_chunk: &mut OutSliceMut<'_>,
    p_chunk: &mut OutSliceMut<'_>,
    sc: &mut WeatherTileScratch,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let chunk_len = h_chunk.len();
    let mut offset = 0;

    while offset < chunk_len {
        let (outer, col_start, tile_len) = tile_bounds(
            global_start + offset,
            chunk_len - offset,
            n_inner,
            ctx.sub_tile,
        );
        ctx.temperature.gather_tile_broadcast(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut sc.t_tile,
        );
        ctx.pressure.gather_tile_broadcast(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut sc.p_tile,
        );
        if let Some(ref gh_l) = ctx.geopotential_height {
            gh_l.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.h_tile);
        }
        if let Some(ref q_l) = ctx.specific_humidity {
            q_l.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.q_tile);
        }

        for local_j in 0..tile_len {
            let col = col_start + local_j;
            let idx = offset + local_j;
            let zs_val = ctx
                .z_sfc
                .as_ref()
                .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));
            if !zs_val.is_finite() {
                write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                continue;
            }

            let range = local_j * nlev..(local_j + 1) * nlev;
            let t_col = &mut sc.t_tile[range.clone()];
            let p_col = &mut sc.p_tile[range.clone()];

            if detect_reversed_descending_pressure(p_col) {
                t_col.reverse();
                p_col.reverse();
                if ctx.has_gh {
                    sc.h_tile[range.clone()].reverse();
                }
                if ctx.has_q {
                    sc.q_tile[range.clone()].reverse();
                }
            }

            // Locate contiguous valid levels (handles NaN-masked terrain pressure levels)
            let mut k_top = None;
            let mut k_bot = None;
            for k in 0..nlev {
                let valid = t_col[k].is_finite()
                    && p_col[k].is_finite()
                    && p_col[k] > 0.0
                    && (!ctx.has_gh || sc.h_tile[local_j * nlev + k].is_finite());
                if valid {
                    if k_top.is_none() {
                        k_top = Some(k);
                    }
                    k_bot = Some(k);
                }
            }
            let (ka, kb) = match (k_top, k_bot) {
                (Some(a), Some(b)) if b > a => (a, b),
                _ => {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    continue;
                }
            };
            let mut interior_ok = true;
            for k in ka..=kb {
                let valid = t_col[k].is_finite()
                    && p_col[k].is_finite()
                    && p_col[k] > 0.0
                    && (!ctx.has_gh || sc.h_tile[local_j * nlev + k].is_finite());
                if !valid {
                    interior_ok = false;
                    break;
                }
            }
            if !interior_ok {
                write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                continue;
            }

            let z_bot = if ctx.has_gh && ctx.z_sfc.is_none() {
                sc.h_tile[local_j * nlev + kb]
            } else {
                zs_val
            };
            let z_sfc_agl = if ctx.z_sfc.is_none() { z_bot } else { zs_val };

            if is_freezing_surface_zero(ctx.crossing_mode, t_col[kb], ctx.target_temp) {
                h_chunk.set_f64(idx, z_bot);
                agl_chunk.set_f64(idx, z_bot - z_sfc_agl);
                p_chunk.set_f64(idx, p_col[kb]);
                continue;
            }

            let Some((_, _, bracket)) =
                find_freezing_bracket_t(&t_col[ka..=kb], ctx.target_temp, ctx.crossing_mode)
            else {
                write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                continue;
            };
            let Some(rel_iso) = bracket else {
                if is_subfreezing_surface_fallback(ctx.subfreezing_mode, t_col[kb], ctx.target_temp)
                {
                    h_chunk.set_f64(idx, z_bot);
                    agl_chunk.set_f64(idx, z_bot - z_sfc_agl);
                    p_chunk.set_f64(idx, p_col[kb]);
                } else {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                }
                continue;
            };
            let k_iso = ka + rel_iso;

            let (z_hi, z_lo) = if ctx.has_gh {
                (
                    sc.h_tile[local_j * nlev + k_iso],
                    sc.h_tile[local_j * nlev + k_iso + 1],
                )
            } else {
                // Hydrostatic reconstruction bottom-up ONLY from kb down to k_iso
                let rd_over_g = ctx.thermo.rd() / ctx.thermo.g();
                let mut z_curr = zs_val;
                let mut z_lo_val = z_curr;
                for k in (k_iso..kb).rev() {
                    if k == k_iso {
                        z_lo_val = z_curr;
                    }
                    let tv_lo = if ctx.has_q {
                        let qv = sc.q_tile[local_j * nlev + k + 1];
                        let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                        t_col[k + 1] * (1.0 + ctx.thermo.retv() * q_safe)
                    } else {
                        t_col[k + 1]
                    };
                    let tv_hi = if ctx.has_q {
                        let qv = sc.q_tile[local_j * nlev + k];
                        let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                        t_col[k] * (1.0 + ctx.thermo.retv() * q_safe)
                    } else {
                        t_col[k]
                    };
                    let tv_mean = 0.5 * (tv_lo + tv_hi);
                    let dlnp = fast_ln_f64(p_col[k + 1] / p_col[k]);
                    z_curr += rd_over_g * tv_mean * dlnp;
                }
                (z_curr, z_lo_val)
            };

            let (z_iso, z_agl, p_iso) = interpolate_freezing_bracket(
                t_col[k_iso],
                t_col[k_iso + 1],
                p_col[k_iso],
                p_col[k_iso + 1],
                z_hi,
                z_lo,
                z_sfc_agl,
                ctx.target_temp,
            );
            h_chunk.set_f64(idx, z_iso);
            agl_chunk.set_f64(idx, z_agl);
            p_chunk.set_f64(idx, p_iso);
        }
        offset += tile_len;
    }
    Ok(())
}

/// Diagnose OpenIFS `FPZ0` 0°C isotherm height (`m`) and pressure (`Pa`) on pressure levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_pressure<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
) -> Result<FreezingLevelResult<T>> {
    diagnose_freezing_level_pressure_with_constants(
        temperature,
        pressure,
        geopotential_height,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        &ThermodynamicConstants::default(),
    )
}

/// Diagnose OpenIFS `FPZ0` isotherm height and pressure on pressure levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_pressure_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    constants: &ThermodynamicConstants,
) -> Result<FreezingLevelResult<T>> {
    let total_cols = n_outer * n_inner;
    let mut out_h = OutBuf::zeroed::<T>(total_cols);
    let mut out_h_agl = OutBuf::zeroed::<T>(total_cols);
    let mut out_p = OutBuf::zeroed::<T>(total_cols);
    let thermo = constants.into_effective_custom()?;
    diagnose_freezing_level_pressure_core(
        WeatherStrided::from_layout(temperature),
        WeatherStrided::from_layout(pressure),
        geopotential_height.map(WeatherStrided::from_layout),
        specific_humidity.map(WeatherStrided::from_layout),
        z_sfc.map(WeatherSurface::from_layout),
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        thermo,
        &mut out_h,
        &mut out_h_agl,
        &mut out_p,
    )?;
    Ok(FreezingLevelResult {
        height: out_h.into_vec()?,
        height_above_orography: out_h_agl.into_vec()?,
        pressure: out_p.into_vec()?,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_freezing_level_pressure_core(
    temperature: WeatherStrided<'_>,
    pressure: WeatherStrided<'_>,
    geopotential_height: Option<WeatherStrided<'_>>,
    specific_humidity: Option<WeatherStrided<'_>>,
    z_sfc: Option<WeatherSurface<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    thermo: CustomThermo,
    out_h: &mut OutBuf,
    out_h_agl: &mut OutBuf,
    out_p: &mut OutBuf,
) -> Result<()> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_freezing_level_pressure requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if !target_temp.is_finite() || target_temp <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "target_temp must be positive and finite [K], got {target_temp}"
        )));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    pressure.validate(n_outer, nlev, n_inner, "pressure")?;
    if let Some(ref gh) = geopotential_height {
        gh.validate(n_outer, nlev, n_inner, "geopotential_height")?;
    }
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    let total_cols = n_outer * n_inner;
    let has_gh = geopotential_height.is_some();
    let has_q = specific_humidity.is_some();
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let ctx = FreezingPressureCtx {
        temperature,
        pressure,
        geopotential_height,
        specific_humidity,
        z_sfc,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        thermo,
        has_gh,
        has_q,
        sub_tile,
    };

    run_3_out_tiles(
        out_h,
        out_h_agl,
        out_p,
        total_cols,
        nlev,
        &ctx,
        || WeatherTileScratch::new_pressure_fz(nlev, has_gh, has_q, sub_tile),
        run_freezing_pressure_chunk,
    )
}

// ===========================================================================
// 2. OpenIFS `FPGUST` / `FG10` — 10 m Wind Gust Parameterization
// ===========================================================================

#[inline(always)]
pub(crate) fn wind_gust_convective_term(
    spd850: f64,
    spd950: f64,
    convective_precip: Option<f64>,
    c_conv: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
) -> f64 {
    if !spd850.is_finite() || !spd950.is_finite() {
        return 0.0;
    }
    let shear = (spd850 - spd950).max(0.0);
    let weight = match convective_precip {
        Some(p_v) => {
            if !p_v.is_finite() || p_v <= conv_precip_threshold {
                0.0
            } else if conv_precip_scale > 0.0 {
                ((p_v - conv_precip_threshold) / conv_precip_scale).clamp(0.0, 1.0)
            } else {
                1.0
            }
        }
        None => 1.0,
    };
    c_conv * shear * weight
}

/// Validated configuration for 10 m wind gust diagnosis (`FPGUST` / `SPPGUST`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindGustConfig {
    /// Universal turbulent gust factor `C_ugn` (OpenIFS default `7.71`).
    pub c_ugn: f64,
    /// Convective downdraft wind-shear factor `C_conv` (OpenIFS CY49R1 default `0.3`).
    pub c_conv: f64,
    /// PBL depth scale `z_i` \[m\] (default `1000.0`).
    pub pbl_height: f64,
    /// Fallback roughness length `z0` \[m\] when `roughness_length` is omitted (default `0.03`).
    pub default_roughness: f64,
    /// Minimum convective precipitation threshold gating downdraft boost (default `0.0`).
    pub conv_precip_threshold: f64,
    /// Linear ramp scale above `conv_precip_threshold` (default `0.0`, step gate).
    pub conv_precip_scale: f64,
    /// von Karman constant `kappa` (default `0.4`).
    pub von_karman: f64,
    /// Lower pressure level for convective downdraft wind shear \[Pa\] (default `95_000.0`).
    pub shear_low_pressure_pa: f64,
    /// Upper pressure level for convective downdraft wind shear \[Pa\] (default `85_000.0`).
    pub shear_high_pressure_pa: f64,
    /// Maximum Obukhov stability parameter `|z_i / L|` clamp (default `1000.0`).
    pub zeta_max: f64,
    /// Maximum thermal stability proxy `|zeta|` clamp (default `500.0`).
    pub thermal_zeta_max: f64,
    /// Minimum mean surface-layer temperature floor \[K\] in thermal stability proxy (default `150.0`).
    pub t_bar_min_k: f64,
    /// Minimum 10 m wind speed floor [m s-1] in thermal stability proxy (default `2.0`).
    pub wind_floor_ms: f64,
    /// Minimum aerodynamic roughness length clamp \[m\] (default `1.0e-5`).
    pub z0_min_m: f64,
    /// Maximum aerodynamic roughness length clamp \[m\] (default `5.0`).
    pub z0_max_m: f64,
    /// Convective stability ratio `RUGNA / RUGNB` (default `0.5 / 12.0`).
    pub stab_ratio: f64,
    /// Anemometer reference height \[m\] for neutral `u*` and stability scaling (default `10.0`).
    pub ref_height_m: f64,
    /// Unstable surface-layer `u*` enhancement coefficient (default `0.1`).
    pub unstable_coeff: f64,
    /// Unstable surface-layer `u*` enhancement exponent (default `0.25`).
    pub unstable_exp: f64,
    /// Stable surface-layer `u*` damping coefficient (default `2.0`).
    pub stable_coeff: f64,
    /// Maximum stable surface-layer `u*` damping divisor (default `5.0`).
    pub stable_cap: f64,
}

impl Default for WindGustConfig {
    #[inline]
    fn default() -> Self {
        Self {
            c_ugn: 7.71,
            c_conv: 0.3,
            pbl_height: 1000.0,
            default_roughness: 0.03,
            conv_precip_threshold: 0.0,
            conv_precip_scale: 0.0,
            von_karman: 0.4,
            shear_low_pressure_pa: 95_000.0,
            shear_high_pressure_pa: 85_000.0,
            zeta_max: 1000.0,
            thermal_zeta_max: 500.0,
            t_bar_min_k: 150.0,
            wind_floor_ms: 2.0,
            z0_min_m: 1.0e-5,
            z0_max_m: 5.0,
            stab_ratio: DEFAULT_GUST_STAB_RATIO,
            ref_height_m: 10.0,
            unstable_coeff: 0.1,
            unstable_exp: 0.25,
            stable_coeff: 2.0,
            stable_cap: 5.0,
        }
    }
}

impl WindGustConfig {
    /// Validate that all wind-gust configuration fields are finite and physically consistent.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("pbl_height", self.pbl_height),
            ("default_roughness", self.default_roughness),
            ("von_karman", self.von_karman),
            ("shear_low_pressure_pa", self.shear_low_pressure_pa),
            ("shear_high_pressure_pa", self.shear_high_pressure_pa),
            ("zeta_max", self.zeta_max),
            ("thermal_zeta_max", self.thermal_zeta_max),
            ("t_bar_min_k", self.t_bar_min_k),
            ("wind_floor_ms", self.wind_floor_ms),
            ("z0_min_m", self.z0_min_m),
            ("z0_max_m", self.z0_max_m),
            ("ref_height_m", self.ref_height_m),
            ("unstable_exp", self.unstable_exp),
            ("stable_cap", self.stable_cap),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "WindGustConfig.{name} must be positive and finite, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("c_ugn", self.c_ugn),
            ("c_conv", self.c_conv),
            ("conv_precip_threshold", self.conv_precip_threshold),
            ("conv_precip_scale", self.conv_precip_scale),
            ("stab_ratio", self.stab_ratio),
            ("unstable_coeff", self.unstable_coeff),
            ("stable_coeff", self.stable_coeff),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "WindGustConfig.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        if self.z0_max_m < self.z0_min_m {
            return Err(FullposError::InvalidArgument(format!(
                "WindGustConfig.z0_max_m ({}) must be >= z0_min_m ({})",
                self.z0_max_m, self.z0_min_m
            )));
        }
        if self.shear_low_pressure_pa <= self.shear_high_pressure_pa {
            return Err(FullposError::InvalidArgument(format!(
                "WindGustConfig.shear_low_pressure_pa ({}) must be > shear_high_pressure_pa ({})",
                self.shear_low_pressure_pa, self.shear_high_pressure_pa
            )));
        }
        if self.stable_cap < 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "WindGustConfig.stable_cap must be >= 1.0, got {}",
                self.stable_cap
            )));
        }
        Ok(())
    }
}

pub(crate) fn validate_wind_gust_config(
    cfg: &WindGustConfig,
    has_t2m: bool,
    has_t_skin: bool,
) -> Result<()> {
    if has_t2m != has_t_skin {
        return Err(FullposError::InvalidArgument(
            "t2m and t_skin must be provided together for thermal stability proxy".to_string(),
        ));
    }
    cfg.validate()
}

struct WindGustCtx<'a> {
    u10: FloatSlice<'a>,
    v10: Option<FloatSlice<'a>>,
    u_star: Option<FloatSlice<'a>>,
    roughness_length: Option<FloatSlice<'a>>,
    obukhov_length: Option<FloatSlice<'a>>,
    t2m: Option<FloatSlice<'a>>,
    t_skin: Option<FloatSlice<'a>>,
    u850: Option<FloatSlice<'a>>,
    v850: Option<FloatSlice<'a>>,
    u950: Option<FloatSlice<'a>>,
    v950: Option<FloatSlice<'a>>,
    convective_precip: Option<FloatSlice<'a>>,
    cfg: WindGustConfig,
    default_ust_factor: f64,
    rg: f64,
}

#[inline(never)]
fn run_wind_gust_chunk(ctx: &WindGustCtx<'_>, start: usize, dst: &mut OutSliceMut<'_>) {
    let chunk_len = dst.len();
    let cfg = &ctx.cfg;
    for local_i in 0..chunk_len {
        let i = start + local_i;
        let u = ctx.u10.get_f64(i);
        let spd10 = match ctx.v10 {
            Some(v) => u.hypot(v.get_f64(i)),
            None => u.abs(),
        };
        if !spd10.is_finite() {
            dst.set_f64(local_i, f64::NAN);
            continue;
        }

        let zeta = if let Some(l_arr) = ctx.obukhov_length {
            let l = l_arr.get_f64(i);
            if !l.is_finite() {
                dst.set_f64(local_i, f64::NAN);
                continue;
            }
            if l == 0.0 {
                0.0
            } else {
                (cfg.pbl_height / l).clamp(-cfg.zeta_max, cfg.zeta_max)
            }
        } else if let (Some(t2), Some(ts)) = (ctx.t2m, ctx.t_skin) {
            let t2_v = t2.get_f64(i);
            let ts_v = ts.get_f64(i);
            if !t2_v.is_finite() || !ts_v.is_finite() {
                dst.set_f64(local_i, f64::NAN);
                continue;
            }
            let dt = ts_v - t2_v;
            let t_bar = (0.5 * (ts_v + t2_v)).max(cfg.t_bar_min_k);
            let u_eff = spd10.max(cfg.wind_floor_ms);
            (-ctx.rg * cfg.pbl_height * dt / (t_bar * u_eff * u_eff))
                .clamp(-cfg.thermal_zeta_max, cfg.thermal_zeta_max)
        } else {
            0.0
        };

        let ust = if let Some(us) = ctx.u_star {
            let v = us.get_f64(i);
            if !v.is_finite() {
                dst.set_f64(local_i, f64::NAN);
                continue;
            }
            v.max(0.0)
        } else {
            let ust_neutral = match ctx.roughness_length {
                Some(zr) => {
                    let v = zr.get_f64(i);
                    if !v.is_finite() {
                        dst.set_f64(local_i, f64::NAN);
                        continue;
                    }
                    let z0 = v.clamp(cfg.z0_min_m, cfg.z0_max_m);
                    cfg.von_karman * spd10 / (cfg.ref_height_m / z0 + 1.0).ln()
                }
                None => ctx.default_ust_factor * spd10,
            };
            let zeta_10 = zeta * (cfg.ref_height_m / cfg.pbl_height);
            if zeta_10 < 0.0 {
                ust_neutral * (1.0 - cfg.unstable_coeff * zeta_10).powf(cfg.unstable_exp)
            } else if zeta_10 > 0.0 {
                ust_neutral / (1.0 + cfg.stable_coeff * zeta_10).min(cfg.stable_cap)
            } else {
                ust_neutral
            }
        };

        let mut gust =
            wind_gust_turbulent_term_with_ratio(spd10, ust, zeta, cfg.c_ugn, cfg.stab_ratio);

        if let (Some(u8), Some(u9)) = (ctx.u850, ctx.u950) {
            let u8_v = u8.get_f64(i);
            let u9_v = u9.get_f64(i);
            let spd850 = match ctx.v850 {
                Some(v) => u8_v.hypot(v.get_f64(i)),
                None => u8_v.abs(),
            };
            let spd950 = match ctx.v950 {
                Some(v) => u9_v.hypot(v.get_f64(i)),
                None => u9_v.abs(),
            };
            let cp = ctx.convective_precip.map(|cp| cp.get_f64(i));
            gust += wind_gust_convective_term(
                spd850,
                spd950,
                cp,
                cfg.c_conv,
                cfg.conv_precip_threshold,
                cfg.conv_precip_scale,
            );
        }

        dst.set_f64(
            local_i,
            if gust.is_finite() {
                gust.max(spd10)
            } else {
                f64::NAN
            },
        );
    }
}

/// Diagnose 10 m wind gust [m s-1] using the ECMWF IFS Cy49r1 / OpenIFS `FPGUST`
/// formulation (Panofsky et al. 1977 turbulence + stability + Bechtold & Bidlot 2009
/// deep-convective downdraft shear boost), strictly enforcing `gust >= |u10|`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
) -> Result<Vec<T>> {
    diagnose_wind_gust_with_options(
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        c_ugn,
        c_conv,
        pbl_height,
        default_roughness,
        conv_precip_threshold,
        conv_precip_scale,
        None,
        0.4,
    )
}

/// Diagnose 10 m wind gust [m s-1] with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust_with_constants<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    diagnose_wind_gust_with_options(
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        c_ugn,
        c_conv,
        pbl_height,
        default_roughness,
        conv_precip_threshold,
        conv_precip_scale,
        Some(constants),
        0.4,
    )
}

/// Diagnose 10 m wind gust [m s-1] with optional custom [`ThermodynamicConstants`]
/// and von Karman constant (`von_karman`, default `0.4`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust_with_options<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    constants: Option<&ThermodynamicConstants>,
    von_karman: f64,
) -> Result<Vec<T>> {
    let cfg = WindGustConfig {
        c_ugn,
        c_conv,
        pbl_height,
        default_roughness,
        conv_precip_threshold,
        conv_precip_scale,
        von_karman,
        ..WindGustConfig::default()
    };
    diagnose_wind_gust_with_config(
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        &cfg,
        constants,
    )
}

/// Diagnose 10 m wind gust [m s-1] with a unified validated [`WindGustConfig`]
/// and optional [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust_with_config<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    config: &WindGustConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    let mut out = OutBuf::zeroed::<T>(u10.len());
    let thermo = resolve_custom_thermo(constants)?;
    diagnose_wind_gust_core(
        FloatSlice::from_slice(u10),
        v10.map(FloatSlice::from_slice),
        u_star.map(FloatSlice::from_slice),
        roughness_length.map(FloatSlice::from_slice),
        obukhov_length.map(FloatSlice::from_slice),
        t2m.map(FloatSlice::from_slice),
        t_skin.map(FloatSlice::from_slice),
        u850.map(FloatSlice::from_slice),
        v850.map(FloatSlice::from_slice),
        u950.map(FloatSlice::from_slice),
        v950.map(FloatSlice::from_slice),
        convective_precip.map(FloatSlice::from_slice),
        config,
        thermo,
        &mut out,
    )?;
    out.into_vec()
}

/// Internal `f64` entry point shared with [`crate::streaming_weather::StreamingWindGustAccumulator`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn diagnose_wind_gust_f64_with_config(
    u10: &[f64],
    v10: Option<&[f64]>,
    u_star: Option<&[f64]>,
    roughness_length: Option<&[f64]>,
    obukhov_length: Option<&[f64]>,
    t2m: Option<&[f64]>,
    t_skin: Option<&[f64]>,
    u850: Option<&[f64]>,
    v850: Option<&[f64]>,
    u950: Option<&[f64]>,
    v950: Option<&[f64]>,
    convective_precip: Option<&[f64]>,
    config: &WindGustConfig,
    thermo: CustomThermo,
) -> Result<Vec<f64>> {
    let mut out = OutBuf::F64(vec![0.0_f64; u10.len()]);
    diagnose_wind_gust_core(
        FloatSlice::F64(u10),
        v10.map(FloatSlice::F64),
        u_star.map(FloatSlice::F64),
        roughness_length.map(FloatSlice::F64),
        obukhov_length.map(FloatSlice::F64),
        t2m.map(FloatSlice::F64),
        t_skin.map(FloatSlice::F64),
        u850.map(FloatSlice::F64),
        v850.map(FloatSlice::F64),
        u950.map(FloatSlice::F64),
        v950.map(FloatSlice::F64),
        convective_precip.map(FloatSlice::F64),
        config,
        thermo,
        &mut out,
    )?;
    out.into_vec()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_wind_gust_core(
    u10: FloatSlice<'_>,
    v10: Option<FloatSlice<'_>>,
    u_star: Option<FloatSlice<'_>>,
    roughness_length: Option<FloatSlice<'_>>,
    obukhov_length: Option<FloatSlice<'_>>,
    t2m: Option<FloatSlice<'_>>,
    t_skin: Option<FloatSlice<'_>>,
    u850: Option<FloatSlice<'_>>,
    v850: Option<FloatSlice<'_>>,
    u950: Option<FloatSlice<'_>>,
    v950: Option<FloatSlice<'_>>,
    convective_precip: Option<FloatSlice<'_>>,
    config: &WindGustConfig,
    thermo: CustomThermo,
    out: &mut OutBuf,
) -> Result<()> {
    let n = u10.len();
    if n == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_wind_gust requires non-empty input".to_string(),
        ));
    }
    let check_opt = |opt: Option<FloatSlice<'_>>, name: &str| -> Result<()> {
        if let Some(s) = opt {
            if s.len() != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    s.len().to_string(),
                ));
            }
        }
        Ok(())
    };
    check_opt(v10, "v10")?;
    check_opt(u_star, "u_star")?;
    check_opt(roughness_length, "roughness_length")?;
    check_opt(obukhov_length, "obukhov_length")?;
    check_opt(t2m, "t2m")?;
    check_opt(t_skin, "t_skin")?;
    check_opt(u850, "u850")?;
    check_opt(v850, "v850")?;
    check_opt(u950, "u950")?;
    check_opt(v950, "v950")?;
    check_opt(convective_precip, "convective_precip")?;

    if u850.is_some() != u950.is_some() {
        return Err(FullposError::InvalidArgument(
            "u850 and u950 must both be provided for convective downdraft gust shear".to_string(),
        ));
    }
    validate_wind_gust_config(config, t2m.is_some(), t_skin.is_some())?;

    let z0_def = config
        .default_roughness
        .clamp(config.z0_min_m, config.z0_max_m);
    let default_ust_factor = config.von_karman / (config.ref_height_m / z0_def + 1.0).ln();
    let ctx = WindGustCtx {
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        cfg: *config,
        default_ust_factor,
        rg: thermo.g(),
    };

    let gust_chunk = fullpos_core::runtime_config::gust_chunk_size();
    if should_parallelize(n) {
        let chunks: Vec<_> = out.as_mut().into_chunks(gust_chunk);
        chunks
            .into_par_iter()
            .enumerate()
            .for_each(|(idx, mut chunk)| {
                run_wind_gust_chunk(&ctx, idx * gust_chunk, &mut chunk);
            });
    } else {
        run_wind_gust_chunk(&ctx, 0, &mut out.as_mut());
    }

    Ok(())
}

// ===========================================================================
// 3. OpenIFS `PTYPE` (WMO Code-Table 4.201) Precipitation Type
// ===========================================================================

/// Compute isobaric wet-bulb temperature `T_w` \[K\] at `(t [K], q [kg kg-1], p [Pa])`
/// using OpenIFS `YOETHF` saturation vapor pressure and fast `ln`/`exp` (`<= 2 ULP`).
#[inline]
pub(crate) fn wet_bulb_temperature_with_tc<C: ThermoConstSource>(
    t: f64,
    q: f64,
    p: f64,
    thermo: C,
) -> f64 {
    if !t.is_finite() || t <= 0.0 || !p.is_finite() || p <= 0.0 {
        return f64::NAN;
    }
    if !q.is_finite() {
        return f64::NAN;
    }
    let tw_min = if t > 150.0 { 150.0 } else { 1.0_f64.min(t) };
    let t_ref = thermo.t_ref();
    let retv = thermo.retv();
    let q_clamped = q.max(0.0);
    let inv_p = 1.0 / p;
    let delta_t = if t >= t_ref { 0.0 } else { 1.0 };
    let (ew_t, dlew_t) = fast_foew_and_fodlew_f64_with_tc(t, delta_t, thermo);
    let pesp_t = (ew_t * inv_p).min(0.99);
    let qs_t = foqs_with_tc(pesp_t, thermo);
    if q_clamped >= qs_t {
        return t;
    }

    let cpm = thermo.cp_dry() * (1.0 - q_clamped) + thermo.cp_vapor() * q_clamped;
    // First Newton step from (ew_t, dlew_t) already evaluated above
    let lh_t = thermo.folh(t, delta_t);
    let dqs_t = if pesp_t < 1.0 {
        qs_t * (1.0 + retv * qs_t) * dlew_t
    } else {
        qs_t * dlew_t
    };
    let f0 = -lh_t * (qs_t - q_clamped);
    let df0 = -cpm - lh_t * dqs_t;
    let mut tw = if df0.abs() > 1.0e-12 {
        (t - (f0 / df0).clamp(-15.0, 15.0)).clamp(tw_min, t)
    } else {
        t
    };

    for _ in 0..4 {
        let delta = if tw >= t_ref { 0.0 } else { 1.0 };
        let (ew, dlew) = fast_foew_and_fodlew_f64_with_tc(tw, delta, thermo);
        let pesp = (ew * inv_p).min(0.99);
        let qs = foqs_with_tc(pesp, thermo);
        let lh = thermo.folh(tw, delta);
        let f = cpm * (t - tw) - lh * (qs - q_clamped);
        if f.abs() < 5.0e-3 {
            break;
        }
        let dqs = if pesp < 1.0 {
            qs * (1.0 + retv * qs) * dlew
        } else {
            qs * dlew
        };
        let df = -cpm - lh * dqs;
        if df.abs() < 1.0e-12 {
            break;
        }
        let step = (f / df).clamp(-15.0, 15.0);
        tw = (tw - step).clamp(tw_min, t);
        if step.abs() < 1.0e-4 {
            break;
        }
    }
    tw
}

/// Integrate positive (`T > T_melt`) and negative (`T < T_melt`) area over segment `[a, b]`
/// with exact zero-crossing split, returning `(pos_area, neg_area)` in [J kg-1].
#[inline]
pub(crate) fn split_melting_refreezing_energy(
    t_a: f64,
    t_b: f64,
    dlnp: f64,
    t_melt: f64,
    rd: f64,
) -> (f64, f64) {
    if dlnp <= 0.0 {
        return (0.0, 0.0);
    }
    let da = t_a - t_melt;
    let db = t_b - t_melt;
    if da >= 0.0 && db >= 0.0 {
        (rd * 0.5 * (da + db) * dlnp, 0.0)
    } else if da <= 0.0 && db <= 0.0 {
        (0.0, rd * 0.5 * (-da - db) * dlnp)
    } else {
        let frac = da.abs() / (da.abs() + db.abs());
        if da > 0.0 {
            let pa = rd * 0.5 * da * frac * dlnp;
            let na = rd * 0.5 * (-db) * (1.0 - frac) * dlnp;
            (pa, na)
        } else {
            let na = rd * 0.5 * (-da) * frac * dlnp;
            let pa = rd * 0.5 * db * (1.0 - frac) * dlnp;
            (pa, na)
        }
    }
}

/// Physical melting and refreezing thresholds for WMO 4.201 precipitation-type (`PTYPE`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PtypeThresholds {
    pub t_melt: f64,
    pub pa_complete_melt: f64,
    pub t_warm_complete_offset: f64,
    pub na_refreeze_base: f64,
    pub na_refreeze_slope: f64,
    pub pa_weak_nose_min: f64,
    pub pa_weak_nose_frzr: f64,
    pub na_weak_nose_pellets: f64,
    pub t_sfc_rain_offset: f64,
    pub t_sfc_sleet_offset: f64,
}

impl Default for PtypeThresholds {
    fn default() -> Self {
        Self {
            t_melt: 273.15,
            pa_complete_melt: 13.2,
            t_warm_complete_offset: 1.0,
            na_refreeze_base: 46.0,
            na_refreeze_slope: 0.66,
            pa_weak_nose_min: 2.0,
            pa_weak_nose_frzr: 5.6,
            na_weak_nose_pellets: 25.0,
            t_sfc_rain_offset: 3.5,
            t_sfc_sleet_offset: 1.5,
        }
    }
}

impl PtypeThresholds {
    /// Validate WMO 4.201 precipitation-type classification thresholds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("t_melt", self.t_melt),
            ("pa_complete_melt", self.pa_complete_melt),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PtypeThresholds::{name} must be positive and finite, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("t_warm_complete_offset", self.t_warm_complete_offset),
            ("na_refreeze_base", self.na_refreeze_base),
            ("na_refreeze_slope", self.na_refreeze_slope),
            ("pa_weak_nose_min", self.pa_weak_nose_min),
            ("pa_weak_nose_frzr", self.pa_weak_nose_frzr),
            ("na_weak_nose_pellets", self.na_weak_nose_pellets),
            ("t_sfc_rain_offset", self.t_sfc_rain_offset),
            ("t_sfc_sleet_offset", self.t_sfc_sleet_offset),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PtypeThresholds::{name} must be non-negative and finite, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Apply legacy `(t_melt, warm_nose_offset)` overrides with finite/range checks.
    pub fn apply_legacy_overrides(
        &mut self,
        t_melt: Option<f64>,
        warm_nose_offset: Option<f64>,
    ) -> Result<()> {
        if let Some(tm) = t_melt {
            if !tm.is_finite() || tm <= 0.0 {
                return Err(FullposError::InvalidArgument(
                    "t_melt override must be positive and finite".to_string(),
                ));
            }
            self.t_melt = tm;
        }
        if let Some(wno) = warm_nose_offset {
            if !wno.is_finite() || wno < 0.0 {
                return Err(FullposError::InvalidArgument(
                    "warm_nose_offset must be non-negative and finite".to_string(),
                ));
            }
            self.t_warm_complete_offset = wno;
            self.t_sfc_rain_offset = wno;
        }
        Ok(())
    }
}

enum PtypeColSource<'a> {
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps_val: f64,
        q: Option<WeatherStrided<'a>>,
        outer: usize,
        col: usize,
        nlev: usize,
        n_inner: usize,
    },
    Pressure {
        p_col: &'a [f64],
        q: Option<WeatherStrided<'a>>,
        reversed: bool,
        outer: usize,
        col: usize,
        nlev: usize,
        n_inner: usize,
    },
}

impl PtypeColSource<'_> {
    #[inline(always)]
    fn has_q(&self) -> bool {
        matches!(
            self,
            Self::Hybrid { q: Some(_), .. } | Self::Pressure { q: Some(_), .. }
        )
    }

    #[inline(always)]
    fn eval_pk_teff(
        &self,
        k: usize,
        t_k: f64,
        use_wet_bulb: bool,
        thermo: CustomThermo,
    ) -> (f64, f64) {
        let (pk, q_opt) = match *self {
            Self::Hybrid {
                ak,
                bk,
                ps_val,
                q,
                outer,
                col,
                nlev,
                n_inner,
            } => {
                let pb = ak[k + 1] + bk[k + 1] * ps_val;
                let pk = 0.5 * ((ak[k] + bk[k] * ps_val) + pb);
                let q_opt = if use_wet_bulb {
                    q.map(|ql| ql.get_at(outer, k, col, nlev, n_inner))
                } else {
                    None
                };
                (pk, q_opt)
            }
            Self::Pressure {
                p_col,
                q,
                reversed,
                outer,
                col,
                nlev,
                n_inner,
            } => {
                let q_opt = if use_wet_bulb {
                    let k_src = if reversed { nlev - 1 - k } else { k };
                    q.map(|ql| ql.get_at(outer, k_src, col, nlev, n_inner))
                } else {
                    None
                };
                (p_col[k], q_opt)
            }
        };
        let te = effective_ptype_temp(t_k, q_opt, pk, use_wet_bulb, thermo);
        (pk, te)
    }
}

pub(crate) const PTYPE_FLAG_INIT: u8 = 1 << 0;
pub(crate) const PTYPE_FLAG_WARM_BRANCH: u8 = 1 << 1;
pub(crate) const PTYPE_FLAG_IN_COLD: u8 = 1 << 2;
pub(crate) const PTYPE_FLAG_ENTERED_WARM: u8 = 1 << 3;
pub(crate) const PTYPE_FLAG_SUBFREEZING_ALOFT: u8 = 1 << 4;
pub(crate) const PTYPE_FLAG_RESOLVED: u8 = 1 << 5;

/// Compute effective temperature (`T_w` when `use_wet_bulb` and `q` is available, otherwise `T`).
#[inline(always)]
pub(crate) fn effective_ptype_temp(
    tk: f64,
    qk: Option<f64>,
    pf: f64,
    use_wet_bulb: bool,
    thermo: CustomThermo,
) -> f64 {
    if use_wet_bulb {
        if let Some(qv) = qk {
            wet_bulb_temperature_with_tc(tk, qv, pf, thermo)
        } else {
            tk
        }
    } else {
        tk
    }
}

/// Shared bottom-up WMO 4.201 precipitation-type per-column state machine.
#[derive(Clone, Copy, Default)]
pub(crate) struct PtypeStepState {
    pub(crate) prev_p: f64,
    pub(crate) prev_te: f64,
    pub(crate) t_ground: f64,
    pub(crate) pa_accum: f64,
    pub(crate) na_sfc_cold: f64,
    pub(crate) t_warm_max: f64,
    pub(crate) flags: u8,
}

impl PtypeStepState {
    #[inline(always)]
    pub(crate) fn init_bottom(
        &mut self,
        pf: f64,
        te_k: f64,
        t_sfc: Option<f64>,
        thresholds: &PtypeThresholds,
    ) -> Option<i32> {
        let t_melt = thresholds.t_melt;
        let tg = t_sfc.filter(|v| v.is_finite()).unwrap_or(te_k);
        self.flags |= PTYPE_FLAG_INIT;
        self.t_ground = tg;
        self.prev_p = pf;
        self.prev_te = te_k;
        self.pa_accum = 0.0;
        self.na_sfc_cold = 0.0;
        self.t_warm_max = f64::NEG_INFINITY;
        if te_k < t_melt || tg < t_melt {
            if te_k < t_melt {
                self.flags |= PTYPE_FLAG_IN_COLD;
            }
            None
        } else {
            self.flags |= PTYPE_FLAG_WARM_BRANCH;
            if tg - t_melt > thresholds.t_sfc_rain_offset {
                self.flags |= PTYPE_FLAG_RESOLVED;
                Some(1)
            } else {
                None
            }
        }
    }

    #[inline(always)]
    pub(crate) fn step_above(
        &mut self,
        pf: f64,
        te_k: f64,
        thresholds: &PtypeThresholds,
        rd: f64,
    ) -> Option<Option<i32>> {
        let t_melt = thresholds.t_melt;
        let p_prev = self.prev_p;
        let te_prev = self.prev_te;
        let dlnp = fast_ln_f64(p_prev / pf).max(0.0);
        let (pa, na) = split_melting_refreezing_energy(te_k, te_prev, dlnp, t_melt, rd);
        if (self.flags & PTYPE_FLAG_WARM_BRANCH) == 0 {
            let entered_warm = (self.flags & PTYPE_FLAG_ENTERED_WARM) != 0;
            let in_cold = (self.flags & PTYPE_FLAG_IN_COLD) != 0;
            if !entered_warm {
                if in_cold {
                    self.na_sfc_cold += na;
                    if te_k >= t_melt {
                        self.flags |= PTYPE_FLAG_ENTERED_WARM;
                        self.pa_accum += pa;
                        self.t_warm_max = self.t_warm_max.max(te_k);
                    }
                } else {
                    self.pa_accum += pa;
                    self.t_warm_max = self.t_warm_max.max(te_prev).max(te_k);
                    if te_k < t_melt {
                        self.flags |= PTYPE_FLAG_IN_COLD | PTYPE_FLAG_ENTERED_WARM;
                    }
                }
            } else if te_k >= t_melt || te_prev >= t_melt {
                self.pa_accum += pa;
                self.t_warm_max = self.t_warm_max.max(te_prev).max(te_k);
                if te_k < t_melt {
                    return Some(None);
                }
            } else {
                return Some(None);
            }
        } else {
            self.pa_accum += pa;
            if self.pa_accum >= thresholds.pa_complete_melt {
                self.flags |= PTYPE_FLAG_RESOLVED;
                return Some(Some(1));
            }
            if te_k < t_melt {
                self.flags |= PTYPE_FLAG_SUBFREEZING_ALOFT;
                return Some(None);
            }
        }
        self.prev_p = pf;
        self.prev_te = te_k;
        None
    }

    #[inline(always)]
    pub(crate) fn classify(&self, thresholds: &PtypeThresholds) -> i32 {
        if (self.flags & PTYPE_FLAG_INIT) == 0 {
            0
        } else if (self.flags & PTYPE_FLAG_WARM_BRANCH) == 0 {
            classify_ptype_cold_branch(
                self.pa_accum,
                self.na_sfc_cold,
                self.t_warm_max,
                self.t_ground,
                thresholds,
            )
        } else {
            classify_ptype_warm_branch(
                self.pa_accum,
                self.t_ground,
                (self.flags & PTYPE_FLAG_SUBFREEZING_ALOFT) != 0,
                thresholds,
            )
        }
    }
}

#[inline]
pub(crate) fn classify_ptype_cold_branch(
    pa_warm_aloft: f64,
    na_sfc_cold: f64,
    t_warm_max: f64,
    t_ground: f64,
    thresholds: &PtypeThresholds,
) -> i32 {
    if pa_warm_aloft > 0.0 {
        let complete_melt = pa_warm_aloft >= thresholds.pa_complete_melt
            || t_warm_max >= thresholds.t_melt + thresholds.t_warm_complete_offset;
        if complete_melt {
            let na_crit =
                thresholds.na_refreeze_base + thresholds.na_refreeze_slope * pa_warm_aloft;
            if na_sfc_cold >= na_crit {
                return 8;
            }
            if t_ground < thresholds.t_melt {
                return 3;
            }
            return 1;
        }
        if pa_warm_aloft >= thresholds.pa_weak_nose_min {
            if na_sfc_cold >= thresholds.na_weak_nose_pellets {
                return 8;
            }
            if t_ground < thresholds.t_melt {
                return if pa_warm_aloft >= thresholds.pa_weak_nose_frzr {
                    3
                } else {
                    5
                };
            }
            return 7;
        }
    }
    5
}

#[inline]
pub(crate) fn classify_ptype_warm_branch(
    pa_sfc_warm: f64,
    t_ground: f64,
    has_subfreezing_aloft: bool,
    thresholds: &PtypeThresholds,
) -> i32 {
    if !has_subfreezing_aloft {
        return 1;
    }
    let t_sfc_c = t_ground - thresholds.t_melt;
    if pa_sfc_warm >= thresholds.pa_complete_melt || t_sfc_c > thresholds.t_sfc_rain_offset {
        1
    } else if pa_sfc_warm >= thresholds.pa_weak_nose_frzr || t_sfc_c > thresholds.t_sfc_sleet_offset
    {
        7
    } else if t_sfc_c > 0.0 {
        6
    } else {
        5
    }
}

/// Classify a single top-to-bottom column into WMO Code-Table 4.201 precipitation type,
/// skipping `q`/`p`/`Tw` completely on `all_subfreezing` columns and evaluating pressures
/// and specific humidities lazily from `kb` upward, stopping once the warm layer passes.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn classify_ptype_col_lazy(
    t_raw: &[f64],
    source: &PtypeColSource<'_>,
    ka: usize,
    kb: usize,
    t_sfc: Option<f64>,
    use_wet_bulb: bool,
    thresholds: &PtypeThresholds,
    thermo: CustomThermo,
) -> i32 {
    let t_melt = thresholds.t_melt;
    if (!use_wet_bulb || !source.has_q())
        && t_sfc.is_none_or(|ts| !ts.is_finite() || ts < t_melt)
        && t_raw[ka..=kb]
            .iter()
            .all(|&tv| tv.is_finite() && tv < t_melt)
    {
        return 5;
    }
    let t_bot = t_raw[kb];
    if !t_bot.is_finite() {
        return 0;
    }

    let (p_k, te_k) = source.eval_pk_teff(kb, t_bot, use_wet_bulb, thermo);
    if !p_k.is_finite() || p_k <= 0.0 || !te_k.is_finite() {
        return 0;
    }
    let mut st = PtypeStepState::default();
    if let Some(code) = st.init_bottom(p_k, te_k, t_sfc, thresholds) {
        return code;
    }

    let mut k = kb;
    while k > ka {
        let k_up = k - 1;
        let t_up = t_raw[k_up];
        if !t_up.is_finite() {
            return 0;
        }
        let (p_up, te_up) = source.eval_pk_teff(k_up, t_up, use_wet_bulb, thermo);
        if !p_up.is_finite() || p_up <= 0.0 || !te_up.is_finite() {
            return 0;
        }
        if let Some(early) = st.step_above(p_up, te_up, thresholds, thermo.rd()) {
            if let Some(code) = early {
                return code;
            }
            break;
        }
        k = k_up;
    }

    st.classify(thresholds)
}

fn run_i32_tiles<C: Sync>(
    out: &mut [i32],
    total_cols: usize,
    nlev: usize,
    ctx: &C,
    init_sc: impl Fn() -> WeatherTileScratch + Send + Sync,
    run_chunk: fn(&C, usize, &mut [i32], &mut WeatherTileScratch) -> Result<()>,
) -> Result<()> {
    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        out.par_chunks_mut(tile_cols)
            .enumerate()
            .try_for_each_init(init_sc, |sc, (tile_idx, chunk)| {
                run_chunk(ctx, tile_idx * tile_cols, chunk, sc)
            })
    } else {
        let mut sc = init_sc();
        run_chunk(ctx, 0, out, &mut sc)
    }
}

#[inline]
fn gate_ptype_wet_mask(
    precip: Option<WeatherSurface<'_>>,
    precip_threshold: f64,
    outer: usize,
    col_start: usize,
    tile_len: usize,
    n_inner: usize,
    offset: usize,
    chunk: &mut [i32],
    wet_mask: &mut [bool],
) -> bool {
    wet_mask[..tile_len].fill(true);
    if let Some(ref pr_l) = precip {
        let mut any_wet = false;
        for (local_j, wm) in wet_mask[..tile_len].iter_mut().enumerate() {
            let col = col_start + local_j;
            let pv = pr_l.get_f64(outer, col, n_inner);
            if pv.is_finite() && pv > precip_threshold {
                *wm = true;
                any_wet = true;
            } else {
                *wm = false;
                chunk[offset + local_j] = 0;
            }
        }
        any_wet
    } else {
        true
    }
}

struct PtypeHybridCtx<'a> {
    temperature: WeatherStrided<'a>,
    specific_humidity: Option<WeatherStrided<'a>>,
    ak: &'a [f64],
    bk: &'a [f64],
    surface_pressure: WeatherSurface<'a>,
    t_sfc: Option<WeatherSurface<'a>>,
    precip: Option<WeatherSurface<'a>>,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    thresholds: &'a PtypeThresholds,
    thermo: CustomThermo,
    sub_tile: usize,
}

#[inline(never)]
fn run_ptype_hybrid_chunk(
    ctx: &PtypeHybridCtx<'_>,
    global_start: usize,
    chunk: &mut [i32],
    sc: &mut WeatherTileScratch,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let mut offset = 0;
    while offset < chunk.len() {
        let (outer, col_start, tile_len) = tile_bounds(
            global_start + offset,
            chunk.len() - offset,
            n_inner,
            ctx.sub_tile,
        );

        // Gate dry columns before gathering any 3D t/q data
        if !gate_ptype_wet_mask(
            ctx.precip,
            ctx.precip_threshold,
            outer,
            col_start,
            tile_len,
            n_inner,
            offset,
            chunk,
            &mut sc.wet_mask,
        ) {
            offset += tile_len;
            continue;
        }

        ctx.temperature.gather_tile_broadcast(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut sc.t_tile,
        );

        for (local_j, &is_wet) in sc.wet_mask[..tile_len].iter().enumerate() {
            if !is_wet {
                continue;
            }
            let col = col_start + local_j;
            let idx = offset + local_j;
            let ps_val = ctx.surface_pressure.get_f64(outer, col, n_inner);
            if !ps_val.is_finite() || ps_val <= 0.0 {
                chunk[idx] = 0;
                continue;
            }
            let range = local_j * nlev..(local_j + 1) * nlev;
            let t_col = &sc.t_tile[range];
            let ts_opt = ctx.t_sfc.as_ref().map(|ts| ts.get_f64(outer, col, n_inner));
            let source = PtypeColSource::Hybrid {
                ak: ctx.ak,
                bk: ctx.bk,
                ps_val,
                q: ctx.specific_humidity,
                outer,
                col,
                nlev,
                n_inner,
            };
            chunk[idx] = classify_ptype_col_lazy(
                t_col,
                &source,
                0,
                nlev - 1,
                ts_opt,
                ctx.use_wet_bulb,
                ctx.thresholds,
                ctx.thermo,
            );
        }
        offset += tile_len;
    }
    Ok(())
}

/// Diagnose OpenIFS `PTYPE` (WMO code-table 4.201) on hybrid model levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_hybrid_with_thresholds(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        None,
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_hybrid_with_thresholds(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        Some(constants),
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on hybrid levels with optional custom [`ThermodynamicConstants`]
/// and explicit [`PtypeThresholds`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid_with_thresholds<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&ThermodynamicConstants>,
    thresholds: &PtypeThresholds,
) -> Result<Vec<i32>> {
    thresholds.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    diagnose_precipitation_type_hybrid_core(
        WeatherStrided::from_layout(temperature),
        specific_humidity.map(WeatherStrided::from_layout),
        ak,
        bk,
        WeatherSurface::from_layout(surface_pressure),
        t_sfc.map(WeatherSurface::from_layout),
        precip.map(WeatherSurface::from_layout),
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        thresholds,
        thermo,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_precipitation_type_hybrid_core(
    temperature: WeatherStrided<'_>,
    specific_humidity: Option<WeatherStrided<'_>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: WeatherSurface<'_>,
    t_sfc: Option<WeatherSurface<'_>>,
    precip: Option<WeatherSurface<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    thresholds: &PtypeThresholds,
    thermo: CustomThermo,
) -> Result<Vec<i32>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_precipitation_type_hybrid requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    validate_hybrid_coeffs(ak, bk, nlev)?;
    surface_pressure.validate(n_outer, n_inner, "surface_pressure")?;
    if let Some((ps_min, ps_max)) = surface_pressure.finite_positive_range() {
        validate_ascending_half_pressure_range(ak, bk, ps_min, ps_max)?;
    } else {
        validate_ascending_half_pressure_range(ak, bk, 101325.0, 101325.0)?;
    }
    if let Some(ref ts) = t_sfc {
        ts.validate(n_outer, n_inner, "t_sfc")?;
    }
    if let Some(ref pr) = precip {
        pr.validate(n_outer, n_inner, "precip")?;
    }

    let total_cols = n_outer * n_inner;
    let mut out = vec![0_i32; total_cols];
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let ctx = PtypeHybridCtx {
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        t_sfc,
        precip,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        thresholds,
        thermo,
        sub_tile,
    };

    run_i32_tiles(
        &mut out,
        total_cols,
        nlev,
        &ctx,
        || WeatherTileScratch::new_hybrid_ptype(nlev, sub_tile),
        run_ptype_hybrid_chunk,
    )?;

    Ok(out)
}

struct PtypePressureCtx<'a> {
    temperature: WeatherStrided<'a>,
    pressure: WeatherStrided<'a>,
    specific_humidity: Option<WeatherStrided<'a>>,
    t_sfc: Option<WeatherSurface<'a>>,
    precip: Option<WeatherSurface<'a>>,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    thresholds: &'a PtypeThresholds,
    thermo: CustomThermo,
    sub_tile: usize,
}

#[inline(never)]
fn run_ptype_pressure_chunk(
    ctx: &PtypePressureCtx<'_>,
    global_start: usize,
    chunk: &mut [i32],
    sc: &mut WeatherTileScratch,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let mut offset = 0;
    while offset < chunk.len() {
        let (outer, col_start, tile_len) = tile_bounds(
            global_start + offset,
            chunk.len() - offset,
            n_inner,
            ctx.sub_tile,
        );

        if !gate_ptype_wet_mask(
            ctx.precip,
            ctx.precip_threshold,
            outer,
            col_start,
            tile_len,
            n_inner,
            offset,
            chunk,
            &mut sc.wet_mask,
        ) {
            offset += tile_len;
            continue;
        }

        ctx.temperature.gather_tile_broadcast(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut sc.t_tile,
        );
        ctx.pressure.gather_tile_broadcast(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut sc.p_tile,
        );

        for (local_j, &is_wet) in sc.wet_mask[..tile_len].iter().enumerate() {
            if !is_wet {
                continue;
            }
            let col = col_start + local_j;
            let idx = offset + local_j;
            let range = local_j * nlev..(local_j + 1) * nlev;
            let t_col = &mut sc.t_tile[range.clone()];
            let p_col = &mut sc.p_tile[range];
            let reversed = detect_reversed_descending_pressure(p_col);
            if reversed {
                t_col.reverse();
                p_col.reverse();
            }
            let mut k_top = None;
            let mut k_bot = None;
            for k in 0..nlev {
                if t_col[k].is_finite() && p_col[k].is_finite() && p_col[k] > 0.0 {
                    if k_top.is_none() {
                        k_top = Some(k);
                    }
                    k_bot = Some(k);
                }
            }
            let (ka, kb) = match (k_top, k_bot) {
                (Some(a), Some(b)) if b > a => (a, b),
                _ => {
                    chunk[idx] = 0;
                    continue;
                }
            };
            let mut p_ok = true;
            for &pv in &p_col[ka..=kb] {
                if !pv.is_finite() || pv <= 0.0 {
                    p_ok = false;
                    break;
                }
            }
            if !p_ok {
                chunk[idx] = 0;
                continue;
            }
            let ts_opt = ctx.t_sfc.as_ref().map(|ts| ts.get_f64(outer, col, n_inner));
            let source = PtypeColSource::Pressure {
                p_col,
                q: ctx.specific_humidity,
                reversed,
                outer,
                col,
                nlev,
                n_inner,
            };
            chunk[idx] = classify_ptype_col_lazy(
                t_col,
                &source,
                ka,
                kb,
                ts_opt,
                ctx.use_wet_bulb,
                ctx.thresholds,
                ctx.thermo,
            );
        }
        offset += tile_len;
    }
    Ok(())
}

/// Diagnose OpenIFS `PTYPE` (WMO code-table 4.201) on pressure levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_pressure_with_thresholds(
        temperature,
        pressure,
        specific_humidity,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        None,
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on pressure levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_pressure_with_thresholds(
        temperature,
        pressure,
        specific_humidity,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        Some(constants),
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on pressure levels with optional custom [`ThermodynamicConstants`]
/// and explicit [`PtypeThresholds`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure_with_thresholds<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&ThermodynamicConstants>,
    thresholds: &PtypeThresholds,
) -> Result<Vec<i32>> {
    thresholds.validate()?;
    let thermo = resolve_custom_thermo(constants)?;
    diagnose_precipitation_type_pressure_core(
        WeatherStrided::from_layout(temperature),
        WeatherStrided::from_layout(pressure),
        specific_humidity.map(WeatherStrided::from_layout),
        t_sfc.map(WeatherSurface::from_layout),
        precip.map(WeatherSurface::from_layout),
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        thresholds,
        thermo,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_precipitation_type_pressure_core(
    temperature: WeatherStrided<'_>,
    pressure: WeatherStrided<'_>,
    specific_humidity: Option<WeatherStrided<'_>>,
    t_sfc: Option<WeatherSurface<'_>>,
    precip: Option<WeatherSurface<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    thresholds: &PtypeThresholds,
    thermo: CustomThermo,
) -> Result<Vec<i32>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_precipitation_type_pressure requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    pressure.validate(n_outer, nlev, n_inner, "pressure")?;
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref ts) = t_sfc {
        ts.validate(n_outer, n_inner, "t_sfc")?;
    }
    if let Some(ref pr) = precip {
        pr.validate(n_outer, n_inner, "precip")?;
    }

    let total_cols = n_outer * n_inner;
    let mut out = vec![0_i32; total_cols];
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let ctx = PtypePressureCtx {
        temperature,
        pressure,
        specific_humidity,
        t_sfc,
        precip,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        thresholds,
        thermo,
        sub_tile,
    };

    run_i32_tiles(
        &mut out,
        total_cols,
        nlev,
        &ctx,
        || WeatherTileScratch::new_pressure_ptype(nlev, sub_tile),
        run_ptype_pressure_chunk,
    )?;

    Ok(out)
}

// ===========================================================================
// 4. Cloud Base & Ceiling Height (`diagnose_cloud_base`)
// ===========================================================================

/// Compute Lifted Condensation Level `(z_lcl, p_lcl)` from lowest-level `(p0, T0, q0, z0)`.
#[inline]
pub(crate) fn lcl_from_state_with_tc(
    p0: f64,
    t0: f64,
    q0: f64,
    z0: f64,
    thermo: CustomThermo,
) -> (f64, f64) {
    if !(p0.is_finite()
        && p0 > 0.0
        && t0.is_finite()
        && t0 > 0.0
        && q0.is_finite()
        && q0 > 0.0
        && z0.is_finite())
    {
        return (f64::NAN, f64::NAN);
    }
    let eps = thermo.rd() / thermo.rv();
    let (es0, _) = fast_foew_and_fodlew_f64_with_tc(t0, 0.0, thermo);
    if !es0.is_finite() || es0 <= f64::MIN_POSITIVE {
        return (z0, p0);
    }
    let e_min = if es0 > 1.0e-3 {
        1.0e-3
    } else {
        (es0 * 1.0e-3).max(f64::MIN_POSITIVE)
    };
    let e = (p0 * q0 / (eps + (1.0 - eps) * q0)).clamp(e_min, es0);
    let td = if e >= es0 {
        t0
    } else {
        let ln_e = fast_ln_f64(e);
        let td_min = if t0 > 130.0 { 130.0 } else { 1.0_f64.min(t0) };
        let mut td_est = (t0 - 15.0 * (1.0 - (e / es0)).clamp(0.0, 1.0)).clamp(td_min, t0);
        for _ in 0..5 {
            let (ew, df) = fast_foew_and_fodlew_f64_with_tc(td_est, 0.0, thermo);
            let f = fast_ln_f64(ew) - ln_e;
            if df.abs() < 1.0e-12 {
                break;
            }
            td_est = (td_est - f / df).clamp(td_min, t0);
        }
        td_est
    };
    let t_off = thermo.bolton_lcl_t_offset();
    let t_den = thermo.bolton_lcl_denom();
    let t_lcl =
        (1.0 / (1.0 / (td - t_off).max(1.0) + fast_ln_f64(t0 / td) / t_den) + t_off).min(t0);
    let p_lcl = p0 * (t_lcl / t0).powf(1.0 / thermo.rkappa());
    let z_lcl = z0 + (thermo.rd() * 0.5 * (t0 + t_lcl) / thermo.g()) * fast_ln_f64(p0 / p_lcl);
    (z_lcl, p_lcl)
}

#[inline(always)]
pub(crate) fn cloud_threshold_hits(
    cc: f64,
    base_threshold: f64,
    ceiling_threshold: f64,
) -> (bool, bool) {
    if !cc.is_finite() {
        return (false, false);
    }
    (cc >= base_threshold, cc > ceiling_threshold)
}

#[inline]
pub(crate) fn interpolate_cloud_level(
    cc_hit: f64,
    cc_below: f64,
    threshold: f64,
    z_hit: f64,
    z_below: f64,
    p_pair: Option<(f64, f64)>,
) -> (f64, f64) {
    let denom = cc_hit - cc_below;
    let w = if denom.abs() > 1.0e-12 {
        ((threshold - cc_below) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let z = z_below + w * (z_hit - z_below);
    let p = match p_pair {
        Some((p_hit, p_below)) => {
            fast_exp_f64(fast_ln_f64(p_below) + w * (fast_ln_f64(p_hit) - fast_ln_f64(p_below)))
        }
        None => f64::NAN,
    };
    (z, p)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_cloud_sample(
    base_c: &mut OutSliceMut<'_>,
    ceil_c: &mut OutSliceMut<'_>,
    bagl_c: &mut OutSliceMut<'_>,
    cagl_c: &mut OutSliceMut<'_>,
    pb_c: &mut Option<OutSliceMut<'_>>,
    pc_c: &mut Option<OutSliceMut<'_>>,
    idx: usize,
    zb: f64,
    zc: f64,
    pb: f64,
    pc: f64,
    zs_val: f64,
) {
    base_c.set_f64(idx, zb);
    ceil_c.set_f64(idx, zc);
    bagl_c.set_f64(
        idx,
        if zb.is_finite() {
            zb - zs_val
        } else {
            f64::NAN
        },
    );
    cagl_c.set_f64(
        idx,
        if zc.is_finite() {
            zc - zs_val
        } else {
            f64::NAN
        },
    );
    if let Some(ref mut pbs) = pb_c {
        pbs.set_f64(idx, pb);
    }
    if let Some(ref mut pcs) = pc_c {
        pcs.set_f64(idx, pc);
    }
}

struct CloudOutBufs {
    base: OutBuf,
    ceil: OutBuf,
    base_agl: OutBuf,
    ceil_agl: OutBuf,
    p_base: Option<OutBuf>,
    p_ceil: Option<OutBuf>,
}

impl CloudOutBufs {
    fn new<T: FullposFloat>(total_cols: usize, has_pressure: bool) -> Self {
        Self {
            base: OutBuf::zeroed::<T>(total_cols),
            ceil: OutBuf::zeroed::<T>(total_cols),
            base_agl: OutBuf::zeroed::<T>(total_cols),
            ceil_agl: OutBuf::zeroed::<T>(total_cols),
            p_base: has_pressure.then(|| OutBuf::zeroed::<T>(total_cols)),
            p_ceil: has_pressure.then(|| OutBuf::zeroed::<T>(total_cols)),
        }
    }

    fn into_result<T: FullposFloat>(self) -> Result<CloudBaseResult<T>> {
        Ok(CloudBaseResult {
            cloud_base: self.base.into_vec()?,
            ceiling: self.ceil.into_vec()?,
            cloud_base_above_orography: self.base_agl.into_vec()?,
            ceiling_above_orography: self.ceil_agl.into_vec()?,
            cloud_base_pressure: self.p_base.map(OutBuf::into_vec).transpose()?,
            ceiling_pressure: self.p_ceil.map(OutBuf::into_vec).transpose()?,
        })
    }
}

pub(crate) fn validate_cloud_thresholds(base_threshold: f64, ceiling_threshold: f64) -> Result<()> {
    if !base_threshold.is_finite() || !(0.0..=1.0).contains(&base_threshold) {
        return Err(FullposError::InvalidArgument(format!(
            "base_threshold must be in [0, 1], got {base_threshold}"
        )));
    }
    if !ceiling_threshold.is_finite() || !(0.0..=1.0).contains(&ceiling_threshold) {
        return Err(FullposError::InvalidArgument(format!(
            "ceiling_threshold must be in [0, 1], got {ceiling_threshold}"
        )));
    }
    Ok(())
}

/// Scan `cc` bottom-up across `[ka..=kb]` to locate `(k_base, k_ceil)` indices without heights.
#[inline]
fn find_cloud_indices(
    cc: &[f64],
    ka: usize,
    kb: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
) -> (Option<usize>, Option<usize>) {
    let mut k_base = None;
    let mut k_ceil = None;
    for k in (ka..=kb).rev() {
        let (hit_base, hit_ceil) = cloud_threshold_hits(cc[k], base_threshold, ceiling_threshold);
        if k_base.is_none() && hit_base {
            k_base = Some(k);
        }
        if k_ceil.is_none() && hit_ceil {
            k_ceil = Some(k);
        }
        if k_base.is_some() && k_ceil.is_some() {
            break;
        }
    }
    (k_base, k_ceil)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_cloud_sample(
    kb_arr: &mut [i32],
    k_base_arr: &mut [i32],
    k_ceil_arr: &mut [i32],
    cc_base_val: &mut [f64],
    cc_ceil_val: &mut [f64],
    local_j: usize,
    k_i: i32,
    cv: f64,
    base_threshold: f64,
    ceiling_threshold: f64,
    remaining: &mut usize,
) {
    if !cv.is_finite() {
        return;
    }
    if kb_arr[local_j] < 0 {
        kb_arr[local_j] = k_i;
    }
    let prev_done = k_base_arr[local_j] >= 0 && k_ceil_arr[local_j] >= 0;
    let (hit_base, hit_ceil) = cloud_threshold_hits(cv, base_threshold, ceiling_threshold);
    if k_base_arr[local_j] < 0 && hit_base {
        k_base_arr[local_j] = k_i;
        cc_base_val[local_j] = cv;
    }
    if k_ceil_arr[local_j] < 0 && hit_ceil {
        k_ceil_arr[local_j] = k_i;
        cc_ceil_val[local_j] = cv;
    }
    if !prev_done && k_base_arr[local_j] >= 0 && k_ceil_arr[local_j] >= 0 {
        *remaining -= 1;
    }
}

#[allow(clippy::type_complexity)]
fn run_cloud_tiles<C: Sync>(
    out: &mut CloudOutBufs,
    total_cols: usize,
    nlev: usize,
    ctx: &C,
    init_sc: impl Fn() -> WeatherTileScratch + Send + Sync,
    run_chunk: fn(
        &C,
        usize,
        &mut OutSliceMut<'_>,
        &mut OutSliceMut<'_>,
        &mut OutSliceMut<'_>,
        &mut OutSliceMut<'_>,
        &mut Option<OutSliceMut<'_>>,
        &mut Option<OutSliceMut<'_>>,
        &mut WeatherTileScratch,
    ) -> Result<()>,
) -> Result<()> {
    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        let bc = out.base.as_mut().into_chunks(tile_cols);
        let cc = out.ceil.as_mut().into_chunks(tile_cols);
        let bac = out.base_agl.as_mut().into_chunks(tile_cols);
        let cac = out.ceil_agl.as_mut().into_chunks(tile_cols);
        match (out.p_base.as_mut(), out.p_ceil.as_mut()) {
            (Some(pb), Some(pc)) => {
                let pbc = pb.as_mut().into_chunks(tile_cols);
                let pcc = pc.as_mut().into_chunks(tile_cols);
                let tiles: Vec<_> = bc
                    .into_iter()
                    .zip(cc)
                    .zip(bac)
                    .zip(cac)
                    .zip(pbc)
                    .zip(pcc)
                    .enumerate()
                    .map(|(tile_idx, (((((b, c), ba), ca), pb_s), pc_s))| {
                        (tile_idx * tile_cols, b, c, ba, ca, Some(pb_s), Some(pc_s))
                    })
                    .collect();
                tiles.into_par_iter().try_for_each_init(
                    init_sc,
                    |sc, (gs, mut b, mut c, mut ba, mut ca, mut pb_s, mut pc_s)| {
                        run_chunk(
                            ctx, gs, &mut b, &mut c, &mut ba, &mut ca, &mut pb_s, &mut pc_s, sc,
                        )
                    },
                )
            }
            _ => {
                let tiles: Vec<_> = bc
                    .into_iter()
                    .zip(cc)
                    .zip(bac)
                    .zip(cac)
                    .enumerate()
                    .map(|(tile_idx, (((b, c), ba), ca))| (tile_idx * tile_cols, b, c, ba, ca))
                    .collect();
                tiles.into_par_iter().try_for_each_init(
                    init_sc,
                    |sc, (gs, mut b, mut c, mut ba, mut ca)| {
                        let mut pb_none = None;
                        let mut pc_none = None;
                        run_chunk(
                            ctx,
                            gs,
                            &mut b,
                            &mut c,
                            &mut ba,
                            &mut ca,
                            &mut pb_none,
                            &mut pc_none,
                            sc,
                        )
                    },
                )
            }
        }
    } else {
        let mut sc = init_sc();
        let mut pb_mut = out.p_base.as_mut().map(OutBuf::as_mut);
        let mut pc_mut = out.p_ceil.as_mut().map(OutBuf::as_mut);
        run_chunk(
            ctx,
            0,
            &mut out.base.as_mut(),
            &mut out.ceil.as_mut(),
            &mut out.base_agl.as_mut(),
            &mut out.ceil_agl.as_mut(),
            &mut pb_mut,
            &mut pc_mut,
            &mut sc,
        )
    }
}

struct CloudHybridCtx<'a> {
    cloud_cover: WeatherStrided<'a>,
    ak: &'a [f64],
    bk: &'a [f64],
    surface_pressure: WeatherSurface<'a>,
    temperature: Option<WeatherStrided<'a>>,
    specific_humidity: Option<WeatherStrided<'a>>,
    z_sfc: Option<WeatherSurface<'a>>,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    thermo: CustomThermo,
    rg: f64,
    inv_rg: f64,
    top_pressure: f64,
    has_zero_top: bool,
    reversed: bool,
    prefix: &'a HybridTopPrefix,
    sub_tile: usize,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cloud_base_hybrid_chunk(
    ctx: &CloudHybridCtx<'_>,
    global_start: usize,
    base_c: &mut OutSliceMut<'_>,
    ceil_c: &mut OutSliceMut<'_>,
    bagl_c: &mut OutSliceMut<'_>,
    cagl_c: &mut OutSliceMut<'_>,
    pb_c: &mut Option<OutSliceMut<'_>>,
    pc_c: &mut Option<OutSliceMut<'_>>,
    sc: &mut WeatherTileScratch,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let chunk_len = base_c.len();
    let mut offset = 0;

    while offset < chunk_len {
        let (outer, col_start, tile_len) = tile_bounds(
            global_start + offset,
            chunk_len - offset,
            n_inner,
            ctx.sub_tile,
        );

        sc.kb_arr[..tile_len].fill(-1);
        sc.k_base_arr[..tile_len].fill(-1);
        sc.k_ceil_arr[..tile_len].fill(-1);
        sc.cc_base_val[..tile_len].fill(f64::NAN);
        sc.cc_ceil_val[..tile_len].fill(f64::NAN);

        let is_uniform_or_1col =
            matches!(ctx.cloud_cover, WeatherStrided::Uniform1D(_)) || n_inner == 1;
        let mut remaining = if is_uniform_or_1col { 1 } else { tile_len };

        for k in (0..nlev).rev() {
            let k_i = k as i32;
            let phys_k = if ctx.reversed { nlev - 1 - k } else { k };
            if is_uniform_or_1col {
                let cv = ctx
                    .cloud_cover
                    .get_at(outer, phys_k, col_start, nlev, n_inner);
                record_cloud_sample(
                    &mut sc.kb_arr,
                    &mut sc.k_base_arr,
                    &mut sc.k_ceil_arr,
                    &mut sc.cc_base_val,
                    &mut sc.cc_ceil_val,
                    0,
                    k_i,
                    cv,
                    ctx.base_threshold,
                    ctx.ceiling_threshold,
                    &mut remaining,
                );
            } else {
                let row = ctx.cloud_cover.read_row_f64(
                    outer,
                    phys_k,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.row_buf,
                );
                for (local_j, &cv) in row.iter().enumerate() {
                    record_cloud_sample(
                        &mut sc.kb_arr,
                        &mut sc.k_base_arr,
                        &mut sc.k_ceil_arr,
                        &mut sc.cc_base_val,
                        &mut sc.cc_ceil_val,
                        local_j,
                        k_i,
                        cv,
                        ctx.base_threshold,
                        ctx.ceiling_threshold,
                        &mut remaining,
                    );
                }
            }
            if remaining == 0 {
                break;
            }
        }
        if matches!(ctx.cloud_cover, WeatherStrided::Uniform1D(_)) && tile_len > 1 {
            let kb0 = sc.kb_arr[0];
            let kbase0 = sc.k_base_arr[0];
            let kceil0 = sc.k_ceil_arr[0];
            let cbase0 = sc.cc_base_val[0];
            let cceil0 = sc.cc_ceil_val[0];
            sc.kb_arr[1..tile_len].fill(kb0);
            sc.k_base_arr[1..tile_len].fill(kbase0);
            sc.k_ceil_arr[1..tile_len].fill(kceil0);
            sc.cc_base_val[1..tile_len].fill(cbase0);
            sc.cc_ceil_val[1..tile_len].fill(cceil0);
        }

        for local_j in 0..tile_len {
            let col = col_start + local_j;
            let idx = offset + local_j;
            let ps_val = ctx.surface_pressure.get_f64(outer, col, n_inner);
            let zs_val = ctx
                .z_sfc
                .as_ref()
                .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));
            if !ps_val.is_finite() || ps_val <= 0.0 || !zs_val.is_finite() || sc.kb_arr[local_j] < 0
            {
                write_nan_cloud(base_c, ceil_c, bagl_c, cagl_c, pb_c, pc_c, idx);
                continue;
            }

            let kb = sc.kb_arr[local_j] as usize;
            let k_base = if sc.k_base_arr[local_j] >= 0 {
                Some(sc.k_base_arr[local_j] as usize)
            } else {
                None
            };
            let k_ceil = if sc.k_ceil_arr[local_j] >= 0 {
                Some(sc.k_ceil_arr[local_j] as usize)
            } else {
                None
            };
            let k_need = match (k_base, k_ceil) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => {
                    if ctx.lcl_fallback {
                        Some(nlev - 1)
                    } else {
                        None
                    }
                }
            };

            let Some(kn) = k_need else {
                // Clear sky with no LCL fallback: 0 hydrostatic work
                write_nan_cloud(base_c, ceil_c, bagl_c, cagl_c, pb_c, pc_c, idx);
                continue;
            };

            // Integrate GPHPRE + GPGEO bottom-up ONLY from nlev-1 down to kn
            let mut phi_h_bot = zs_val * ctx.rg;
            let mut p_bot = ctx.ak[nlev] + ctx.bk[nlev] * ps_val;
            let mut zb = f64::NAN;
            let mut pb = f64::NAN;
            let mut zc = f64::NAN;
            let mut pc = f64::NAN;
            let mut z_below_base = f64::NAN;
            let mut p_below_base = f64::NAN;
            let mut z_below_ceil = f64::NAN;
            let mut p_below_ceil = f64::NAN;
            let mut t_bot_raw = f64::NAN;
            let mut p_bot_full = f64::NAN;
            let mut z_bot_full = f64::NAN;

            for k in (kn..nlev).rev() {
                let (p_top, pf_k, lnpr_k, alph_k) = hybrid_layer_hydrostatic(
                    k,
                    ctx.ak,
                    ctx.bk,
                    ps_val,
                    p_bot,
                    ctx.has_zero_top,
                    ctx.top_pressure,
                    ctx.prefix,
                )?;
                let phys_k = if ctx.reversed { nlev - 1 - k } else { k };
                let t_raw = match ctx.temperature {
                    Some(ref tl) => tl.get_at(outer, phys_k, col, nlev, n_inner),
                    None => f64::NAN,
                };
                let t_k = if t_raw.is_finite() {
                    t_raw
                } else {
                    ppsta_t_fast_with_tc(pf_k, fast_ln_f64(pf_k), ctx.thermo)
                };
                let r_k = if let Some(ref ql) = ctx.specific_humidity {
                    let qv = ql.get_at(outer, phys_k, col, nlev, n_inner);
                    let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                    gprcp_point_with(q_safe, ctx.thermo).0
                } else {
                    ctx.thermo.rd()
                };
                let rt = r_k * t_k;
                let phi_f = phi_h_bot + alph_k * rt;
                phi_h_bot += rt * lnpr_k;
                p_bot = p_top;
                let z_k = phi_f * ctx.inv_rg;

                if k == nlev - 1 {
                    t_bot_raw = t_raw;
                    p_bot_full = pf_k;
                    z_bot_full = z_k;
                }
                if let Some(kb_idx) = k_base {
                    if k == kb_idx + 1 {
                        z_below_base = z_k;
                        p_below_base = pf_k;
                    } else if k == kb_idx {
                        let cc_below = if ctx.interpolate && kb_idx < kb && z_below_base.is_finite()
                        {
                            let below_phys_k = if ctx.reversed {
                                nlev - 1 - (kb_idx + 1)
                            } else {
                                kb_idx + 1
                            };
                            ctx.cloud_cover
                                .get_at(outer, below_phys_k, col, nlev, n_inner)
                        } else {
                            f64::NAN
                        };
                        if cc_below.is_finite() {
                            (zb, pb) = interpolate_cloud_level(
                                sc.cc_base_val[local_j],
                                cc_below,
                                ctx.base_threshold,
                                z_k,
                                z_below_base,
                                Some((pf_k, p_below_base)),
                            );
                        } else {
                            zb = z_k;
                            pb = pf_k;
                        }
                    }
                }
                if let Some(kc_idx) = k_ceil {
                    if k == kc_idx + 1 {
                        z_below_ceil = z_k;
                        p_below_ceil = pf_k;
                    } else if k == kc_idx {
                        let cc_below = if ctx.interpolate && kc_idx < kb && z_below_ceil.is_finite()
                        {
                            let below_phys_k = if ctx.reversed {
                                nlev - 1 - (kc_idx + 1)
                            } else {
                                kc_idx + 1
                            };
                            ctx.cloud_cover
                                .get_at(outer, below_phys_k, col, nlev, n_inner)
                        } else {
                            f64::NAN
                        };
                        if cc_below.is_finite() {
                            (zc, pc) = interpolate_cloud_level(
                                sc.cc_ceil_val[local_j],
                                cc_below,
                                ctx.ceiling_threshold,
                                z_k,
                                z_below_ceil,
                                Some((pf_k, p_below_ceil)),
                            );
                        } else {
                            zc = z_k;
                            pc = pf_k;
                        }
                    }
                }
            }

            if k_base.is_none() && ctx.lcl_fallback {
                if let Some(ref ql) = ctx.specific_humidity {
                    let bot_phys_k = if ctx.reversed { 0 } else { nlev - 1 };
                    let q0 = ql.get_at(outer, bot_phys_k, col, nlev, n_inner);
                    let (zl, pl) =
                        lcl_from_state_with_tc(p_bot_full, t_bot_raw, q0, z_bot_full, ctx.thermo);
                    zb = zl;
                    pb = pl;
                }
            }

            write_cloud_sample(
                base_c, ceil_c, bagl_c, cagl_c, pb_c, pc_c, idx, zb, zc, pb, pc, zs_val,
            );
        }
        offset += tile_len;
    }
    Ok(())
}

/// Diagnose cloud base and BKN ceiling height on hybrid model levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_hybrid<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
) -> Result<CloudBaseResult<T>> {
    diagnose_cloud_base_hybrid_with_constants(
        cloud_cover,
        ak,
        bk,
        surface_pressure,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        &ThermodynamicConstants::default(),
    )
}

/// Diagnose cloud base and ceiling height on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_hybrid_with_constants<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: &ThermodynamicConstants,
) -> Result<CloudBaseResult<T>> {
    let mut out = CloudOutBufs::new::<T>(n_outer * n_inner, true);
    let thermo = constants.into_effective_custom()?;

    diagnose_cloud_base_hybrid_core(
        WeatherStrided::from_layout(cloud_cover),
        ak,
        bk,
        WeatherSurface::from_layout(surface_pressure),
        temperature.map(WeatherStrided::from_layout),
        specific_humidity.map(WeatherStrided::from_layout),
        z_sfc.map(WeatherSurface::from_layout),
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        thermo,
        &mut out,
    )?;

    out.into_result()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_cloud_base_hybrid_core(
    cloud_cover: WeatherStrided<'_>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: WeatherSurface<'_>,
    temperature: Option<WeatherStrided<'_>>,
    specific_humidity: Option<WeatherStrided<'_>>,
    z_sfc: Option<WeatherSurface<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    thermo: CustomThermo,
    out: &mut CloudOutBufs,
) -> Result<()> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_cloud_base_hybrid requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    validate_cloud_thresholds(base_threshold, ceiling_threshold)?;
    if lcl_fallback && (temperature.is_none() || specific_humidity.is_none()) {
        return Err(FullposError::InvalidArgument(
            "lcl_fallback=True requires both temperature and specific_humidity".to_string(),
        ));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    cloud_cover.validate(n_outer, nlev, n_inner, "cloud_cover")?;
    surface_pressure.validate(n_outer, n_inner, "surface_pressure")?;
    if let Some(ref t) = temperature {
        t.validate(n_outer, nlev, n_inner, "temperature")?;
    }
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    validate_hybrid_coeffs(ak, bk, nlev)?;
    let reversed = if let Some((ps_min, ps_max)) = surface_pressure.finite_positive_range() {
        validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?
    } else {
        validate_hybrid_monotonicity_range(ak, bk, nlev, 101325.0, 101325.0)?
    };
    let (ak_rev_buf, bk_rev_buf): (Vec<f64>, Vec<f64>) = if reversed {
        (
            ak.iter().copied().rev().collect(),
            bk.iter().copied().rev().collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let (ak_eff, bk_eff): (&[f64], &[f64]) = if reversed {
        (&ak_rev_buf, &bk_rev_buf)
    } else {
        (ak, bk)
    };

    let top_pressure = thermo.top_pressure();
    let (has_zero_top, prefix) =
        build_weather_hybrid_prefix(ak_eff, bk_eff, nlev, surface_pressure, top_pressure)?;

    let total_cols = n_outer * n_inner;
    let rg = thermo.g();
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let ctx = CloudHybridCtx {
        cloud_cover,
        ak: ak_eff,
        bk: bk_eff,
        surface_pressure,
        temperature,
        specific_humidity,
        z_sfc,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        thermo,
        rg,
        inv_rg: 1.0 / rg,
        top_pressure,
        has_zero_top,
        reversed,
        prefix: &prefix,
        sub_tile,
    };

    run_cloud_tiles(
        out,
        total_cols,
        nlev,
        &ctx,
        || WeatherTileScratch::new_hybrid_cloud(sub_tile),
        run_cloud_base_hybrid_chunk,
    )
}

struct CloudPressureCtx<'a> {
    cloud_cover: WeatherStrided<'a>,
    pressure: Option<WeatherStrided<'a>>,
    height: Option<WeatherStrided<'a>>,
    temperature: Option<WeatherStrided<'a>>,
    specific_humidity: Option<WeatherStrided<'a>>,
    z_sfc: Option<WeatherSurface<'a>>,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    thermo: CustomThermo,
    has_pressure: bool,
    has_h: bool,
    has_t: bool,
    has_q: bool,
    sub_tile: usize,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cloud_base_pressure_chunk(
    ctx: &CloudPressureCtx<'_>,
    global_start: usize,
    base_c: &mut OutSliceMut<'_>,
    ceil_c: &mut OutSliceMut<'_>,
    bagl_c: &mut OutSliceMut<'_>,
    cagl_c: &mut OutSliceMut<'_>,
    pb_c: &mut Option<OutSliceMut<'_>>,
    pc_c: &mut Option<OutSliceMut<'_>>,
    sc: &mut WeatherTileScratch,
) -> Result<()> {
    let nlev = ctx.nlev;
    let n_inner = ctx.n_inner;
    let chunk_len = base_c.len();
    let mut offset = 0;

    while offset < chunk_len {
        let (outer, col_start, tile_len) = tile_bounds(
            global_start + offset,
            chunk_len - offset,
            n_inner,
            ctx.sub_tile,
        );
        ctx.cloud_cover.gather_tile_broadcast(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut sc.cc_tile,
        );
        if let Some(ref pl) = ctx.pressure {
            pl.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.p_tile);
        }
        if let Some(ref hl) = ctx.height {
            hl.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.h_tile);
        }
        if let Some(ref tl) = ctx.temperature {
            tl.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.t_tile);
        }
        if let Some(ref ql) = ctx.specific_humidity {
            ql.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.q_tile);
        }

        for local_j in 0..tile_len {
            let col = col_start + local_j;
            let idx = offset + local_j;
            let zs_val = ctx
                .z_sfc
                .as_ref()
                .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));
            let range = local_j * nlev..(local_j + 1) * nlev;

            let is_reversed = if ctx.has_pressure {
                detect_reversed_descending_pressure(&sc.p_tile[range.clone()])
            } else {
                detect_reversed_ascending_height(&sc.h_tile[range.clone()])
            };

            if is_reversed {
                sc.cc_tile[range.clone()].reverse();
                if ctx.has_pressure {
                    sc.p_tile[range.clone()].reverse();
                }
                if ctx.has_h {
                    sc.h_tile[range.clone()].reverse();
                }
                if ctx.has_t {
                    sc.t_tile[range.clone()].reverse();
                }
                if ctx.has_q {
                    sc.q_tile[range.clone()].reverse();
                }
            }

            let cc_col = &sc.cc_tile[range.clone()];
            let mut k_top = None;
            let mut k_bot = None;
            for k in 0..nlev {
                let valid = cc_col[k].is_finite()
                    && (!ctx.has_pressure
                        || (sc.p_tile[local_j * nlev + k].is_finite()
                            && sc.p_tile[local_j * nlev + k] > 0.0))
                    && (!ctx.has_h || sc.h_tile[local_j * nlev + k].is_finite());
                if valid {
                    if k_top.is_none() {
                        k_top = Some(k);
                    }
                    k_bot = Some(k);
                }
            }
            let (ka, kb) = match (k_top, k_bot) {
                (Some(a), Some(b)) => (a, b),
                _ => {
                    write_nan_cloud(base_c, ceil_c, bagl_c, cagl_c, pb_c, pc_c, idx);
                    continue;
                }
            };

            let (k_base, k_ceil) =
                find_cloud_indices(cc_col, ka, kb, ctx.base_threshold, ctx.ceiling_threshold);
            let k_need = match (k_base, k_ceil) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => {
                    if ctx.lcl_fallback {
                        Some(kb)
                    } else {
                        None
                    }
                }
            };

            let Some(kn) = k_need else {
                write_nan_cloud(base_c, ceil_c, bagl_c, cagl_c, pb_c, pc_c, idx);
                continue;
            };

            // Reconstruct z_buf only on [kn..=kb] when height is not supplied
            if ctx.has_h {
                sc.z_buf[kn..=kb]
                    .copy_from_slice(&sc.h_tile[local_j * nlev + kn..=local_j * nlev + kb]);
            } else {
                let p_col = &sc.p_tile[range.clone()];
                sc.z_buf[kb] = zs_val;
                let rd_over_g = ctx.thermo.rd() / ctx.thermo.g();
                for k in (kn..kb).rev() {
                    if !(p_col[k].is_finite() && p_col[k] > 0.0) {
                        sc.z_buf[kn..=k].fill(f64::NAN);
                        break;
                    }
                    let t_lo = if ctx.has_t && sc.t_tile[local_j * nlev + k + 1].is_finite() {
                        sc.t_tile[local_j * nlev + k + 1]
                    } else {
                        ppsta_t_fast_with_tc(p_col[k + 1], fast_ln_f64(p_col[k + 1]), ctx.thermo)
                    };
                    let t_hi = if ctx.has_t && sc.t_tile[local_j * nlev + k].is_finite() {
                        sc.t_tile[local_j * nlev + k]
                    } else {
                        ppsta_t_fast_with_tc(p_col[k], fast_ln_f64(p_col[k]), ctx.thermo)
                    };
                    let tv_mean = if ctx.has_q {
                        let q_lo = sc.q_tile[local_j * nlev + k + 1];
                        let q_hi = sc.q_tile[local_j * nlev + k];
                        let ql = if q_lo.is_finite() { q_lo.max(0.0) } else { 0.0 };
                        let qh = if q_hi.is_finite() { q_hi.max(0.0) } else { 0.0 };
                        0.5 * (t_lo * (1.0 + ctx.thermo.retv() * ql)
                            + t_hi * (1.0 + ctx.thermo.retv() * qh))
                    } else {
                        0.5 * (t_lo + t_hi)
                    };
                    sc.z_buf[k] = sc.z_buf[k + 1]
                        + rd_over_g * tv_mean * fast_ln_f64(p_col[k + 1] / p_col[k]);
                }
            }

            let mut zb = f64::NAN;
            let mut pb = f64::NAN;
            let mut zc = f64::NAN;
            let mut pc = f64::NAN;

            if let Some(kb_idx) = k_base {
                if ctx.interpolate
                    && kb_idx < kb
                    && cc_col[kb_idx + 1].is_finite()
                    && sc.z_buf[kb_idx + 1].is_finite()
                {
                    let p_pair = ctx.has_pressure.then(|| {
                        (
                            sc.p_tile[local_j * nlev + kb_idx],
                            sc.p_tile[local_j * nlev + kb_idx + 1],
                        )
                    });
                    (zb, pb) = interpolate_cloud_level(
                        cc_col[kb_idx],
                        cc_col[kb_idx + 1],
                        ctx.base_threshold,
                        sc.z_buf[kb_idx],
                        sc.z_buf[kb_idx + 1],
                        p_pair,
                    );
                } else {
                    zb = sc.z_buf[kb_idx];
                    if ctx.has_pressure {
                        pb = sc.p_tile[local_j * nlev + kb_idx];
                    }
                }
            } else if ctx.lcl_fallback {
                let p0 = sc.p_tile[local_j * nlev + kb];
                let t0 = sc.t_tile[local_j * nlev + kb];
                let q0 = sc.q_tile[local_j * nlev + kb];
                let (zl, pl) = lcl_from_state_with_tc(p0, t0, q0, sc.z_buf[kb], ctx.thermo);
                zb = zl;
                pb = pl;
            }

            if let Some(kc_idx) = k_ceil {
                if ctx.interpolate
                    && kc_idx < kb
                    && cc_col[kc_idx + 1].is_finite()
                    && sc.z_buf[kc_idx + 1].is_finite()
                {
                    let p_pair = ctx.has_pressure.then(|| {
                        (
                            sc.p_tile[local_j * nlev + kc_idx],
                            sc.p_tile[local_j * nlev + kc_idx + 1],
                        )
                    });
                    (zc, pc) = interpolate_cloud_level(
                        cc_col[kc_idx],
                        cc_col[kc_idx + 1],
                        ctx.ceiling_threshold,
                        sc.z_buf[kc_idx],
                        sc.z_buf[kc_idx + 1],
                        p_pair,
                    );
                } else {
                    zc = sc.z_buf[kc_idx];
                    if ctx.has_pressure {
                        pc = sc.p_tile[local_j * nlev + kc_idx];
                    }
                }
            }

            write_cloud_sample(
                base_c, ceil_c, bagl_c, cagl_c, pb_c, pc_c, idx, zb, zc, pb, pc, zs_val,
            );
        }
        offset += tile_len;
    }
    Ok(())
}

/// Diagnose cloud base and BKN ceiling height on pressure or height levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_pressure<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
) -> Result<CloudBaseResult<T>> {
    diagnose_cloud_base_pressure_with_constants(
        cloud_cover,
        pressure,
        height,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        &ThermodynamicConstants::default(),
    )
}

/// Diagnose cloud base and ceiling height on pressure or height levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_pressure_with_constants<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: &ThermodynamicConstants,
) -> Result<CloudBaseResult<T>> {
    let mut out = CloudOutBufs::new::<T>(n_outer * n_inner, pressure.is_some());
    let thermo = constants.into_effective_custom()?;

    diagnose_cloud_base_pressure_core(
        WeatherStrided::from_layout(cloud_cover),
        pressure.map(WeatherStrided::from_layout),
        height.map(WeatherStrided::from_layout),
        temperature.map(WeatherStrided::from_layout),
        specific_humidity.map(WeatherStrided::from_layout),
        z_sfc.map(WeatherSurface::from_layout),
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        thermo,
        &mut out,
    )?;

    out.into_result()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_cloud_base_pressure_core(
    cloud_cover: WeatherStrided<'_>,
    pressure: Option<WeatherStrided<'_>>,
    height: Option<WeatherStrided<'_>>,
    temperature: Option<WeatherStrided<'_>>,
    specific_humidity: Option<WeatherStrided<'_>>,
    z_sfc: Option<WeatherSurface<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    thermo: CustomThermo,
    out: &mut CloudOutBufs,
) -> Result<()> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_cloud_base_pressure requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if pressure.is_none() && height.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_cloud_base_pressure requires either pressure or height levels".to_string(),
        ));
    }
    validate_cloud_thresholds(base_threshold, ceiling_threshold)?;
    if lcl_fallback && (pressure.is_none() || temperature.is_none() || specific_humidity.is_none())
    {
        return Err(FullposError::InvalidArgument(
            "lcl_fallback=True requires pressure, temperature, and specific_humidity".to_string(),
        ));
    }

    cloud_cover.validate(n_outer, nlev, n_inner, "cloud_cover")?;
    if let Some(ref p) = pressure {
        p.validate(n_outer, nlev, n_inner, "pressure")?;
    }
    if let Some(ref h) = height {
        h.validate(n_outer, nlev, n_inner, "height")?;
    }
    if let Some(ref t) = temperature {
        t.validate(n_outer, nlev, n_inner, "temperature")?;
    }
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    let has_pressure = pressure.is_some();
    let has_h = height.is_some();
    let has_t = temperature.is_some();
    let has_q = specific_humidity.is_some();
    let total_cols = n_outer * n_inner;
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let ctx = CloudPressureCtx {
        cloud_cover,
        pressure,
        height,
        temperature,
        specific_humidity,
        z_sfc,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        thermo,
        has_pressure,
        has_h,
        has_t,
        has_q,
        sub_tile,
    };

    run_cloud_tiles(
        out,
        total_cols,
        nlev,
        &ctx,
        || {
            WeatherTileScratch::new_pressure_cloud(
                nlev,
                has_pressure,
                has_h,
                has_t,
                has_q,
                sub_tile,
            )
        },
        run_cloud_base_pressure_chunk,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::DefaultThermo;
    use crate::hydrostatic::{gpgeo, gphpre};
    use fullpos_core::constants::RG;

    #[test]
    fn test_fpz0_inversions_and_subfreezing() {
        let p = [60000.0_f64, 70000.0, 80000.0, 90000.0, 100000.0];
        let z = [4000.0_f64, 3000.0, 2000.0, 1000.0, 0.0];
        let mut t = vec![0.0_f64; 5 * 2];
        let c0 = [263.15, 269.15, 276.15, 271.15, 278.15];
        let c1 = [253.15, 258.15, 263.15, 268.15, 271.15];
        for k in 0..5 {
            t[k * 2] = c0[k];
            t[k * 2 + 1] = c1[k];
        }
        let hi = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            Some(StridedLayout::Uniform1D(&z)),
            None,
            None,
            1,
            5,
            2,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert!((hi.height[0] - (2000.0 + 3000.0 / 7.0)).abs() < 1.0e-9);
        assert!(hi.height[1].is_nan());

        let lo = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            Some(StridedLayout::Uniform1D(&z)),
            None,
            None,
            1,
            5,
            2,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Surface,
        )
        .unwrap();
        assert!((lo.height[0] - 5000.0 / 7.0).abs() < 1.0e-9);
        assert!((lo.height[1] - 0.0).abs() < 1.0e-12);
        assert!((lo.pressure[1] - 100000.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_fpz0_hybrid_matches_full_gpgeo_to_1e12() {
        let ak = [100.0_f64, 5000.0, 20000.0, 30000.0, 15000.0, 0.0];
        let bk = [0.0_f64, 0.0, 0.1, 0.4, 0.75, 1.0];
        let sp = [101325.0_f64];
        let t = [220.0_f64, 245.0, 265.0, 278.0, 290.0];
        let q = [1e-5_f64, 5e-4, 2e-3, 6e-3, 1.2e-2];
        let zs = [250.0_f64];
        let hp = gphpre(&ak, &bk, &sp).unwrap();
        let rgas: Vec<f64> = q
            .iter()
            .map(|&qv| gprcp_point_with(qv, DefaultThermo).0)
            .collect();
        let gp = gpgeo(&t, &rgas, &hp, &[zs[0] * RG]).unwrap();
        let z_full: Vec<f64> = gp.phi_full.iter().map(|&phi| phi / RG).collect();
        let w = (273.15 - t[2]) / (t[3] - t[2]);
        let z_ref = z_full[2] + w * (z_full[3] - z_full[2]);
        let p_ref = (hp.presf[2].ln() + w * (hp.presf[3].ln() - hp.presf[2].ln())).exp();

        let res = diagnose_freezing_level_hybrid(
            StridedLayout::Full3D(&t),
            Some(StridedLayout::Full3D(&q)),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&sp),
            Some(SurfaceLayout::Full2D(&zs)),
            1,
            5,
            1,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert!((res.height[0] - z_ref).abs() < 1.0e-10);
        assert!((res.pressure[0] - p_ref).abs() < 1.0e-7);
    }

    #[test]
    fn test_fpgust_bounds_and_convective_boost() {
        let u10 = [0.0_f64, 10.0, 20.0];
        let v10 = [0.0_f64, 0.0, 0.0];
        let ustar = [0.0_f64, 0.5, 0.8];
        let u850 = [10.0_f64, 25.0, 30.0];
        let u950 = [10.0_f64, 10.0, 15.0];
        let cp = [0.0_f64, 1.0e-3, 0.0];
        let g = diagnose_wind_gust(
            &u10,
            Some(&v10),
            Some(&ustar),
            None,
            None,
            None,
            None,
            Some(&u850),
            None,
            Some(&u950),
            None,
            Some(&cp),
            7.71,
            0.6,
            1000.0,
            0.03,
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(g[0], 0.0);
        assert!((g[1] - (10.0 + 7.71 * 0.5 + 0.6 * 15.0)).abs() < 1.0e-12);
        assert!((g[2] - (20.0 + 7.71 * 0.8)).abs() < 1.0e-12);
        for i in 0..3 {
            assert!(g[i] >= u10[i]);
        }
    }

    #[test]
    fn test_ptype_wmo_codes_and_wet_bulb() {
        let p = [50000.0_f64, 70000.0, 75000.0, 85000.0, 92500.0, 100000.0];
        let t_rain = [258.15, 274.15, 277.15, 281.15, 284.15, 287.15];
        let t_fzra = [258.15, 272.15, 275.65, 277.15, 270.65, 271.15];
        let t_snow = [248.15, 261.15, 264.15, 267.15, 269.15, 271.15];
        let t_ipel = [257.15, 271.15, 275.65, 267.15, 264.15, 264.65];
        let mut t = Vec::with_capacity(24);
        t.extend_from_slice(&t_rain);
        t.extend_from_slice(&t_fzra);
        t.extend_from_slice(&t_snow);
        t.extend_from_slice(&t_ipel);
        let out = diagnose_precipitation_type_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            None,
            None,
            None,
            4,
            6,
            1,
            true,
            0.0,
        )
        .unwrap();
        assert_eq!(out, vec![1, 3, 5, 8]);
    }

    #[test]
    fn test_cloud_base_and_lcl_fallback() {
        let z = [4000.0_f64, 2500.0, 1200.0, 500.0];
        let p = [61600.0_f64, 74700.0, 87700.0, 95500.0];
        let cc = [0.0, 0.75, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0];
        let t = [260.0, 270.0, 280.0, 288.0, 260.0, 270.0, 280.0, 288.0];
        let q = [1e-3, 3e-3, 6e-3, 8e-3, 1e-3, 3e-3, 6e-3, 8e-3];
        let res = diagnose_cloud_base_pressure(
            StridedLayout::Full3D(&cc),
            Some(StridedLayout::Uniform1D(&p)),
            Some(StridedLayout::Uniform1D(&z)),
            Some(StridedLayout::Full3D(&t)),
            Some(StridedLayout::Full3D(&q)),
            None,
            2,
            4,
            1,
            0.01,
            0.5,
            true,
            false,
        )
        .unwrap();
        assert!((res.cloud_base[0] - 1200.0).abs() < 1.0e-12);
        assert!((res.ceiling[0] - 2500.0).abs() < 1.0e-12);
        assert!(res.cloud_base[1].is_finite() && res.cloud_base[1] > 500.0);
        assert!(res.ceiling[1].is_nan());
    }

    #[test]
    fn test_bottom_to_top_terrain_masked_nan_endpoints() {
        // Reversed bottom-to-top pressure grid with terrain-masked NaN at lowest level (index 0)
        let p = [f64::NAN, 92500.0, 85000.0, 70000.0, 50000.0];
        let z = [f64::NAN, 750.0, 1500.0, 3000.0, 5500.0];
        let t_rain = [f64::NAN, 285.15, 279.15, 269.15, 255.15];
        let cc = [f64::NAN, 0.0, 0.2, 0.8, 0.0];

        let pt = diagnose_precipitation_type_pressure(
            StridedLayout::Full3D(&t_rain),
            StridedLayout::Full3D(&p),
            None,
            None,
            None,
            1,
            5,
            1,
            true,
            0.0,
        )
        .unwrap();
        assert_eq!(pt[0], 1);

        let cb = diagnose_cloud_base_pressure(
            StridedLayout::Full3D(&cc),
            Some(StridedLayout::Full3D(&p)),
            Some(StridedLayout::Full3D(&z)),
            None,
            None,
            None,
            1,
            5,
            1,
            0.01,
            0.5,
            false,
            false,
        )
        .unwrap();
        assert!((cb.cloud_base[0] - 1500.0).abs() < 1.0e-12);
        assert!((cb.ceiling[0] - 3000.0).abs() < 1.0e-12);

        // Multi-inversion reversed profile with masked index 0:
        // Valid heights [750, 1500, 3000, 5500] with T = [+5C, -2C, +3C, -7C]
        let t_inv = [f64::NAN, 278.15, 271.15, 276.15, 266.15];
        let fz_hi = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t_inv),
            StridedLayout::Full3D(&p),
            Some(StridedLayout::Full3D(&z)),
            None,
            None,
            1,
            5,
            1,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        let fz_lo = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t_inv),
            StridedLayout::Full3D(&p),
            Some(StridedLayout::Full3D(&z)),
            None,
            None,
            1,
            5,
            1,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        // Highest in [3000 (+3), 5500 (-7)] -> 3000 + 0.3 * 2500 = 3750 m
        assert!((fz_hi.height[0] - 3750.0).abs() < 1.0e-9);
        // Lowest in [750 (+5), 1500 (-2)] -> 750 + (5/7) * 750 = 1285.714... m
        assert!((fz_lo.height[0] - (750.0 + 3750.0 / 7.0)).abs() < 1.0e-9);
    }

    #[test]
    fn test_multi_tile_sequential_strided_600_cols() {
        let ncol = 600;
        let nlev = 6;
        let p = [50000.0_f64, 65000.0, 75000.0, 85000.0, 92500.0, 100000.0];
        let mut t = vec![0.0_f64; nlev * ncol];
        let profile = [258.15, 268.15, 273.15, 279.15, 284.15, 289.15];
        for k in 0..nlev {
            for j in 0..ncol {
                t[k * ncol + j] = profile[k];
            }
        }
        let fz = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            None,
            None,
            None,
            1,
            nlev,
            ncol,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert_eq!(fz.pressure.len(), ncol);
        for &pv in &fz.pressure {
            assert!((pv - 75000.0).abs() < 1.0e-9);
        }
    }

    #[test]
    fn test_cloud_base_pressure_invalid_interior_no_zbuf_bleed() {
        // Column 0 valid cloud; Column 1 has invalid interior pressures (NaN and <= 0) at k=2,
        // below both cloud base (k=1) and ceiling (k=0) so kn=0 < k=2 < kb=4.
        let cc = [
            0.0_f64, 0.8, // k=0
            0.8, 0.2, // k=1
            0.0, 0.0, // k=2 (invalid p on col 1)
            0.0, 0.0, // k=3
            0.0, 0.0, // k=4
        ];
        let p_nan = [
            30000.0_f64,
            30000.0,
            50000.0,
            50000.0,
            70000.0,
            f64::NAN,
            85000.0,
            85000.0,
            100000.0,
            100000.0,
        ];
        let p_neg = [
            30000.0_f64,
            30000.0,
            50000.0,
            50000.0,
            70000.0,
            -50.0,
            85000.0,
            85000.0,
            100000.0,
            100000.0,
        ];
        let t = [265.0_f64; 10];
        for p in [p_nan, p_neg] {
            let res_pair = diagnose_cloud_base_pressure(
                StridedLayout::Full3D(&cc),
                Some(StridedLayout::Full3D(&p)),
                None,
                Some(StridedLayout::Full3D(&t)),
                None,
                None,
                1,
                5,
                2,
                0.01,
                0.5,
                false,
                false,
            )
            .unwrap();
            assert!(res_pair.cloud_base[0].is_finite());
            assert!(res_pair.cloud_base[1].is_nan());
            assert!(res_pair.ceiling[1].is_nan());
            assert!(res_pair.cloud_base_above_orography[1].is_nan());
        }
    }

    #[test]
    fn test_freezing_level_agl_consistent_with_geopotential_height_and_no_zsfc() {
        let p = [50000.0_f64, 70000.0, 85000.0];
        let h = [5500.0_f64, 3000.0, 1500.0];
        let t_sub = [250.0_f64, 260.0, 270.0];

        let res_sz = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t_sub),
            StridedLayout::Uniform1D(&p),
            Some(StridedLayout::Uniform1D(&h)),
            None,
            None,
            1,
            3,
            1,
            273.15,
            FreezingCrossingMode::SurfaceZero,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert!((res_sz.height[0] - 1500.0).abs() < 1.0e-12);
        assert!((res_sz.height_above_orography[0] - 0.0).abs() < 1.0e-12);

        let res_sf = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t_sub),
            StridedLayout::Uniform1D(&p),
            Some(StridedLayout::Uniform1D(&h)),
            None,
            None,
            1,
            3,
            1,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Surface,
        )
        .unwrap();
        assert!((res_sf.height[0] - 1500.0).abs() < 1.0e-12);
        assert!((res_sf.height_above_orography[0] - 0.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_cold_temperature_wet_bulb_and_lcl_no_panic() {
        use crate::constants::default_custom_thermo;

        let tc = default_custom_thermo();
        for t in [120.0_f64, 140.0, 149.9] {
            for q in [0.0, 1.0e-12, 1.0e-7] {
                let tw = wet_bulb_temperature_with_tc(t, q, 50000.0, DefaultThermo);
                assert!(tw.is_finite() && tw > 0.0 && tw <= t);
            }
        }
        for t0 in [120.0_f64, 140.0, 165.0, 173.0] {
            for q0 in [1.0e-14, 1.0e-7] {
                let (z_lcl, p_lcl) = lcl_from_state_with_tc(100000.0, t0, q0, 250.0, tc);
                assert!(z_lcl.is_finite() && z_lcl >= 250.0);
                assert!(p_lcl.is_finite() && p_lcl > 0.0 && p_lcl <= 100000.0);
            }
        }
    }

    #[test]
    fn test_classify_ptype_col_lazy_nan_aloft_and_wet_bulb_parity() {
        let ak = [0.0, 20_000.0, 35_000.0, 25_000.0, 0.0];
        let bk = [0.0, 0.0, 0.25, 0.6, 1.0];
        let ps = [100_000.0_f64];
        let t_sfc = [285.0_f64];
        let precip = [1.0e-3_f64];
        // Bottom warm layer immediately resolves rain (1) without touching aloft level 0 NaN.
        let t_aloft_nan = [f64::NAN, 260.0, 268.0, 280.0];
        let out_dry = diagnose_precipitation_type_hybrid(
            StridedLayout::Full3D(&t_aloft_nan),
            None,
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(SurfaceLayout::Full2D(&t_sfc)),
            Some(SurfaceLayout::Full2D(&precip)),
            1,
            4,
            1,
            false,
            1.0e-5,
        )
        .unwrap();
        assert_eq!(out_dry[0], 1);

        // Visited wet-bulb level with non-positive T produces te_k=NaN -> 0 (parity with streaming).
        let t_nonpos_bot = [265.0_f64, 268.0, 270.0, -10.0];
        let q_bot = [1.0e-3_f64; 4];
        let out_wb_nan = diagnose_precipitation_type_hybrid(
            StridedLayout::Full3D(&t_nonpos_bot),
            Some(StridedLayout::Full3D(&q_bot)),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(SurfaceLayout::Full2D(&[271.0])),
            Some(SurfaceLayout::Full2D(&precip)),
            1,
            4,
            1,
            true,
            1.0e-5,
        )
        .unwrap();
        assert_eq!(out_wb_nan[0], 0);
    }

    #[test]
    fn test_wind_gust_config_and_bolton_lcl_sensitivity() {
        let def_cfg = WindGustConfig::default();
        assert!(def_cfg.validate().is_ok());
        assert!(WindGustConfig {
            shear_low_pressure_pa: 80_000.0,
            shear_high_pressure_pa: 85_000.0,
            ..def_cfg
        }
        .validate()
        .is_err());

        let u10 = [6.0_f64, 5.0];
        let v10 = [3.0_f64, 2.0];
        let t2m = [295.0_f64, 275.0];
        let t_skin = [299.0_f64, 273.0];
        let u850 = [18.0_f64, 15.0];
        let u950 = [8.0_f64, 7.0];
        let cp = [0.002_f64, 0.002];
        let g_def = diagnose_wind_gust_with_config(
            &u10,
            Some(&v10),
            None,
            Some(&[0.05, 0.05]),
            None,
            Some(&t2m),
            Some(&t_skin),
            Some(&u850),
            None,
            Some(&u950),
            None,
            Some(&cp),
            &def_cfg,
            None,
        )
        .unwrap();
        let g_cus = diagnose_wind_gust_with_config(
            &u10,
            Some(&v10),
            None,
            Some(&[0.05, 0.05]),
            None,
            Some(&t2m),
            Some(&t_skin),
            Some(&u850),
            None,
            Some(&u950),
            None,
            Some(&cp),
            &WindGustConfig {
                stab_ratio: 0.1,
                unstable_coeff: 0.25,
                stable_coeff: 3.0,
                ..def_cfg
            },
            None,
        )
        .unwrap();
        assert!((g_def[0] - g_cus[0]).abs() > 1e-3);
        assert!((g_def[1] - g_cus[1]).abs() > 1e-3);

        let tc_def = ThermodynamicConstants::default()
            .into_effective_custom()
            .unwrap();
        let tc_lcl = ThermodynamicConstants::default()
            .with_bolton_lcl(60.0, 900.0)
            .unwrap()
            .into_effective_custom()
            .unwrap();
        let (z0, p0) = lcl_from_state_with_tc(100_000.0, 290.0, 0.008, 100.0, tc_def);
        let (z1, p1) = lcl_from_state_with_tc(100_000.0, 290.0, 0.008, 100.0, tc_lcl);
        assert!((z0 - z1).abs() > 1.0 && (p0 - p1).abs() > 10.0);
    }
}

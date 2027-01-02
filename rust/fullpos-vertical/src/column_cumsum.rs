//! Pure-Rust, Rayon-tiled cumulative pressure-weighted vertical integration (`column_cumsum`)
//! and zero-3D cross-chunk [`StreamingColumnCumsumState`].
//!
//! Computes exact cumulative vertical integrals along atmospheric columns:
//! - `"top_down"`: from top-of-atmosphere (`0 -> k` when ascending)
//! - `"bottom_up"`: from surface (`nlev - 1 -> k` when ascending)
//! supporting both `level_location = "full"` (inclusive layer cumulative sum, length `nlev`)
//! and `level_location = "half"` (interface boundary cumulative sum starting at `0.0`, length `nlev + 1`),
//! across hybrid `(ak, bk, ps)`, explicit 1D/N-D `p_half`, and 1D/N-D `p_full` coordinates,
//! with `[p_top, p_bottom]` bounds, `divide_by_g`, `skipna`, native `f32`/`f64`, and `#67`
//! [`ThermodynamicConstants`].

use std::any::TypeId;

use fullpos_core::streaming::{par_for_each_vec, try_par_chunks_mut_with_scratch};
use fullpos_core::{FullposError, FullposFloat, Result};

pub(crate) use crate::column_integral::Pressure1D as Pressure1DGeom;
use crate::column_integral::{
    compute_pressure_weights_inplace, BoundSpec, ColumnIntegralConfig, Pressure1D, VerticalCoord,
    ZeroAllocFloat,
};
use crate::constants::{DefaultThermo, ThermoConstSource, ThermodynamicConstants};
use crate::pp_chain::{should_parallelize, FloatOutBuf, FloatOutSlice};
use crate::stream_state::{
    bound_is_none, build_hybrid_da_db, ensure_not_consumed, finalize_scalar, layer_overlap,
    prepare_nd_full_col, prepare_nd_half_col, reset_vec_with, resolve_col_bounds,
    validate_bound_pair, validate_coord_empty_full, validate_coord_empty_half,
    validate_coord_empty_hybrid, validate_hybrid_stream_grid, validate_strided_dims,
    validate_surface_pressures, FloatSlice, NdColStatus, NdPressureScratch, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate,
};
use crate::vertical_velocity::{collect_strided_slice_tiles_mut, dispatch_strided_out_tiles};

const FLAG_POISONED: u8 = 1 << 0;
const FLAG_ANY_POS: u8 = 1 << 1;
const FLAG_ANY_FINITE: u8 = 1 << 2;
pub(crate) const FLAG_COL_INVALID: u8 = 1 << 3;

/// Direction of cumulative vertical integration (`StreamDirection` alias).
pub type CumsumDirection = StreamDirection;

/// Vertical grid location of returned cumulative integral values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LevelLocation {
    /// Inclusive cumulative integral at each full model/pressure layer (length `nlev`).
    #[default]
    Full,
    /// Boundary cumulative integral at half-level interfaces starting at `0.0` (length `nlev + 1`).
    Half,
}

/// Configuration for [`column_cumsum_strided`] and [`column_cumsum`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnCumsumConfig {
    /// Integration direction (`TopDown` by default).
    pub direction: CumsumDirection,
    /// Output location (`Full` or `Half`, `Full` by default).
    pub level_location: LevelLocation,
    /// Divide pressure integral by gravity (`true` by default).
    pub divide_by_g: bool,
    /// Skip `NaN`/non-finite active layers instead of poisoning (`false` by default).
    pub skipna: bool,
}

impl Default for ColumnCumsumConfig {
    fn default() -> Self {
        Self {
            direction: CumsumDirection::TopDown,
            level_location: LevelLocation::Full,
            divide_by_g: true,
            skipna: false,
        }
    }
}

impl From<ColumnCumsumConfig> for ColumnIntegralConfig {
    fn from(c: ColumnCumsumConfig) -> Self {
        Self {
            divide_by_g: c.divide_by_g,
            skipna: c.skipna,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum OwnedBound {
    None,
    Scalar(f64),
    PerColumn(Vec<f64>),
}

impl OwnedBound {
    pub(crate) fn from_spec(spec: BoundSpec<'_>) -> Self {
        match spec {
            BoundSpec::None => Self::None,
            BoundSpec::Scalar(v) => Self::Scalar(v),
            BoundSpec::PerColumn(s) => Self::PerColumn(s.to_vec()),
        }
    }

    pub(crate) fn as_spec(&self) -> BoundSpec<'_> {
        match self {
            Self::None => BoundSpec::None,
            Self::Scalar(v) => BoundSpec::Scalar(*v),
            Self::PerColumn(v) => BoundSpec::PerColumn(v.as_slice()),
        }
    }

    fn heap_bytes(&self) -> u64 {
        match self {
            Self::PerColumn(v) => (v.len() * std::mem::size_of::<f64>()) as u64,
            _ => 0,
        }
    }
}

/// Precomputed `O(nlev)` hybrid layer thickness coefficients `(da_k, db_k)`.
#[derive(Debug, Clone)]
pub(crate) struct HybridGeom {
    pub(crate) ak: Vec<f64>,
    pub(crate) bk: Vec<f64>,
    pub(crate) da: Vec<f64>,
    pub(crate) db: Vec<f64>,
    pub(crate) reversed: bool,
}

impl HybridGeom {
    pub(crate) fn new(
        ak: &[f64],
        bk: &[f64],
        nlev: usize,
        ps: &[f64],
        ncol: usize,
    ) -> Result<Self> {
        if ak.len() != nlev + 1 || bk.len() != nlev + 1 {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ak/bk len {}", nlev + 1),
                actual: format!("ak={}, bk={}", ak.len(), bk.len()),
            });
        }
        if ps.len() != ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("surface_pressure len {ncol}"),
                actual: ps.len().to_string(),
            });
        }
        let grid = validate_hybrid_stream_grid(ak, bk, ps, 1, false, true)?;
        let (da, db) = build_hybrid_da_db(ak, bk, nlev, grid.reversed);
        Ok(Self {
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            da,
            db,
            reversed: grid.reversed,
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

    #[inline(always)]
    fn col_bounds(&self, ps_j: f64) -> (f64, f64) {
        let nlev = self.da.len();
        if !self.reversed {
            (
                self.ak[0] + self.bk[0] * ps_j,
                self.ak[nlev] + self.bk[nlev] * ps_j,
            )
        } else {
            (
                self.ak[nlev] + self.bk[nlev] * ps_j,
                self.ak[0] + self.bk[0] * ps_j,
            )
        }
    }
}

/// Determine whether physical top-down traversal iterates `0..nlev` (`forward = true`)
/// or `nlev-1..=0` (`forward = false`).
#[inline(always)]
fn is_forward_order(direction: CumsumDirection, reversed: bool) -> bool {
    match direction {
        CumsumDirection::TopDown => !reversed,
        CumsumDirection::BottomUp => reversed,
    }
}

/// Advance running cumulative sum by one layer and emit the output value for that layer.
#[inline(always)]
pub(crate) fn step_cumsum_state(
    v: f64,
    w: f64,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
    sum: &mut f64,
    flags: &mut u8,
) -> f64 {
    if (*flags & FLAG_COL_INVALID) != 0 {
        return f64::NAN;
    }
    if !w.is_finite() {
        if !skipna {
            *flags |= FLAG_POISONED;
        }
    } else if w > 0.0 {
        *flags |= FLAG_ANY_POS;
        if v.is_finite() {
            *sum += v * w;
            *flags |= FLAG_ANY_FINITE;
        } else if !skipna {
            *flags |= FLAG_POISONED;
        }
    }
    if (*flags & FLAG_POISONED) != 0
        || (skipna && (*flags & FLAG_ANY_POS) != 0 && (*flags & FLAG_ANY_FINITE) == 0)
    {
        f64::NAN
    } else {
        finalize_scalar(*sum, divide_by_g, rg)
    }
}

#[inline(always)]
fn read_final_state_val(sum: f64, flags: u8, skipna: bool, divide_by_g: bool, rg: f64) -> f64 {
    if (flags & (FLAG_COL_INVALID | FLAG_POISONED)) != 0
        || (skipna && (flags & FLAG_ANY_POS) != 0 && (flags & FLAG_ANY_FINITE) == 0)
    {
        f64::NAN
    } else {
        finalize_scalar(sum, divide_by_g, rg)
    }
}

#[inline(always)]
pub(crate) fn boundary_zero_index(forward: bool, nlev: usize) -> usize {
    if forward {
        0
    } else {
        nlev
    }
}

#[inline(always)]
pub(crate) fn write_half_step_index(forward: bool, k: usize) -> usize {
    if forward {
        k + 1
    } else {
        k
    }
}

#[inline(always)]
pub(crate) fn for_each_cumsum_k(nlev: usize, forward: bool, mut step_k: impl FnMut(usize)) {
    if forward {
        for k in 0..nlev {
            step_k(k);
        }
    } else {
        for k in (0..nlev).rev() {
            step_k(k);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_cumsum_col_1d_fn<T: ZeroAllocFloat, P: FullposFloat>(
    col: &[P],
    dst: &mut [T],
    forward: bool,
    is_half_out: bool,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
    sum: &mut f64,
    flags: &mut u8,
    mut weight_at: impl FnMut(usize) -> f64,
) {
    if is_half_out {
        let k0 = boundary_zero_index(forward, col.len());
        dst[k0] = if (*flags & FLAG_COL_INVALID) != 0 {
            T::from_f64(f64::NAN)
        } else {
            T::ZERO
        };
    }
    for_each_cumsum_k(col.len(), forward, |k| {
        let val = step_cumsum_state(
            col[k].to_f64(),
            weight_at(k),
            skipna,
            divide_by_g,
            rg,
            sum,
            flags,
        );
        let out_k = if is_half_out {
            write_half_step_index(forward, k)
        } else {
            k
        };
        dst[out_k] = T::from_f64(val);
    });
}

#[inline(always)]
fn init_half_boundary_row<T: ZeroAllocFloat>(row0: &mut [T], flags_tile: &[u8], tile_cols: usize) {
    for lj in 0..tile_cols {
        row0[lj] = if (flags_tile[lj] & FLAG_COL_INVALID) != 0 {
            T::from_f64(f64::NAN)
        } else {
            T::ZERO
        };
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_cumsum_row<T: ZeroAllocFloat, P: FullposFloat>(
    in_row: &[P],
    out_row: &mut [T],
    sum_tile: &mut [f64],
    flags_tile: &mut [u8],
    tile_cols: usize,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
    mut weight_at: impl FnMut(usize) -> f64,
) {
    for lj in 0..tile_cols {
        let val = step_cumsum_state(
            in_row[lj].to_f64(),
            weight_at(lj),
            skipna,
            divide_by_g,
            rg,
            &mut sum_tile[lj],
            &mut flags_tile[lj],
        );
        out_row[lj] = T::from_f64(val);
    }
}

#[derive(Clone, Copy)]
pub(crate) enum VerticalCoordErased<'a> {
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

impl<'a> VerticalCoordErased<'a> {
    pub(crate) fn from_coord<P: FullposFloat>(coord: VerticalCoord<'a, P>) -> Self {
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

    fn validate_empty(self, nlev: usize) -> Result<()> {
        match self {
            Self::Hybrid { ak, bk, ps } => {
                validate_coord_empty_hybrid(ak.len(), bk.len(), ps.len(), nlev)
            }
            Self::HalfPressures { p_half, is_1d, ps } => {
                validate_coord_empty_half(p_half.len(), is_1d, ps.map(<[f64]>::len), nlev)
            }
            Self::FullPressures { p_full, is_1d, ps } => {
                validate_coord_empty_full(p_full.len(), is_1d, ps.map(<[f64]>::len), nlev)
            }
        }
    }
}

#[inline]
fn read_slice_f64<'s, 'b>(
    s: FloatSlice<'s>,
    start: usize,
    len: usize,
    buf: &'b mut [f64],
) -> &'b [f64]
where
    's: 'b,
{
    match s {
        FloatSlice::F64(v) => &v[start..start + len],
        FloatSlice::F32(v) => {
            for (d, &x) in buf[..len].iter_mut().zip(&v[start..start + len]) {
                *d = f64::from(x);
            }
            &buf[..len]
        }
    }
}

#[inline]
fn out_fill_f64(dst: &mut FloatOutSlice<'_>, val: f64) {
    match dst {
        FloatOutSlice::F32(d) => d.fill(val as f32),
        FloatOutSlice::F64(d) => d.fill(val),
    }
}

#[inline]
fn out_fill_range_f64(dst: &mut FloatOutSlice<'_>, range: std::ops::Range<usize>, val: f64) {
    match dst {
        FloatOutSlice::F32(d) => d[range].fill(val as f32),
        FloatOutSlice::F64(d) => d[range].fill(val),
    }
}

#[inline]
fn out_reborrow_range<'a>(
    dst: &'a mut FloatOutSlice<'_>,
    range: std::ops::Range<usize>,
) -> FloatOutSlice<'a> {
    match dst {
        FloatOutSlice::F32(d) => FloatOutSlice::F32(&mut d[range]),
        FloatOutSlice::F64(d) => FloatOutSlice::F64(&mut d[range]),
    }
}

#[inline]
fn init_half_boundary_row_erased(
    dst: &mut FloatOutSlice<'_>,
    range: std::ops::Range<usize>,
    flags_tile: &[u8],
    tile_cols: usize,
) {
    match dst {
        FloatOutSlice::F32(d) => {
            let row0 = &mut d[range];
            for lj in 0..tile_cols {
                row0[lj] = if (flags_tile[lj] & FLAG_COL_INVALID) != 0 {
                    f32::NAN
                } else {
                    0.0_f32
                };
            }
        }
        FloatOutSlice::F64(d) => {
            let row0 = &mut d[range];
            for lj in 0..tile_cols {
                row0[lj] = if (flags_tile[lj] & FLAG_COL_INVALID) != 0 {
                    f64::NAN
                } else {
                    0.0_f64
                };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_cumsum_col_erased(
    col: FloatSlice<'_>,
    col_start: usize,
    nlev: usize,
    mut dst: FloatOutSlice<'_>,
    out_nlev: usize,
    forward: bool,
    is_half_out: bool,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
    v_buf: &mut [f64],
    out_buf: &mut [f64],
    mut weight_at: impl FnMut(usize) -> f64,
) {
    let col_f64 = read_slice_f64(col, col_start, nlev, v_buf);
    let mut sum = 0.0_f64;
    let mut flags = 0_u8;
    if is_half_out {
        let k0 = boundary_zero_index(forward, nlev);
        out_buf[k0] = 0.0_f64;
    }
    for_each_cumsum_k(nlev, forward, |k| {
        let val = step_cumsum_state(
            col_f64[k],
            weight_at(k),
            skipna,
            divide_by_g,
            rg,
            &mut sum,
            &mut flags,
        );
        let out_k = if is_half_out {
            write_half_step_index(forward, k)
        } else {
            k
        };
        out_buf[out_k] = val;
    });
    dst.write_f64(0..out_nlev, &out_buf[..out_nlev]);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_cumsum_row_erased(
    in_row: FloatSlice<'_>,
    in_off: usize,
    out_plane: &mut FloatOutSlice<'_>,
    out_off: usize,
    v_row: &mut [f64],
    out_row: &mut [f64],
    sum_tile: &mut [f64],
    flags_tile: &mut [u8],
    tile_cols: usize,
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
    mut weight_at: impl FnMut(usize) -> f64,
) {
    let in_f64 = read_slice_f64(in_row, in_off, tile_cols, v_row);
    for lj in 0..tile_cols {
        out_row[lj] = step_cumsum_state(
            in_f64[lj],
            weight_at(lj),
            skipna,
            divide_by_g,
            rg,
            &mut sum_tile[lj],
            &mut flags_tile[lj],
        );
    }
    out_plane.write_f64(out_off..out_off + tile_cols, &out_row[..tile_cols]);
}

fn dispatch_cumsum_tiles_erased(
    out: &mut FloatOutBuf,
    ncol: usize,
    nlev: usize,
    out_nlev: usize,
    make_scratch: impl Fn() -> CumsumScratchErased + Send + Sync,
    run_tile: impl Fn(&mut CumsumScratchErased, usize, FloatOutSlice<'_>) -> Result<()> + Sync,
) -> Result<()> {
    if should_parallelize(ncol * nlev) {
        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
        let chunk_elems = vertical_tile * out_nlev;
        match out {
            FloatOutBuf::F32(v) => try_par_chunks_mut_with_scratch(
                v,
                chunk_elems,
                true,
                make_scratch,
                |start, chunk, sc| {
                    run_tile(
                        sc,
                        (start / chunk_elems) * vertical_tile,
                        FloatOutSlice::F32(chunk),
                    )
                },
            ),
            FloatOutBuf::F64(v) => try_par_chunks_mut_with_scratch(
                v,
                chunk_elems,
                true,
                make_scratch,
                |start, chunk, sc| {
                    run_tile(
                        sc,
                        (start / chunk_elems) * vertical_tile,
                        FloatOutSlice::F64(chunk),
                    )
                },
            ),
        }
    } else {
        let mut sc = make_scratch();
        run_tile(&mut sc, 0, out.as_mut_slice())
    }
}

struct CumsumScratchErased {
    nd: NdPressureScratch,
    p_row: Vec<f64>,
    v_col: Vec<f64>,
    out_col: Vec<f64>,
    v_row: Vec<f64>,
    out_row: Vec<f64>,
    sum_tile: Vec<f64>,
    flags_tile: Vec<u8>,
    et_tile: Vec<f64>,
    eb_tile: Vec<f64>,
    w_buf: Vec<f64>,
    w_tile: Vec<f64>,
    col_dir: Vec<i8>,
}

impl CumsumScratchErased {
    fn new(
        nlev: usize,
        has_nd_p: bool,
        is_half_nd: bool,
        strided_tile: usize,
        is_half_out: bool,
    ) -> Self {
        let p_len = if has_nd_p {
            nlev + usize::from(is_half_nd)
        } else {
            0
        };
        let out_nlev = nlev + usize::from(is_half_out);
        Self {
            nd: NdPressureScratch::new(nlev),
            p_row: vec![0.0_f64; p_len * strided_tile.max(1)],
            v_col: vec![0.0_f64; nlev],
            out_col: vec![0.0_f64; out_nlev],
            v_row: vec![0.0_f64; strided_tile],
            out_row: vec![0.0_f64; strided_tile],
            sum_tile: vec![0.0_f64; strided_tile],
            flags_tile: vec![0_u8; strided_tile],
            et_tile: vec![0.0_f64; strided_tile],
            eb_tile: vec![0.0_f64; strided_tile],
            w_buf: vec![0.0_f64; nlev],
            w_tile: vec![0.0_f64; if has_nd_p { nlev * strided_tile } else { 0 }],
            col_dir: vec![0_i8; if has_nd_p { strided_tile } else { 0 }],
        }
    }
}

/// Core strided cumulative vertical integral over `(n_outer, nlev, n_inner)` arrays.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_cumsum_strided<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
) -> Result<Vec<T>> {
    column_cumsum_strided_core(
        FloatSlice::from_slice(values),
        TypeId::of::<T>() == TypeId::of::<f32>(),
        n_outer,
        nlev,
        n_inner,
        VerticalCoordErased::from_coord(coord),
        p_top,
        p_bottom,
        config,
        DefaultThermo.g(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Core strided cumulative vertical integral with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_cumsum_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let rg = if constants.is_default() {
        DefaultThermo.g()
    } else {
        constants.into_custom()?.g()
    };
    column_cumsum_strided_core(
        FloatSlice::from_slice(values),
        TypeId::of::<T>() == TypeId::of::<f32>(),
        n_outer,
        nlev,
        n_inner,
        VerticalCoordErased::from_coord(coord),
        p_top,
        p_bottom,
        config,
        rg,
    )
    .and_then(FloatOutBuf::into_vec)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn column_cumsum_strided_core(
    values: FloatSlice<'_>,
    is_f32_out: bool,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoordErased<'_>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
    rg: f64,
) -> Result<FloatOutBuf> {
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, values.len(), "column_cumsum")?;
    validate_bound_pair(p_top, p_bottom, ncol)?;
    if ncol == 0 {
        coord.validate_empty(nlev)?;
        return Ok(FloatOutBuf::zeros(0, is_f32_out));
    }

    let out_nlev = match config.level_location {
        LevelLocation::Full => nlev,
        LevelLocation::Half => nlev + 1,
    };
    let mut out = FloatOutBuf::zeros(ncol * out_nlev, is_f32_out);
    let divide_by_g = config.divide_by_g;
    let skipna = config.skipna;
    let is_half_out = config.level_location == LevelLocation::Half;
    let has_bounds = !bound_is_none(p_top) || !bound_is_none(p_bottom);

    match coord {
        VerticalCoordErased::Hybrid { ak, bk, ps } => {
            let hyb = HybridGeom::new(ak, bk, nlev, ps, ncol)?;
            let forward = is_forward_order(config.direction, hyb.reversed);
            let da = &hyb.da;
            let db = &hyb.db;

            if n_inner == 1 {
                dispatch_cumsum_tiles_erased(
                    &mut out,
                    ncol,
                    nlev,
                    out_nlev,
                    || CumsumScratchErased::new(nlev, false, false, 0, is_half_out),
                    |sc, col_start, mut out_chunk| {
                        let tile_cols = out_chunk.len() / out_nlev;
                        for lj in 0..tile_cols {
                            let j = col_start + lj;
                            let ps_j = ps[j];
                            let mut dst = out_reborrow_range(
                                &mut out_chunk,
                                lj * out_nlev..(lj + 1) * out_nlev,
                            );
                            if !has_bounds {
                                run_cumsum_col_erased(
                                    values,
                                    j * nlev,
                                    nlev,
                                    dst,
                                    out_nlev,
                                    forward,
                                    is_half_out,
                                    skipna,
                                    divide_by_g,
                                    rg,
                                    &mut sc.v_col,
                                    &mut sc.out_col,
                                    |k| da[k] + db[k] * ps_j,
                                );
                            } else {
                                let (col_top, col_bot) = hyb.col_bounds(ps_j);
                                let Some((et, eb, _)) = resolve_col_bounds(
                                    col_top, col_bot, p_top, p_bottom, None, false, j,
                                ) else {
                                    out_fill_f64(&mut dst, f64::NAN);
                                    continue;
                                };
                                run_cumsum_col_erased(
                                    values,
                                    j * nlev,
                                    nlev,
                                    dst,
                                    out_nlev,
                                    forward,
                                    is_half_out,
                                    skipna,
                                    divide_by_g,
                                    rg,
                                    &mut sc.v_col,
                                    &mut sc.out_col,
                                    |k| {
                                        let (lo, hi) = hyb.layer_bounds(k, ps_j);
                                        layer_overlap(lo, hi, et, eb)
                                    },
                                );
                            }
                        }
                        Ok(())
                    },
                )?;
                return Ok(out);
            }

            // Strided n_inner > 1 (direct tile writes; parallel across both n_outer == 1 and > 1)
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols().max(1);
            let par = should_parallelize(ncol * nlev);
            dispatch_strided_out_tiles(
                &mut out,
                n_outer,
                out_nlev,
                n_inner,
                strided_tile,
                par,
                || CumsumScratchErased::new(nlev, false, false, strided_tile, is_half_out),
                |scratch, o, col_start, tile_cols, out_rows| {
                    let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
                    scratch.sum_tile[..tile_cols].fill(0.0);
                    scratch.flags_tile[..tile_cols].fill(0);

                    if has_bounds {
                        for lj in 0..tile_cols {
                            let j = o * n_inner + col_start + lj;
                            let (col_top, col_bot) = hyb.col_bounds(ps_row[lj]);
                            if let Some((et, eb, _)) = resolve_col_bounds(
                                col_top, col_bot, p_top, p_bottom, None, false, j,
                            ) {
                                scratch.et_tile[lj] = et;
                                scratch.eb_tile[lj] = eb;
                            } else {
                                scratch.flags_tile[lj] |= FLAG_COL_INVALID;
                            }
                        }
                    }

                    if is_half_out {
                        let k0 = boundary_zero_index(forward, nlev);
                        init_half_boundary_row_erased(
                            &mut out_rows[k0],
                            0..tile_cols,
                            &scratch.flags_tile,
                            tile_cols,
                        );
                    }

                    let v_base = o * nlev * n_inner + col_start;
                    for_each_cumsum_k(nlev, forward, |k| {
                        let out_k = if is_half_out {
                            write_half_step_index(forward, k)
                        } else {
                            k
                        };
                        let out_row = &mut out_rows[out_k];
                        step_cumsum_row_erased(
                            values,
                            v_base + k * n_inner,
                            out_row,
                            0,
                            &mut scratch.v_row,
                            &mut scratch.out_row,
                            &mut scratch.sum_tile,
                            &mut scratch.flags_tile,
                            tile_cols,
                            skipna,
                            divide_by_g,
                            rg,
                            |lj| {
                                let ps_j = ps_row[lj];
                                if !has_bounds {
                                    da[k] + db[k] * ps_j
                                } else {
                                    let (lo, hi) = hyb.layer_bounds(k, ps_j);
                                    layer_overlap(lo, hi, scratch.et_tile[lj], scratch.eb_tile[lj])
                                }
                            },
                        );
                    });
                    Ok(())
                },
            )?;
            return Ok(out);
        }

        VerticalCoordErased::HalfPressures {
            p_half,
            is_1d: true,
            ps,
        }
        | VerticalCoordErased::FullPressures {
            p_full: p_half,
            is_1d: true,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoordErased::FullPressures { .. });
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }
            let p1d = Pressure1D::from_1d(p_half, is_full, nlev, p_top, p_bottom, ps.is_some())?;
            let forward = is_forward_order(config.direction, p1d.reversed);

            let fast_weights = if !has_bounds && ps.is_none() {
                Some(&p1d.dp[..])
            } else {
                p1d.eff_weights.as_deref()
            };

            if let Some(weights) = fast_weights {
                if p1d.scalar_bounds_nan {
                    out_fill_f64(&mut out.as_mut_slice(), f64::NAN);
                    return Ok(out);
                }
                if n_inner == 1 {
                    dispatch_cumsum_tiles_erased(
                        &mut out,
                        ncol,
                        nlev,
                        out_nlev,
                        || CumsumScratchErased::new(nlev, false, false, 0, is_half_out),
                        |sc, col_start, mut out_chunk| {
                            let tile_cols = out_chunk.len() / out_nlev;
                            for lj in 0..tile_cols {
                                let j = col_start + lj;
                                let dst = out_reborrow_range(
                                    &mut out_chunk,
                                    lj * out_nlev..(lj + 1) * out_nlev,
                                );
                                run_cumsum_col_erased(
                                    values,
                                    j * nlev,
                                    nlev,
                                    dst,
                                    out_nlev,
                                    forward,
                                    is_half_out,
                                    skipna,
                                    divide_by_g,
                                    rg,
                                    &mut sc.v_col,
                                    &mut sc.out_col,
                                    |k| weights[k],
                                );
                            }
                            Ok(())
                        },
                    )?;
                    return Ok(out);
                }

                // Strided n_inner > 1 with 1D weights
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols().max(1);
                let par = should_parallelize(ncol * nlev);
                dispatch_strided_out_tiles(
                    &mut out,
                    n_outer,
                    out_nlev,
                    n_inner,
                    strided_tile,
                    par,
                    || CumsumScratchErased::new(nlev, false, false, strided_tile, is_half_out),
                    |scratch, o, col_start, tile_cols, out_rows| {
                        let v_base = o * nlev * n_inner;
                        scratch.sum_tile[..tile_cols].fill(0.0);
                        scratch.flags_tile[..tile_cols].fill(0);
                        if is_half_out {
                            let k0 = boundary_zero_index(forward, nlev);
                            out_fill_range_f64(&mut out_rows[k0], 0..tile_cols, 0.0);
                        }
                        for_each_cumsum_k(nlev, forward, |k| {
                            let wk = weights[k];
                            let out_k = if is_half_out {
                                write_half_step_index(forward, k)
                            } else {
                                k
                            };
                            step_cumsum_row_erased(
                                values,
                                v_base + k * n_inner + col_start,
                                &mut out_rows[out_k],
                                0,
                                &mut scratch.v_row,
                                &mut scratch.out_row,
                                &mut scratch.sum_tile,
                                &mut scratch.flags_tile,
                                tile_cols,
                                skipna,
                                divide_by_g,
                                rg,
                                |_| wk,
                            );
                        });
                        Ok(())
                    },
                )?;
                return Ok(out);
            }

            // 1D pressures with per-column ps or per-column bounds
            if n_inner == 1 {
                dispatch_cumsum_tiles_erased(
                    &mut out,
                    ncol,
                    nlev,
                    out_nlev,
                    || CumsumScratchErased::new(nlev, false, false, 0, is_half_out),
                    |scratch, col_start, mut out_chunk| {
                        let tile_cols = out_chunk.len() / out_nlev;
                        for lj in 0..tile_cols {
                            let j = col_start + lj;
                            let ps_j = ps.map(|s| s[j]);
                            let mut dst = out_reborrow_range(
                                &mut out_chunk,
                                lj * out_nlev..(lj + 1) * out_nlev,
                            );
                            if compute_pressure_weights_inplace(
                                &p1d.p_lo,
                                &p1d.p_hi,
                                is_full,
                                p_top,
                                p_bottom,
                                ps_j,
                                j,
                                &mut scratch.w_buf,
                            )
                            .is_none()
                            {
                                out_fill_f64(&mut dst, f64::NAN);
                                continue;
                            }
                            run_cumsum_col_erased(
                                values,
                                j * nlev,
                                nlev,
                                dst,
                                out_nlev,
                                forward,
                                is_half_out,
                                skipna,
                                divide_by_g,
                                rg,
                                &mut scratch.v_col,
                                &mut scratch.out_col,
                                |k| scratch.w_buf[k],
                            );
                        }
                        Ok(())
                    },
                )?;
                return Ok(out);
            }

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols().max(1);
            let par = should_parallelize(ncol * nlev);
            let col_top = if !p1d.reversed {
                p1d.p_lo[0]
            } else {
                p1d.p_lo[nlev - 1]
            };
            let col_bot = if !p1d.reversed {
                p1d.p_hi[nlev - 1]
            } else {
                p1d.p_hi[0]
            };
            let bottom_k = if !p1d.reversed { nlev - 1 } else { 0 };
            dispatch_strided_out_tiles(
                &mut out,
                n_outer,
                out_nlev,
                n_inner,
                strided_tile,
                par,
                || CumsumScratchErased::new(nlev, false, false, strided_tile, is_half_out),
                |scratch, o, col_start, tile_cols, out_rows| {
                    let v_base = o * nlev * n_inner;
                    scratch.sum_tile[..tile_cols].fill(0.0);
                    scratch.flags_tile[..tile_cols].fill(0);
                    for lj in 0..tile_cols {
                        let j = o * n_inner + col_start + lj;
                        let ps_j = ps.map(|s| s[j]);
                        if let Some((et, eb, _)) =
                            resolve_col_bounds(col_top, col_bot, p_top, p_bottom, ps_j, is_full, j)
                        {
                            scratch.et_tile[lj] = et;
                            scratch.eb_tile[lj] = eb;
                        } else {
                            scratch.flags_tile[lj] |= FLAG_COL_INVALID;
                        }
                    }
                    if is_half_out {
                        let k0 = boundary_zero_index(forward, nlev);
                        init_half_boundary_row_erased(
                            &mut out_rows[k0],
                            0..tile_cols,
                            &scratch.flags_tile,
                            tile_cols,
                        );
                    }
                    for_each_cumsum_k(nlev, forward, |k| {
                        let lo = p1d.p_lo[k];
                        let hi = p1d.p_hi[k];
                        let out_k = if is_half_out {
                            write_half_step_index(forward, k)
                        } else {
                            k
                        };
                        step_cumsum_row_erased(
                            values,
                            v_base + k * n_inner + col_start,
                            &mut out_rows[out_k],
                            0,
                            &mut scratch.v_row,
                            &mut scratch.out_row,
                            &mut scratch.sum_tile,
                            &mut scratch.flags_tile,
                            tile_cols,
                            skipna,
                            divide_by_g,
                            rg,
                            |lj| {
                                let effective_hi = if is_full && k == bottom_k {
                                    if let Some(ps_s) = ps {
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
                                layer_overlap(
                                    lo,
                                    effective_hi,
                                    scratch.et_tile[lj],
                                    scratch.eb_tile[lj],
                                )
                            },
                        );
                    });
                    Ok(())
                },
            )?;
            return Ok(out);
        }

        VerticalCoordErased::HalfPressures {
            p_half,
            is_1d: false,
            ps,
        }
        | VerticalCoordErased::FullPressures {
            p_full: p_half,
            is_1d: false,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoordErased::FullPressures { .. });
            let p_nlev = nlev + usize::from(!is_full);
            if p_half.len() != ncol * p_nlev {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("N-D pressure len {}", ncol * p_nlev),
                    actual: p_half.len().to_string(),
                });
            }
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }

            if n_inner == 1 {
                dispatch_cumsum_tiles_erased(
                    &mut out,
                    ncol,
                    nlev,
                    out_nlev,
                    || CumsumScratchErased::new(nlev, true, !is_full, 0, is_half_out),
                    |scratch, col_start, mut out_chunk| {
                        let tile_cols = out_chunk.len() / out_nlev;
                        for lj in 0..tile_cols {
                            let j = col_start + lj;
                            let p_col =
                                read_slice_f64(p_half, j * p_nlev, p_nlev, &mut scratch.p_row);
                            let status = if is_full {
                                prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                            } else {
                                prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                            };
                            let mut dst = out_reborrow_range(
                                &mut out_chunk,
                                lj * out_nlev..(lj + 1) * out_nlev,
                            );
                            let reversed = match status {
                                NdColStatus::AllMasked => {
                                    out_fill_f64(&mut dst, f64::NAN);
                                    continue;
                                }
                                NdColStatus::AllValid { reversed }
                                | NdColStatus::HasMaskedLayers { reversed } => reversed,
                            };
                            let ps_j = ps.map(|s| s[j]);
                            if (has_bounds || ps_j.is_some())
                                && compute_pressure_weights_inplace(
                                    &scratch.nd.p_lo,
                                    &scratch.nd.p_hi,
                                    is_full,
                                    p_top,
                                    p_bottom,
                                    ps_j,
                                    j,
                                    &mut scratch.w_buf,
                                )
                                .is_none()
                            {
                                out_fill_f64(&mut dst, f64::NAN);
                                continue;
                            }
                            let weights = if has_bounds || ps_j.is_some() {
                                &scratch.w_buf[..]
                            } else {
                                &scratch.nd.dp[..]
                            };
                            let forward = is_forward_order(config.direction, reversed);
                            run_cumsum_col_erased(
                                values,
                                j * nlev,
                                nlev,
                                dst,
                                out_nlev,
                                forward,
                                is_half_out,
                                skipna,
                                divide_by_g,
                                rg,
                                &mut scratch.v_col,
                                &mut scratch.out_col,
                                |k| weights[k],
                            );
                        }
                        Ok(())
                    },
                )?;
                return Ok(out);
            }

            // Strided n_inner > 1 with N-D pressures (level-outer over tile_cols)
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols().max(1);
            let par = should_parallelize(ncol * nlev);
            dispatch_strided_out_tiles(
                &mut out,
                n_outer,
                out_nlev,
                n_inner,
                strided_tile,
                par,
                || CumsumScratchErased::new(nlev, true, !is_full, strided_tile, is_half_out),
                |scratch, o, col_start, tile_cols, out_rows| {
                    let v_base = o * nlev * n_inner;
                    p_half.gather_nd_tile(
                        o,
                        col_start,
                        tile_cols,
                        p_nlev,
                        n_inner,
                        &mut scratch.p_row,
                    );
                    scratch.sum_tile[..tile_cols].fill(0.0);
                    scratch.flags_tile[..tile_cols].fill(0);
                    let mut saw_forward = false;
                    let mut saw_backward = false;

                    for lj in 0..tile_cols {
                        let j = o * n_inner + col_start + lj;
                        let p_col = &scratch.p_row[lj * p_nlev..(lj + 1) * p_nlev];
                        let status = if is_full {
                            prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                        } else {
                            prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                        };
                        let reversed = match status {
                            NdColStatus::AllMasked => {
                                scratch.flags_tile[lj] = FLAG_COL_INVALID;
                                scratch.col_dir[lj] = -1;
                                continue;
                            }
                            NdColStatus::AllValid { reversed }
                            | NdColStatus::HasMaskedLayers { reversed } => reversed,
                        };
                        let ps_j = ps.map(|s| s[j]);
                        let w_dst = &mut scratch.w_tile[lj * nlev..(lj + 1) * nlev];
                        if has_bounds || ps_j.is_some() {
                            if compute_pressure_weights_inplace(
                                &scratch.nd.p_lo,
                                &scratch.nd.p_hi,
                                is_full,
                                p_top,
                                p_bottom,
                                ps_j,
                                j,
                                w_dst,
                            )
                            .is_none()
                            {
                                scratch.flags_tile[lj] = FLAG_COL_INVALID;
                                scratch.col_dir[lj] = -1;
                                continue;
                            }
                        } else {
                            w_dst.copy_from_slice(&scratch.nd.dp);
                        }
                        let col_fwd = is_forward_order(config.direction, reversed);
                        scratch.col_dir[lj] = i8::from(col_fwd);
                        if col_fwd {
                            saw_forward = true;
                        } else {
                            saw_backward = true;
                        }
                    }

                    if !saw_forward || !saw_backward {
                        // Uniform tile direction (standard case): pure level-outer row sweep
                        let tile_fwd = saw_forward;
                        if is_half_out {
                            let k0 = boundary_zero_index(tile_fwd, nlev);
                            init_half_boundary_row_erased(
                                &mut out_rows[k0],
                                0..tile_cols,
                                &scratch.flags_tile,
                                tile_cols,
                            );
                        }
                        for_each_cumsum_k(nlev, tile_fwd, |k| {
                            let out_k = if is_half_out {
                                write_half_step_index(tile_fwd, k)
                            } else {
                                k
                            };
                            step_cumsum_row_erased(
                                values,
                                v_base + k * n_inner + col_start,
                                &mut out_rows[out_k],
                                0,
                                &mut scratch.v_row,
                                &mut scratch.out_row,
                                &mut scratch.sum_tile,
                                &mut scratch.flags_tile,
                                tile_cols,
                                skipna,
                                divide_by_g,
                                rg,
                                |lj| scratch.w_tile[lj * nlev + k],
                            );
                        });
                    } else {
                        // Rare mixed-direction tile: run forward and backward subsets separately
                        for lj in 0..tile_cols {
                            let dir_flag = scratch.col_dir[lj];
                            if dir_flag < 0 {
                                for k in 0..out_nlev {
                                    out_fill_range_f64(&mut out_rows[k], lj..lj + 1, f64::NAN);
                                }
                                continue;
                            }
                            let col_fwd = dir_flag == 1;
                            if is_half_out {
                                let k0 = boundary_zero_index(col_fwd, nlev);
                                out_fill_range_f64(&mut out_rows[k0], lj..lj + 1, 0.0);
                            }
                            let mut sum = 0.0_f64;
                            let mut flags = 0_u8;
                            for_each_cumsum_k(nlev, col_fwd, |k| {
                                let v = values.get_f64(v_base + k * n_inner + col_start + lj);
                                let val = step_cumsum_state(
                                    v,
                                    scratch.w_tile[lj * nlev + k],
                                    skipna,
                                    divide_by_g,
                                    rg,
                                    &mut sum,
                                    &mut flags,
                                );
                                let out_k = if is_half_out {
                                    write_half_step_index(col_fwd, k)
                                } else {
                                    k
                                };
                                out_rows[out_k].write_f64(lj..lj + 1, &[val]);
                            });
                        }
                    }
                    Ok(())
                },
            )?;
            Ok(out)
        }
    }
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`column_cumsum_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_cumsum<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
) -> Result<Vec<T>> {
    column_cumsum_strided(values, ncol, nlev, 1, coord, p_top, p_bottom, config)
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`column_cumsum_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_cumsum_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    column_cumsum_strided_with_constants(
        values, ncol, nlev, 1, coord, p_top, p_bottom, config, constants,
    )
}

/// Owned vertical coordinate geometry for [`StreamingColumnCumsumState`].
#[derive(Debug, Clone)]
pub(crate) enum StreamingCumsumCoord {
    Hybrid {
        geom: HybridGeom,
        ps: Vec<f64>,
    },
    Pressure1D {
        geom: Pressure1D,
        ps: Option<Vec<f64>>,
    },
}

/// Zero-3D stateful cross-chunk cumulative vertical integrator.
///
/// Holds only a 2D running-sum buffer (`8 * ncol` bytes) and `u8` status flags (`ncol` bytes),
/// advancing seamlessly across contiguous vertical chunks `[k_start, k_stop)` in either
/// `"top_down"` or `"bottom_up"` order.
#[derive(Debug, Clone)]
pub struct StreamingColumnCumsumState {
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ncol: usize,
    coord: StreamingCumsumCoord,
    p_top: OwnedBound,
    p_bottom: OwnedBound,
    config: ColumnCumsumConfig,
    constants: ThermodynamicConstants,
    has_bounds: bool,
    forward: bool,
    input_is_f32: bool,
    steps_done: usize,
    running_sum: Vec<f64>,
    flags: Vec<u8>,
    consumed: bool,
}

#[inline]
fn streaming_step_weight(
    coord: &StreamingCumsumCoord,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    nlev: usize,
    has_bounds: bool,
    col_j: usize,
    k_global: usize,
) -> f64 {
    match coord {
        StreamingCumsumCoord::Hybrid { geom, ps } => {
            let ps_j = ps[col_j];
            if !has_bounds {
                geom.da[k_global] + geom.db[k_global] * ps_j
            } else {
                let (col_top, col_bot) = geom.col_bounds(ps_j);
                let Some((et, eb, _)) =
                    resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, col_j)
                else {
                    return f64::NAN;
                };
                let (lo, hi) = geom.layer_bounds(k_global, ps_j);
                layer_overlap(lo, hi, et, eb)
            }
        }
        StreamingCumsumCoord::Pressure1D { geom, ps } => {
            if let Some(ref w) = geom.eff_weights {
                w[k_global]
            } else if !has_bounds && ps.is_none() {
                geom.dp[k_global]
            } else {
                let ps_j = ps.as_ref().map(|s| s[col_j]);
                let col_top = if !geom.reversed {
                    geom.p_lo[0]
                } else {
                    geom.p_lo[nlev - 1]
                };
                let col_bot = if !geom.reversed {
                    geom.p_hi[nlev - 1]
                } else {
                    geom.p_hi[0]
                };
                let Some((et, eb, _)) = resolve_col_bounds(
                    col_top,
                    col_bot,
                    p_top,
                    p_bottom,
                    ps_j,
                    geom.is_full,
                    col_j,
                ) else {
                    return f64::NAN;
                };
                let bottom_k = if !geom.reversed { nlev - 1 } else { 0 };
                let lo = geom.p_lo[k_global];
                let hi = geom.p_hi[k_global];
                let eff_hi = if geom.is_full && k_global == bottom_k {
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
                layer_overlap(lo, eff_hi, et, eb)
            }
        }
    }
}

impl StreamingColumnCumsumState {
    /// Construct a new streaming cumulative integrator for `(n_outer, nlev, n_inner)` hybrid columns.
    ///
    /// Tracks running 2D interface sums `O(ncol)` across contiguous `TopDown` or `BottomUp` slabs
    /// `[k_start, k_stop)` without allocating 3D pressure arrays; detects reversed `(ak, bk)`
    /// ordering automatically and clips partial-layer `[p_top, p_bottom]` overlaps.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        config: ColumnCumsumConfig,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive".to_string(),
            ));
        }
        constants.validate()?;
        let ncol = n_outer
            .checked_mul(n_inner)
            .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
        validate_bound_pair(p_top, p_bottom, ncol)?;
        let geom = HybridGeom::new(ak, bk, nlev, ps, ncol)?;
        let forward = is_forward_order(config.direction, geom.reversed);
        let mut flags = vec![0_u8; ncol];
        let pt_owned = OwnedBound::from_spec(p_top);
        let pb_owned = OwnedBound::from_spec(p_bottom);
        let has_bounds = !bound_is_none(p_top) || !bound_is_none(p_bottom);
        if has_bounds {
            for j in 0..ncol {
                let (col_top, col_bot) = geom.col_bounds(ps[j]);
                if resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, j).is_none() {
                    flags[j] |= FLAG_COL_INVALID;
                }
            }
        }
        Ok(Self {
            n_outer,
            nlev,
            n_inner,
            ncol,
            coord: StreamingCumsumCoord::Hybrid {
                geom,
                ps: ps.to_vec(),
            },
            p_top: pt_owned,
            p_bottom: pb_owned,
            config,
            constants,
            has_bounds,
            forward,
            input_is_f32: false,
            steps_done: 0,
            running_sum: vec![0.0_f64; ncol],
            flags,
            consumed: false,
        })
    }

    /// Construct a streaming cumulative integrator for 1D `pressure` (`is_full = true`) or `half_pressures` (`is_full = false`).
    ///
    /// Detects ascending vs descending `pressures` automatically and optionally clamps the bottom
    /// boundary at `ps` when `ps` is supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn new_pressure_1d<P: FullposFloat>(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        pressures: &[P],
        is_full: bool,
        ps: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        config: ColumnCumsumConfig,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive".to_string(),
            ));
        }
        constants.validate()?;
        let ncol = n_outer
            .checked_mul(n_inner)
            .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
        validate_bound_pair(p_top, p_bottom, ncol)?;
        if let Some(ps_s) = ps {
            validate_surface_pressures(ps_s, ncol)?;
        }
        let geom = Pressure1D::from_1d(
            FloatSlice::from_slice(pressures),
            is_full,
            nlev,
            p_top,
            p_bottom,
            ps.is_some(),
        )?;
        let forward = is_forward_order(config.direction, geom.reversed);
        let mut flags = vec![0_u8; ncol];
        let pt_owned = OwnedBound::from_spec(p_top);
        let pb_owned = OwnedBound::from_spec(p_bottom);
        let has_bounds = !bound_is_none(p_top) || !bound_is_none(p_bottom);
        if geom.scalar_bounds_nan {
            flags.fill(FLAG_COL_INVALID);
        } else if has_bounds || ps.is_some() {
            let col_top = if !geom.reversed {
                geom.p_lo[0]
            } else {
                geom.p_lo[nlev - 1]
            };
            let col_bot = if !geom.reversed {
                geom.p_hi[nlev - 1]
            } else {
                geom.p_hi[0]
            };
            for j in 0..ncol {
                let ps_j = ps.map(|s| s[j]);
                if resolve_col_bounds(col_top, col_bot, p_top, p_bottom, ps_j, is_full, j).is_none()
                {
                    flags[j] |= FLAG_COL_INVALID;
                }
            }
        }
        Ok(Self {
            n_outer,
            nlev,
            n_inner,
            ncol,
            coord: StreamingCumsumCoord::Pressure1D {
                geom,
                ps: ps.map(|s| s.to_vec()),
            },
            p_top: pt_owned,
            p_bottom: pb_owned,
            config,
            constants,
            has_bounds,
            forward,
            input_is_f32: false,
            steps_done: 0,
            running_sum: vec![0.0_f64; ncol],
            flags,
            consumed: false,
        })
    }

    /// Configure whether incoming chunk elements are `f32` (`true`) or `f64` (`false`) for memory estimates.
    pub fn with_input_is_f32(mut self, input_is_f32: bool) -> Self {
        self.input_is_f32 = input_is_f32;
        self
    }

    /// Update whether incoming chunk elements are `f32` (`true`) or `f64` (`false`) for memory estimates.
    pub fn set_input_is_f32(&mut self, input_is_f32: bool) {
        self.input_is_f32 = input_is_f32;
    }

    /// Estimate pre-flight memory footprint \[bytes\] for a chunk of `chunk_levels`.
    pub fn estimate_memory_bytes_typed(
        &self,
        chunk_levels: usize,
        is_f32: bool,
    ) -> Result<StreamingMemoryEstimate> {
        let elem_bytes: u64 = if is_f32 { 4 } else { 8 };
        let coord_bytes = match &self.coord {
            StreamingCumsumCoord::Hybrid { geom, ps } => {
                ((geom.ak.len() + geom.bk.len() + geom.da.len() + geom.db.len() + ps.len())
                    * std::mem::size_of::<f64>()) as u64
            }
            StreamingCumsumCoord::Pressure1D { geom, ps } => {
                let p_bytes = (geom.p_lo.len() + geom.p_hi.len() + geom.dp.len())
                    * std::mem::size_of::<f64>();
                let ps_bytes = ps
                    .as_ref()
                    .map_or(0, |v| v.len() * std::mem::size_of::<f64>());
                (p_bytes + ps_bytes) as u64
            }
        };
        let state_bytes = (self.ncol * (std::mem::size_of::<f64>() + 1)) as u64
            + coord_bytes
            + self.p_top.heap_bytes()
            + self.p_bottom.heap_bytes();
        let per_level_input_bytes = (self.ncol as u64) * elem_bytes;
        let threads = fullpos_core::active_rayon_threads().max(1) as u64;
        let tile_scratch_bytes =
            threads * (fullpos_core::runtime_config::stream_tile_cols() as u64) * 32;
        StreamingMemoryEstimate::new(
            self.ncol,
            self.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }

    /// Number of vertical levels processed so far.
    pub fn steps_done(&self) -> usize {
        self.steps_done
    }

    /// Total vertical levels expected across the full column.
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    /// Whether physical integration advances forward (`0 -> nlev`) in array index order.
    pub fn is_forward(&self) -> bool {
        self.forward
    }

    /// Number of vertical levels emitted by the next chunk of `chunk_levels`.
    pub fn next_chunk_output_levels(&self, chunk_levels: usize) -> usize {
        if self.config.level_location == LevelLocation::Half && self.steps_done == 0 {
            chunk_levels + 1
        } else {
            chunk_levels
        }
    }

    /// Reset internal 2D accumulator state in place without freeing buffers.
    pub fn reset(&mut self) {
        reset_vec_with(&mut self.running_sum, self.ncol, 0.0);
        self.steps_done = 0;
        for f in &mut self.flags {
            *f &= FLAG_COL_INVALID;
        }
        self.consumed = false;
    }

    /// Validate and resolve `[k_start, k_stop)` for the next contiguous chunk.
    pub(crate) fn resolve_chunk_bounds(
        &self,
        chunk_levels: usize,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> Result<(usize, usize)> {
        if chunk_levels == 0 {
            return Err(FullposError::InvalidArgument(
                "chunk_levels must be positive".to_string(),
            ));
        }
        let (ks, ke) = if self.forward {
            let expected_start = self.steps_done;
            let ks = k_start.unwrap_or(expected_start);
            let computed_end = ks.checked_add(chunk_levels);
            let ke = match k_stop {
                Some(ke) => ke,
                None => computed_end.ok_or_else(|| {
                    FullposError::InvalidArgument(format!(
                        "expected contiguous forward chunk [{expected_start}, {}), got overflowing [{ks}, {ks} + {chunk_levels}) (chunk_levels={chunk_levels}, nlev={})",
                        expected_start.saturating_add(chunk_levels),
                        self.nlev
                    ))
                })?,
            };
            if ks != expected_start || computed_end != Some(ke) || ke > self.nlev {
                return Err(FullposError::InvalidArgument(format!(
                    "expected contiguous forward chunk [{expected_start}, {}), got [{ks}, {ke}) (chunk_levels={chunk_levels}, nlev={})",
                    expected_start.saturating_add(chunk_levels),
                    self.nlev
                )));
            }
            (ks, ke)
        } else {
            let expected_stop = self.nlev.checked_sub(self.steps_done).ok_or_else(|| {
                FullposError::InvalidArgument("all vertical levels already processed".to_string())
            })?;
            let ke = k_stop.unwrap_or(expected_stop);
            let ks = k_start.unwrap_or_else(|| ke.saturating_sub(chunk_levels));
            if ke != expected_stop || ks.checked_add(chunk_levels) != Some(ke) {
                return Err(FullposError::InvalidArgument(format!(
                    "expected contiguous reverse chunk [{}, {expected_stop}), got [{ks}, {ke}) (chunk_levels={chunk_levels}, nlev={})",
                    expected_stop.saturating_sub(chunk_levels),
                    self.nlev
                )));
            }
            (ks, ke)
        };
        Ok((ks, ke))
    }

    /// Advance the streaming state across contiguous chunk `[k_start, k_stop)` (`chunk_levels` levels)
    /// and return the emitted chunk output `(n_outer, out_chunk_nlev, n_inner)`.
    pub fn update_chunk<T: ZeroAllocFloat>(
        &mut self,
        values_chunk: &[T],
        chunk_levels: usize,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> Result<Vec<T>> {
        ensure_not_consumed(self.consumed)?;
        let expected_in = self
            .ncol
            .checked_mul(chunk_levels)
            .ok_or_else(|| FullposError::InvalidArgument("chunk length overflow".to_string()))?;
        if values_chunk.len() != expected_in {
            return Err(FullposError::DimensionMismatch {
                expected: format!("chunk len {expected_in}"),
                actual: values_chunk.len().to_string(),
            });
        }
        let (ks, ke) = self.resolve_chunk_bounds(chunk_levels, k_start, k_stop)?;
        if self.ncol == 0 {
            let _ = ke;
            self.steps_done += chunk_levels;
            return Ok(Vec::new());
        }
        let include_boundary =
            self.config.level_location == LevelLocation::Half && self.steps_done == 0;
        let out_chunk_nlev = chunk_levels + usize::from(include_boundary);
        let mut out = T::alloc_zeroed(self.ncol * out_chunk_nlev);

        let rg = self.constants.g;
        let divide_by_g = self.config.divide_by_g;
        let skipna = self.config.skipna;
        let forward = self.forward;
        let n_outer = self.n_outer;
        let n_inner = self.n_inner;
        let nlev = self.nlev;
        let has_bounds = self.has_bounds;
        let pt_spec = self.p_top.as_spec();
        let pb_spec = self.p_bottom.as_spec();

        let coord = &self.coord;
        let eval_weight = |col_j: usize, k_global: usize| -> f64 {
            streaming_step_weight(coord, pt_spec, pb_spec, nlev, has_bounds, col_j, k_global)
        };

        if n_inner == 1 {
            let run_tile = |col_start: usize,
                            sum_slice: &mut [f64],
                            flag_slice: &mut [u8],
                            out_slice: &mut [T]| {
                let tile_cols = sum_slice.len();
                for lj in 0..tile_cols {
                    let j = col_start + lj;
                    let col_in = &values_chunk[j * chunk_levels..(j + 1) * chunk_levels];
                    let dst = &mut out_slice[lj * out_chunk_nlev..(lj + 1) * out_chunk_nlev];
                    run_cumsum_col_1d_fn(
                        col_in,
                        dst,
                        forward,
                        include_boundary,
                        skipna,
                        divide_by_g,
                        rg,
                        &mut sum_slice[lj],
                        &mut flag_slice[lj],
                        |local_k| eval_weight(j, ks + local_k),
                    );
                }
            };
            if should_parallelize(self.ncol * chunk_levels) {
                let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                let jobs: Vec<_> = self
                    .running_sum
                    .chunks_mut(vertical_tile)
                    .zip(self.flags.chunks_mut(vertical_tile))
                    .zip(out.chunks_mut(vertical_tile * out_chunk_nlev))
                    .enumerate()
                    .map(|(t, ((s, f), o))| (t * vertical_tile, s, f, o))
                    .collect();
                par_for_each_vec(jobs, true, |(col_start, s, f, o)| {
                    run_tile(col_start, s, f, o);
                });
            } else {
                run_tile(0, &mut self.running_sum, &mut self.flags, &mut out);
            }
        } else {
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols().max(1);
            let par = should_parallelize(self.ncol * chunk_levels);
            let (mut flat_out, tiles_per_row) = collect_strided_slice_tiles_mut(
                &mut out,
                n_outer,
                out_chunk_nlev,
                n_inner,
                strided_tile,
            )?;
            let mut sum_tiles: Vec<&mut [f64]> = Vec::with_capacity(n_outer * tiles_per_row);
            for plane in self.running_sum.chunks_exact_mut(n_inner) {
                sum_tiles.extend(plane.chunks_mut(strided_tile));
            }
            let mut flag_tiles: Vec<&mut [u8]> = Vec::with_capacity(n_outer * tiles_per_row);
            for plane in self.flags.chunks_exact_mut(n_inner) {
                flag_tiles.extend(plane.chunks_mut(strided_tile));
            }
            let run_tile = |tile_idx: usize,
                            out_rows: &mut [&mut [T]],
                            sum_tile: &mut [f64],
                            flag_tile: &mut [u8]| {
                let o = tile_idx / tiles_per_row;
                let t_idx = tile_idx % tiles_per_row;
                let col_start = t_idx * strided_tile;
                let tile_cols = sum_tile.len();
                let v_base = o * chunk_levels * n_inner + col_start;
                if include_boundary {
                    let k0 = if forward { 0 } else { out_chunk_nlev - 1 };
                    init_half_boundary_row(out_rows[k0], flag_tile, tile_cols);
                }
                for_each_cumsum_k(chunk_levels, forward, |local_k| {
                    let k_global = ks + local_k;
                    let in_row = &values_chunk
                        [v_base + local_k * n_inner..v_base + local_k * n_inner + tile_cols];
                    let out_k = if include_boundary {
                        write_half_step_index(forward, local_k)
                    } else {
                        local_k
                    };
                    let out_row = &mut *out_rows[out_k];
                    step_cumsum_row(
                        in_row,
                        out_row,
                        sum_tile,
                        flag_tile,
                        tile_cols,
                        skipna,
                        divide_by_g,
                        rg,
                        |lj| eval_weight(o * n_inner + col_start + lj, k_global),
                    );
                });
            };
            if par {
                let jobs: Vec<_> = flat_out
                    .chunks_exact_mut(out_chunk_nlev)
                    .zip(sum_tiles)
                    .zip(flag_tiles)
                    .enumerate()
                    .map(|(tile_idx, ((out_rows, s_tile), f_tile))| {
                        (tile_idx, out_rows, s_tile, f_tile)
                    })
                    .collect();
                par_for_each_vec(jobs, true, |(tile_idx, out_rows, s_tile, f_tile)| {
                    run_tile(tile_idx, out_rows, s_tile, f_tile);
                });
            } else {
                flat_out
                    .chunks_exact_mut(out_chunk_nlev)
                    .zip(sum_tiles)
                    .zip(flag_tiles)
                    .enumerate()
                    .for_each(|(tile_idx, ((out_rows, s_tile), f_tile))| {
                        run_tile(tile_idx, out_rows, s_tile, f_tile);
                    });
            }
        }

        let _ = ke;
        self.steps_done += chunk_levels;
        Ok(out)
    }

    /// Return the finalized 2D cumulative column total (`ncol`, matching `column_integral`).
    pub fn finalize<T: ZeroAllocFloat>(&self) -> Result<Vec<T>> {
        ensure_not_consumed(self.consumed)?;
        let rg = self.constants.g;
        let divide_by_g = self.config.divide_by_g;
        let skipna = self.config.skipna;
        let mut out = T::alloc_zeroed(self.ncol);
        for (dst, (&sum, &flag)) in out
            .iter_mut()
            .zip(self.running_sum.iter().zip(self.flags.iter()))
        {
            *dst = T::from_f64(read_final_state_val(sum, flag, skipna, divide_by_g, rg));
        }
        Ok(out)
    }

    /// Return finalized 2D `f64` cumulative column total, optionally consuming `running_sum` in-place.
    ///
    /// When `consume = true`, moves `running_sum` out via `std::mem::take` (zero-copy) and marks
    /// the state consumed until `reset()` is called.
    pub fn finalize_f64_with_consume(&mut self, consume: bool) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize::<f64>();
        }
        let rg = self.constants.g;
        let divide_by_g = self.config.divide_by_g;
        let skipna = self.config.skipna;
        let mut out = std::mem::take(&mut self.running_sum);
        for (dst, &flag) in out.iter_mut().zip(self.flags.iter()) {
            *dst = read_final_state_val(*dst, flag, skipna, divide_by_g, rg);
        }
        self.consumed = true;
        Ok(out)
    }

    /// Return finalized 2D `T` cumulative column total, optionally freeing internal buffers.
    pub fn finalize_with_consume<T: ZeroAllocFloat>(&mut self, consume: bool) -> Result<Vec<T>> {
        ensure_not_consumed(self.consumed)?;
        let out = self.finalize::<T>()?;
        if consume {
            drop(std::mem::take(&mut self.running_sum));
            self.consumed = true;
        }
        Ok(out)
    }

    pub fn n_outer(&self) -> usize {
        self.n_outer
    }

    pub fn n_inner(&self) -> usize {
        self.n_inner
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    pub fn config(&self) -> ColumnCumsumConfig {
        self.config
    }

    pub fn constants(&self) -> &ThermodynamicConstants {
        &self.constants
    }
}

impl StreamingAccumulator for StreamingColumnCumsumState {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        self.estimate_memory_bytes_typed(chunk_levels, self.input_is_f32)
    }

    fn reset(&mut self) {
        StreamingColumnCumsumState::reset(self);
    }

    fn finalize(&self) -> Result<Self::Output> {
        StreamingColumnCumsumState::finalize::<f64>(self)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        self.finalize_f64_with_consume(consume)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_cumsum_empty_cols_hybrid_and_pressure() {
        let ak = [0.0, 2000.0, 5000.0, 0.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.6, 1.0];
        let p_full = [20_000.0, 50_000.0, 80_000.0, 100_000.0];

        for (n_outer, n_inner) in [(2_usize, 0_usize), (0, 3), (0, 0)] {
            for loc in [LevelLocation::Full, LevelLocation::Half] {
                for dir in [CumsumDirection::TopDown, CumsumDirection::BottomUp] {
                    let cfg = ColumnCumsumConfig {
                        direction: dir,
                        level_location: loc,
                        divide_by_g: true,
                        skipna: false,
                    };
                    let mut hyb = StreamingColumnCumsumState::new_hybrid(
                        n_outer,
                        4,
                        n_inner,
                        &ak,
                        &bk,
                        &[],
                        BoundSpec::None,
                        BoundSpec::None,
                        cfg,
                        ThermodynamicConstants::default(),
                    )
                    .unwrap();
                    let mut p1d = StreamingColumnCumsumState::new_pressure_1d(
                        n_outer,
                        4,
                        n_inner,
                        &p_full,
                        true,
                        None,
                        BoundSpec::None,
                        BoundSpec::None,
                        cfg,
                        ThermodynamicConstants::default(),
                    )
                    .unwrap();

                    for state in [&mut hyb, &mut p1d] {
                        let (r0, r1) = if state.is_forward() {
                            ((0, 2), (2, 4))
                        } else {
                            ((2, 4), (0, 2))
                        };
                        assert_eq!(
                            state.next_chunk_output_levels(2),
                            2 + usize::from(loc == LevelLocation::Half)
                        );
                        let c0 = state
                            .update_chunk::<f64>(&[], 2, Some(r0.0), Some(r0.1))
                            .unwrap();
                        assert!(c0.is_empty());
                        assert_eq!(state.steps_done(), 2);
                        assert_eq!(state.next_chunk_output_levels(2), 2);
                        let c1 = state
                            .update_chunk::<f64>(&[], 2, Some(r1.0), Some(r1.1))
                            .unwrap();
                        assert!(c1.is_empty());
                        assert_eq!(state.steps_done(), 4);
                        assert!(state.finalize::<f64>().unwrap().is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn test_streaming_cumsum_rejects_overflowing_k_start() {
        let ak = [0.0, 2000.0, 5000.0, 0.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.6, 1.0];
        let ps = [100_000.0_f64, 98_500.0_f64];
        let chunk = [1.0_f64, 2.0, 3.0, 4.0];

        for dir in [CumsumDirection::TopDown, CumsumDirection::BottomUp] {
            let cfg = ColumnCumsumConfig {
                direction: dir,
                level_location: LevelLocation::Full,
                divide_by_g: true,
                skipna: false,
            };
            let mut state = StreamingColumnCumsumState::new_hybrid(
                1,
                4,
                2,
                &ak,
                &bk,
                &ps,
                BoundSpec::None,
                BoundSpec::None,
                cfg,
                ThermodynamicConstants::default(),
            )
            .unwrap();

            for (ks, ke) in [
                (Some(usize::MAX), None),
                (Some(usize::MAX - 1), None),
                (Some(usize::MAX), Some(2)),
                (Some(usize::MAX), Some(4)),
            ] {
                let err = state.update_chunk(&chunk, 2, ks, ke).unwrap_err();
                assert!(
                    matches!(err, FullposError::InvalidArgument(_)),
                    "expected InvalidArgument for dir={dir:?}, bounds=({ks:?}, {ke:?}), got {err:?}"
                );
                assert_eq!(state.steps_done(), 0);
            }
        }
    }

    #[test]
    fn test_streaming_cumsum_hybrid_empty_grid_validation_and_reversed_order() {
        let cfg = ColumnCumsumConfig {
            direction: CumsumDirection::TopDown,
            level_location: LevelLocation::Full,
            divide_by_g: true,
            skipna: false,
        };
        let tc = ThermodynamicConstants::default();

        let invalid_cases: [(&str, [f64; 3], [f64; 3]); 5] = [
            ("nan_ak", [0.0, f64::NAN, 0.0], [0.0, 0.5, 1.0]),
            ("nan_bk", [0.0, 2000.0, 0.0], [0.0, f64::NAN, 1.0]),
            ("inf_ak", [0.0, f64::INFINITY, 0.0], [0.0, 0.5, 1.0]),
            (
                "neg_inf_bk",
                [0.0, 2000.0, 0.0],
                [0.0, f64::NEG_INFINITY, 1.0],
            ),
            ("non_monotonic", [0.0, 80_000.0, 0.0], [0.0, 0.5, 1.0]),
        ];
        for (label, ak, bk) in invalid_cases {
            let err = StreamingColumnCumsumState::new_hybrid(
                1,
                2,
                0,
                &ak,
                &bk,
                &[],
                BoundSpec::None,
                BoundSpec::None,
                cfg,
                tc,
            )
            .unwrap_err();
            assert!(
                matches!(err, FullposError::InvalidArgument(_)),
                "expected InvalidArgument for {label}, got {err:?}"
            );
        }

        // Preserve DimensionMismatch for ak/bk/ps length mismatches at ncol == 0 and ncol > 0.
        let valid_ak = [0.0, 2000.0, 0.0];
        let valid_bk = [0.0, 0.5, 1.0];
        assert!(matches!(
            StreamingColumnCumsumState::new_hybrid(
                1,
                2,
                0,
                &[0.0, 0.0],
                &valid_bk,
                &[],
                BoundSpec::None,
                BoundSpec::None,
                cfg,
                tc,
            ),
            Err(FullposError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            StreamingColumnCumsumState::new_hybrid(
                1,
                2,
                0,
                &valid_ak,
                &valid_bk,
                &[100_000.0],
                BoundSpec::None,
                BoundSpec::None,
                cfg,
                tc,
            ),
            Err(FullposError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            StreamingColumnCumsumState::new_hybrid(
                1,
                2,
                1,
                &valid_ak,
                &valid_bk,
                &[],
                BoundSpec::None,
                BoundSpec::None,
                cfg,
                tc,
            ),
            Err(FullposError::DimensionMismatch { .. })
        ));

        // Reversed (bottom-up) hybrid coefficients at ncol == 0 must detect reversed = true
        // and accept top-down chunks in descending index order: [1, 2) then [0, 1).
        let ak_rev = [0.0, 2000.0, 0.0];
        let bk_rev = [1.0, 0.5, 0.0];
        let mut state = StreamingColumnCumsumState::new_hybrid(
            1,
            2,
            0,
            &ak_rev,
            &bk_rev,
            &[],
            BoundSpec::None,
            BoundSpec::None,
            cfg,
            tc,
        )
        .unwrap();
        assert!(!state.is_forward());
        assert!(matches!(
            state.update_chunk::<f64>(&[], 1, Some(0), Some(1)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(state
            .update_chunk::<f64>(&[], 1, Some(1), Some(2))
            .unwrap()
            .is_empty());
        assert!(state
            .update_chunk::<f64>(&[], 1, Some(0), Some(1))
            .unwrap()
            .is_empty());
        assert!(state.finalize::<f64>().unwrap().is_empty());
    }
}

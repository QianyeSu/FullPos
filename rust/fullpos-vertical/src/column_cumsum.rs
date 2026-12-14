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

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

pub(crate) use crate::column_integral::Pressure1D as Pressure1DGeom;
use crate::column_integral::{
    compute_pressure_weights_inplace, BoundSpec, ColumnIntegralConfig, Pressure1D, VerticalCoord,
    ZeroAllocFloat,
};
use crate::constants::{DefaultThermo, ThermoConstSource, ThermodynamicConstants};
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    bound_is_none, ensure_not_consumed, finalize_scalar, layer_overlap, prepare_hybrid_geom,
    prepare_nd_full_col, prepare_nd_half_col, reset_vec_with, resolve_col_bounds,
    validate_bound_pair, validate_coord_empty, validate_coord_empty_hybrid, validate_strided_dims,
    validate_surface_pressures, FloatSlice, NdColStatus, NdPressureScratch, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate,
};

const FLAG_POISONED: u8 = 1 << 0;
const FLAG_ANY_POS: u8 = 1 << 1;
const FLAG_ANY_FINITE: u8 = 1 << 2;
const FLAG_COL_INVALID: u8 = 1 << 3;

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
        if ncol == 0 {
            validate_coord_empty_hybrid(ak.len(), bk.len(), ps.len(), nlev)?;
            let mut da = Vec::with_capacity(nlev);
            let mut db = Vec::with_capacity(nlev);
            for k in 0..nlev {
                da.push(ak[k + 1] - ak[k]);
                db.push(bk[k + 1] - bk[k]);
            }
            return Ok(Self {
                ak: ak.to_vec(),
                bk: bk.to_vec(),
                da,
                db,
                reversed: false,
            });
        }
        let core = prepare_hybrid_geom(ak, bk, nlev, ps, ncol)?;
        Ok(Self {
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            da: core.da,
            db: core.db,
            reversed: core.reversed,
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
fn step_cumsum_state(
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
fn boundary_zero_index(forward: bool, nlev: usize) -> usize {
    if forward {
        0
    } else {
        nlev
    }
}

#[inline(always)]
fn write_half_step_index(forward: bool, k: usize) -> usize {
    if forward {
        k + 1
    } else {
        k
    }
}

#[inline(always)]
fn for_each_cumsum_k(nlev: usize, forward: bool, mut step_k: impl FnMut(usize)) {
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

fn dispatch_cumsum_planes<T: Send>(
    out: &mut [T],
    out_nlev: usize,
    n_inner: usize,
    n_outer: usize,
    ncol: usize,
    nlev: usize,
    run_plane: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    if should_parallelize(ncol * nlev) && n_outer > 1 {
        out.par_chunks_exact_mut(out_nlev * n_inner)
            .enumerate()
            .try_for_each(|(o, p)| run_plane(o, p))
    } else {
        for (o, p) in out.chunks_exact_mut(out_nlev * n_inner).enumerate() {
            run_plane(o, p)?;
        }
        Ok(())
    }
}

struct CumsumScratch<P: FullposFloat> {
    nd: NdPressureScratch,
    p_row: Vec<P>,
    sum_tile: Vec<f64>,
    flags_tile: Vec<u8>,
    et_tile: Vec<f64>,
    eb_tile: Vec<f64>,
    w_buf: Vec<f64>,
}

impl<P: FullposFloat> CumsumScratch<P> {
    fn new(nlev: usize, has_nd_p: bool, is_half_nd: bool, strided_tile: usize) -> Self {
        let p_len = if has_nd_p {
            nlev + usize::from(is_half_nd)
        } else {
            0
        };
        Self {
            nd: NdPressureScratch::new(nlev),
            p_row: vec![P::from_f64(0.0); p_len * strided_tile],
            sum_tile: vec![0.0_f64; strided_tile],
            flags_tile: vec![0_u8; strided_tile],
            et_tile: vec![0.0_f64; strided_tile],
            eb_tile: vec![0.0_f64; strided_tile],
            w_buf: vec![0.0_f64; nlev],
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
    column_cumsum_strided_impl(
        values,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        config,
        DefaultThermo,
    )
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
    if constants.is_default() {
        column_cumsum_strided_impl(
            values,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            config,
            DefaultThermo,
        )
    } else {
        column_cumsum_strided_impl(
            values,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            config,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments, private_bounds)]
fn column_cumsum_strided_impl<T: ZeroAllocFloat, P: FullposFloat, C: ThermoConstSource>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
    thermo: C,
) -> Result<Vec<T>> {
    let rg = thermo.g();
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, values.len(), "column_cumsum")?;
    validate_bound_pair(p_top, p_bottom, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok(Vec::new());
    }

    let out_nlev = match config.level_location {
        LevelLocation::Full => nlev,
        LevelLocation::Half => nlev + 1,
    };
    let mut out = T::alloc_zeroed(ncol * out_nlev);
    let divide_by_g = config.divide_by_g;
    let skipna = config.skipna;
    let is_half_out = config.level_location == LevelLocation::Half;
    let has_bounds = !bound_is_none(p_top) || !bound_is_none(p_bottom);

    match coord {
        VerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridGeom::new(ak, bk, nlev, ps, ncol)?;
            let forward = is_forward_order(config.direction, hyb.reversed);
            let da = &hyb.da;
            let db = &hyb.db;

            if n_inner == 1 {
                let run_tile = |col_start: usize, out_chunk: &mut [T]| {
                    let tile_cols = out_chunk.len() / out_nlev;
                    for lj in 0..tile_cols {
                        let j = col_start + lj;
                        let ps_j = ps[j];
                        let col = &values[j * nlev..(j + 1) * nlev];
                        let dst = &mut out_chunk[lj * out_nlev..(lj + 1) * out_nlev];
                        let mut sum = 0.0_f64;
                        let mut flags = 0_u8;

                        if !has_bounds {
                            run_cumsum_col_1d_fn(
                                col,
                                dst,
                                forward,
                                is_half_out,
                                skipna,
                                divide_by_g,
                                rg,
                                &mut sum,
                                &mut flags,
                                |k| da[k] + db[k] * ps_j,
                            );
                        } else {
                            let (col_top, col_bot) = hyb.col_bounds(ps_j);
                            let Some((et, eb, _)) = resolve_col_bounds(
                                col_top, col_bot, p_top, p_bottom, None, false, j,
                            ) else {
                                dst.fill(T::from_f64(f64::NAN));
                                continue;
                            };
                            run_cumsum_col_1d_fn(
                                col,
                                dst,
                                forward,
                                is_half_out,
                                skipna,
                                divide_by_g,
                                rg,
                                &mut sum,
                                &mut flags,
                                |k| {
                                    let (lo, hi) = hyb.layer_bounds(k, ps_j);
                                    layer_overlap(lo, hi, et, eb)
                                },
                            );
                        }
                    }
                };

                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out.par_chunks_mut(vertical_tile * out_nlev)
                        .enumerate()
                        .for_each(|(t, chunk)| run_tile(t * vertical_tile, chunk));
                } else {
                    run_tile(0, &mut out);
                }
                return Ok(out);
            }

            // Strided n_inner > 1
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let plane_runner = |o: usize, out_plane: &mut [T]| {
                let n_tiles = n_inner.div_ceil(strided_tile);
                let run_subtile = |scratch: &mut CumsumScratch<P>,
                                   t_idx: usize,
                                   out_p: &mut [T]| {
                    let col_start = t_idx * strided_tile;
                    let tile_cols = (n_inner - col_start).min(strided_tile);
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
                        init_half_boundary_row(
                            &mut out_p
                                [k0 * n_inner + col_start..k0 * n_inner + col_start + tile_cols],
                            &scratch.flags_tile,
                            tile_cols,
                        );
                    }

                    let v_base = o * nlev * n_inner + col_start;
                    for_each_cumsum_k(nlev, forward, |k| {
                        let in_row =
                            &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
                        let out_k = if is_half_out {
                            write_half_step_index(forward, k)
                        } else {
                            k
                        };
                        let out_row = &mut out_p
                            [out_k * n_inner + col_start..out_k * n_inner + col_start + tile_cols];
                        if !has_bounds {
                            let da_k = da[k];
                            let db_k = db[k];
                            step_cumsum_row(
                                in_row,
                                out_row,
                                &mut scratch.sum_tile,
                                &mut scratch.flags_tile,
                                tile_cols,
                                skipna,
                                divide_by_g,
                                rg,
                                |lj| da_k + db_k * ps_row[lj],
                            );
                        } else {
                            let a0 = ak[k];
                            let b0 = bk[k];
                            let a1 = ak[k + 1];
                            let b1 = bk[k + 1];
                            step_cumsum_row(
                                in_row,
                                out_row,
                                &mut scratch.sum_tile,
                                &mut scratch.flags_tile,
                                tile_cols,
                                skipna,
                                divide_by_g,
                                rg,
                                |lj| {
                                    let ps_j = ps_row[lj];
                                    let p0 = a0 + b0 * ps_j;
                                    let p1 = a1 + b1 * ps_j;
                                    let (lo, hi) = if !hyb.reversed { (p0, p1) } else { (p1, p0) };
                                    layer_overlap(lo, hi, scratch.et_tile[lj], scratch.eb_tile[lj])
                                },
                            );
                        }
                    });
                };

                let mut scratch = CumsumScratch::<P>::new(nlev, false, false, strided_tile);
                for t_idx in 0..n_tiles {
                    run_subtile(&mut scratch, t_idx, out_plane);
                }
            };

            if should_parallelize(ncol * nlev) && n_outer > 1 {
                out.par_chunks_exact_mut(out_nlev * n_inner)
                    .enumerate()
                    .for_each(|(o, out_plane)| plane_runner(o, out_plane));
            } else if should_parallelize(ncol * nlev) {
                // Single outer plane (`n_outer == 1`): scatter-free tile parallelism via column-chunking per tile?
                // Since out_plane is `(out_nlev, n_inner)`, write into per-tile temporary or sequential-write!
                // Even better: allocate per-tile results in parallel and scatter once, OR run sequentially if small.
                // Wait: for n_inner large (e.g. F480 = 1.8M cols), parallelizing across tiles is huge!
                let n_tiles = n_inner.div_ceil(strided_tile);
                let tile_results: Vec<Vec<T>> = (0..n_tiles)
                    .into_par_iter()
                    .map_init(
                        || CumsumScratch::<P>::new(nlev, false, false, strided_tile),
                        |scratch, t_idx| {
                            let col_start = t_idx * strided_tile;
                            let tile_cols = (n_inner - col_start).min(strided_tile);
                            let mut tile_out = T::alloc_zeroed(out_nlev * tile_cols);
                            let ps_row = &ps[col_start..col_start + tile_cols];
                            scratch.sum_tile[..tile_cols].fill(0.0);
                            scratch.flags_tile[..tile_cols].fill(0);
                            if has_bounds {
                                for lj in 0..tile_cols {
                                    let j = col_start + lj;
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
                                init_half_boundary_row(
                                    &mut tile_out[k0 * tile_cols..(k0 + 1) * tile_cols],
                                    &scratch.flags_tile,
                                    tile_cols,
                                );
                            }
                            for_each_cumsum_k(nlev, forward, |k| {
                                let in_row = &values
                                    [k * n_inner + col_start..k * n_inner + col_start + tile_cols];
                                let out_k = if is_half_out {
                                    write_half_step_index(forward, k)
                                } else {
                                    k
                                };
                                let dst = &mut tile_out[out_k * tile_cols..(out_k + 1) * tile_cols];
                                step_cumsum_row(
                                    in_row,
                                    dst,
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
                                            layer_overlap(
                                                lo,
                                                hi,
                                                scratch.et_tile[lj],
                                                scratch.eb_tile[lj],
                                            )
                                        }
                                    },
                                );
                            });
                            tile_out
                        },
                    )
                    .collect();
                for (t_idx, tile_out) in tile_results.iter().enumerate() {
                    let col_start = t_idx * strided_tile;
                    let tile_cols = (n_inner - col_start).min(strided_tile);
                    for k in 0..out_nlev {
                        out[k * n_inner + col_start..k * n_inner + col_start + tile_cols]
                            .copy_from_slice(&tile_out[k * tile_cols..(k + 1) * tile_cols]);
                    }
                }
            } else {
                for (o, out_plane) in out.chunks_exact_mut(out_nlev * n_inner).enumerate() {
                    plane_runner(o, out_plane);
                }
            }
            Ok(out)
        }

        VerticalCoord::HalfPressures {
            p_half,
            is_1d: true,
            ps,
        }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: true,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }
            let p1d = Pressure1D::from_1d(
                FloatSlice::from_slice(p_half),
                is_full,
                nlev,
                p_top,
                p_bottom,
                ps.is_some(),
            )?;
            let forward = is_forward_order(config.direction, p1d.reversed);

            let fast_weights = if !has_bounds && ps.is_none() {
                Some(&p1d.dp[..])
            } else {
                p1d.eff_weights.as_deref()
            };

            if let Some(weights) = fast_weights {
                if p1d.scalar_bounds_nan {
                    out.fill(T::from_f64(f64::NAN));
                    return Ok(out);
                }
                if n_inner == 1 {
                    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
                        let tile_cols = out_chunk.len() / out_nlev;
                        for lj in 0..tile_cols {
                            let j = col_start + lj;
                            let col = &values[j * nlev..(j + 1) * nlev];
                            let dst = &mut out_chunk[lj * out_nlev..(lj + 1) * out_nlev];
                            let mut sum = 0.0_f64;
                            let mut flags = 0_u8;
                            run_cumsum_col_1d_fn(
                                col,
                                dst,
                                forward,
                                is_half_out,
                                skipna,
                                divide_by_g,
                                rg,
                                &mut sum,
                                &mut flags,
                                |k| weights[k],
                            );
                        }
                    };
                    if should_parallelize(ncol * nlev) {
                        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                        out.par_chunks_mut(vertical_tile * out_nlev)
                            .enumerate()
                            .for_each(|(t, c)| run_tile(t * vertical_tile, c));
                    } else {
                        run_tile(0, &mut out);
                    }
                    return Ok(out);
                }

                // Strided n_inner > 1 with 1D weights
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                let run_plane = |o: usize, out_plane: &mut [T]| -> Result<()> {
                    let n_tiles = n_inner.div_ceil(strided_tile);
                    let mut scratch = CumsumScratch::<P>::new(nlev, false, false, strided_tile);
                    let v_base = o * nlev * n_inner;
                    for t_idx in 0..n_tiles {
                        let col_start = t_idx * strided_tile;
                        let tile_cols = (n_inner - col_start).min(strided_tile);
                        scratch.sum_tile[..tile_cols].fill(0.0);
                        scratch.flags_tile[..tile_cols].fill(0);
                        if is_half_out {
                            let k0 = boundary_zero_index(forward, nlev);
                            out_plane
                                [k0 * n_inner + col_start..k0 * n_inner + col_start + tile_cols]
                                .fill(T::ZERO);
                        }
                        for_each_cumsum_k(nlev, forward, |k| {
                            let wk = weights[k];
                            let in_row = &values[v_base + k * n_inner + col_start
                                ..v_base + k * n_inner + col_start + tile_cols];
                            let out_k = if is_half_out {
                                write_half_step_index(forward, k)
                            } else {
                                k
                            };
                            let out_row = &mut out_plane[out_k * n_inner + col_start
                                ..out_k * n_inner + col_start + tile_cols];
                            step_cumsum_row(
                                in_row,
                                out_row,
                                &mut scratch.sum_tile,
                                &mut scratch.flags_tile,
                                tile_cols,
                                skipna,
                                divide_by_g,
                                rg,
                                |_| wk,
                            );
                        });
                    }
                    Ok(())
                };
                dispatch_cumsum_planes(
                    &mut out, out_nlev, n_inner, n_outer, ncol, nlev, run_plane,
                )?;
                return Ok(out);
            }

            // 1D pressures with per-column ps or per-column bounds
            if n_inner == 1 {
                let run_tile =
                    |scratch: &mut CumsumScratch<P>, col_start: usize, out_chunk: &mut [T]| {
                        let tile_cols = out_chunk.len() / out_nlev;
                        for lj in 0..tile_cols {
                            let j = col_start + lj;
                            let ps_j = ps.map(|s| s[j]);
                            let dst = &mut out_chunk[lj * out_nlev..(lj + 1) * out_nlev];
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
                                dst.fill(T::from_f64(f64::NAN));
                                continue;
                            }
                            let col = &values[j * nlev..(j + 1) * nlev];
                            let mut sum = 0.0_f64;
                            let mut flags = 0_u8;
                            run_cumsum_col_1d_fn(
                                col,
                                dst,
                                forward,
                                is_half_out,
                                skipna,
                                divide_by_g,
                                rg,
                                &mut sum,
                                &mut flags,
                                |k| scratch.w_buf[k],
                            );
                        }
                    };
                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out.par_chunks_mut(vertical_tile * out_nlev)
                        .enumerate()
                        .for_each_init(
                            || CumsumScratch::<P>::new(nlev, false, false, 0),
                            |sc, (t, c)| run_tile(sc, t * vertical_tile, c),
                        );
                } else {
                    let mut sc = CumsumScratch::<P>::new(nlev, false, false, 0);
                    run_tile(&mut sc, 0, &mut out);
                }
                return Ok(out);
            }

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let run_plane = |o: usize, out_plane: &mut [T]| -> Result<()> {
                let n_tiles = n_inner.div_ceil(strided_tile);
                let mut scratch = CumsumScratch::<P>::new(nlev, false, false, strided_tile);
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
                let v_base = o * nlev * n_inner;

                for t_idx in 0..n_tiles {
                    let col_start = t_idx * strided_tile;
                    let tile_cols = (n_inner - col_start).min(strided_tile);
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
                        init_half_boundary_row(
                            &mut out_plane
                                [k0 * n_inner + col_start..k0 * n_inner + col_start + tile_cols],
                            &scratch.flags_tile,
                            tile_cols,
                        );
                    }
                    for_each_cumsum_k(nlev, forward, |k| {
                        let lo = p1d.p_lo[k];
                        let hi = p1d.p_hi[k];
                        let in_row = &values[v_base + k * n_inner + col_start
                            ..v_base + k * n_inner + col_start + tile_cols];
                        let out_k = if is_half_out {
                            write_half_step_index(forward, k)
                        } else {
                            k
                        };
                        let out_row = &mut out_plane
                            [out_k * n_inner + col_start..out_k * n_inner + col_start + tile_cols];
                        step_cumsum_row(
                            in_row,
                            out_row,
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
                }
                Ok(())
            };
            dispatch_cumsum_planes(&mut out, out_nlev, n_inner, n_outer, ncol, nlev, run_plane)?;
            Ok(out)
        }

        VerticalCoord::HalfPressures {
            p_half,
            is_1d: false,
            ps,
        }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: false,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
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
                let run_tile = |scratch: &mut CumsumScratch<P>,
                                col_start: usize,
                                out_chunk: &mut [T]|
                 -> Result<()> {
                    let tile_cols = out_chunk.len() / out_nlev;
                    for lj in 0..tile_cols {
                        let j = col_start + lj;
                        let p_col = &p_half[j * p_nlev..(j + 1) * p_nlev];
                        let status = if is_full {
                            prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                        } else {
                            prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                        };
                        let dst = &mut out_chunk[lj * out_nlev..(lj + 1) * out_nlev];
                        let reversed = match status {
                            NdColStatus::AllMasked => {
                                dst.fill(T::from_f64(f64::NAN));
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
                            dst.fill(T::from_f64(f64::NAN));
                            continue;
                        }
                        let weights = if has_bounds || ps_j.is_some() {
                            &scratch.w_buf[..]
                        } else {
                            &scratch.nd.dp[..]
                        };
                        let col = &values[j * nlev..(j + 1) * nlev];
                        let forward = is_forward_order(config.direction, reversed);
                        let mut sum = 0.0_f64;
                        let mut flags = 0_u8;
                        run_cumsum_col_1d_fn(
                            col,
                            dst,
                            forward,
                            is_half_out,
                            skipna,
                            divide_by_g,
                            rg,
                            &mut sum,
                            &mut flags,
                            |k| weights[k],
                        );
                    }
                    Ok(())
                };
                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out.par_chunks_mut(vertical_tile * out_nlev)
                        .enumerate()
                        .try_for_each_init(
                            || CumsumScratch::<P>::new(nlev, false, false, 0),
                            |sc, (t, c)| run_tile(sc, t * vertical_tile, c),
                        )?;
                } else {
                    let mut sc = CumsumScratch::<P>::new(nlev, false, false, 0);
                    run_tile(&mut sc, 0, &mut out)?;
                }
                return Ok(out);
            }

            // Strided n_inner > 1 with N-D pressures
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let run_plane = |o: usize, out_plane: &mut [T]| -> Result<()> {
                let n_tiles = n_inner.div_ceil(strided_tile);
                let mut scratch = CumsumScratch::<P>::new(nlev, true, !is_full, strided_tile);
                let v_base = o * nlev * n_inner;
                for t_idx in 0..n_tiles {
                    let col_start = t_idx * strided_tile;
                    let tile_cols = (n_inner - col_start).min(strided_tile);
                    let p_base = o * p_nlev * n_inner + col_start;
                    for k in 0..p_nlev {
                        let row = &p_half[p_base + k * n_inner..p_base + k * n_inner + tile_cols];
                        for lj in 0..tile_cols {
                            scratch.p_row[lj * p_nlev + k] = row[lj];
                        }
                    }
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
                                for k in 0..out_nlev {
                                    out_plane[k * n_inner + col_start + lj] = T::from_f64(f64::NAN);
                                }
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
                            for k in 0..out_nlev {
                                out_plane[k * n_inner + col_start + lj] = T::from_f64(f64::NAN);
                            }
                            continue;
                        }
                        let weights = if has_bounds || ps_j.is_some() {
                            &scratch.w_buf[..]
                        } else {
                            &scratch.nd.dp[..]
                        };
                        let forward = is_forward_order(config.direction, reversed);
                        let mut sum = 0.0_f64;
                        let mut flags = 0_u8;
                        if is_half_out {
                            let k0 = boundary_zero_index(forward, nlev);
                            out_plane[k0 * n_inner + col_start + lj] = T::ZERO;
                        }
                        for_each_cumsum_k(nlev, forward, |k| {
                            let v = values[v_base + k * n_inner + col_start + lj].to_f64();
                            let val = step_cumsum_state(
                                v,
                                weights[k],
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
                            out_plane[out_k * n_inner + col_start + lj] = T::from_f64(val);
                        });
                    }
                }
                Ok(())
            };
            dispatch_cumsum_planes(&mut out, out_nlev, n_inner, n_outer, ncol, nlev, run_plane)?;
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

    /// Estimate pre-flight memory footprint [bytes] for a chunk of `chunk_levels`.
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
        let threads = rayon::current_num_threads().max(1) as u64;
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
    fn resolve_chunk_bounds(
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
            let ke = k_stop.unwrap_or(ks + chunk_levels);
            if ks != expected_start || ke != ks + chunk_levels || ke > self.nlev {
                return Err(FullposError::InvalidArgument(format!(
                    "expected contiguous forward chunk [{expected_start}, {}), got [{ks}, {ke}) (chunk_levels={chunk_levels}, nlev={})",
                    expected_start + chunk_levels,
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
            if ke != expected_stop
                || ke.saturating_sub(ks) != chunk_levels
                || ks + chunk_levels != ke
            {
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

        let step_weight = |col_j: usize, k_global: usize| -> f64 {
            match &self.coord {
                StreamingCumsumCoord::Hybrid { geom, ps } => {
                    let ps_j = ps[col_j];
                    if !has_bounds {
                        geom.da[k_global] + geom.db[k_global] * ps_j
                    } else {
                        let (col_top, col_bot) = geom.col_bounds(ps_j);
                        let Some((et, eb, _)) = resolve_col_bounds(
                            col_top, col_bot, pt_spec, pb_spec, None, false, col_j,
                        ) else {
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
                            pt_spec,
                            pb_spec,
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
                        |local_k| step_weight(j, ks + local_k),
                    );
                }
            };
            if should_parallelize(self.ncol * chunk_levels) {
                let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                self.running_sum
                    .par_chunks_mut(vertical_tile)
                    .zip(self.flags.par_chunks_mut(vertical_tile))
                    .zip(out.par_chunks_mut(vertical_tile * out_chunk_nlev))
                    .enumerate()
                    .for_each(|(t, ((s, f), o))| run_tile(t * vertical_tile, s, f, o));
            } else {
                run_tile(0, &mut self.running_sum, &mut self.flags, &mut out);
            }
        } else {
            let plane_runner =
                |o: usize, sum_plane: &mut [f64], flag_plane: &mut [u8], out_plane: &mut [T]| {
                    let v_base = o * chunk_levels * n_inner;
                    if include_boundary {
                        let k0 = if forward { 0 } else { out_chunk_nlev - 1 };
                        init_half_boundary_row(
                            &mut out_plane[k0 * n_inner..(k0 + 1) * n_inner],
                            flag_plane,
                            n_inner,
                        );
                    }
                    for_each_cumsum_k(chunk_levels, forward, |local_k| {
                        let k_global = ks + local_k;
                        let in_row = &values_chunk
                            [v_base + local_k * n_inner..v_base + (local_k + 1) * n_inner];
                        let out_k = if include_boundary {
                            write_half_step_index(forward, local_k)
                        } else {
                            local_k
                        };
                        let out_row = &mut out_plane[out_k * n_inner..(out_k + 1) * n_inner];
                        step_cumsum_row(
                            in_row,
                            out_row,
                            sum_plane,
                            flag_plane,
                            n_inner,
                            skipna,
                            divide_by_g,
                            rg,
                            |lj| step_weight(o * n_inner + lj, k_global),
                        );
                    });
                };
            if should_parallelize(self.ncol * chunk_levels) && n_outer > 1 {
                self.running_sum
                    .par_chunks_exact_mut(n_inner)
                    .zip(self.flags.par_chunks_exact_mut(n_inner))
                    .zip(out.par_chunks_exact_mut(out_chunk_nlev * n_inner))
                    .enumerate()
                    .for_each(|(o, ((s, f), out_p))| plane_runner(o, s, f, out_p));
            } else {
                for (o, ((s, f), out_p)) in self
                    .running_sum
                    .chunks_exact_mut(n_inner)
                    .zip(self.flags.chunks_exact_mut(n_inner))
                    .zip(out.chunks_exact_mut(out_chunk_nlev * n_inner))
                    .enumerate()
                {
                    plane_runner(o, s, f, out_p);
                }
            }
        }

        let _ = ke;
        self.steps_done += chunk_levels;
        Ok(out)
    }

    /// Return the finalized 2D cumulative column total (`ncol`, matching `column_integral`).
    pub fn finalize<T: ZeroAllocFloat>(&self) -> Vec<T> {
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
        out
    }

    /// Return finalized 2D `f64` cumulative column total, optionally consuming `running_sum` in-place.
    ///
    /// When `consume = true`, moves `running_sum` out via `std::mem::take` (zero-copy) and marks
    /// the state consumed until `reset()` is called.
    pub fn finalize_f64_with_consume(&mut self, consume: bool) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return Ok(self.finalize::<f64>());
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
        let out = self.finalize::<T>();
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
        ensure_not_consumed(self.consumed)?;
        Ok(StreamingColumnCumsumState::finalize::<f64>(self))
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
                        assert!(state.finalize::<f64>().is_empty());
                    }
                }
            }
        }
    }
}

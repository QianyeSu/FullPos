//! Execution capabilities and cache-tiled pointwise evaluation for `fullpos-physics`.

use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::{active_rayon_threads, FullposError, FullposFloat, Result};
use rayon::prelude::*;

/// Capability metadata exposed for runtime diagnostics and Python bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicsCapabilities {
    /// Crate name (`"fullpos-physics"`).
    pub crate_name: &'static str,
    /// Target ECMWF OpenIFS cycle (`"CY50R1"`).
    pub openifs_cycle: &'static str,
    /// Whether the physics engine is enabled.
    pub enabled: bool,
    /// Supported floating-point precisions.
    pub precisions: &'static [&'static str],
    /// Implemented physics submodules.
    pub modules: &'static [&'static str],
}

const PHYSICS_PRECISIONS: [&str; 2] = ["float32", "float64"];

const PHYSICS_MODULES: [&str; 17] = [
    "moist_thermo",
    "surface_layer",
    "pbl",
    "clouds_fog",
    "aerosol",
    "convection",
    "gravity_wave",
    "eddy_diffusivity",
    "radiation_microphysics",
    "surface_blending",
    "supersat",
    "land_surface",
    "aerosol_deposition",
    "cloud_optics",
    "mcica",
    "meteofrance_diag",
    "turbulence_edr",
];

/// Return static capability metadata for `fullpos-physics`.
#[inline]
pub fn capabilities() -> PhysicsCapabilities {
    PhysicsCapabilities {
        crate_name: "fullpos-physics",
        openifs_cycle: "CY50R1",
        enabled: true,
        precisions: &PHYSICS_PRECISIONS,
        modules: &PHYSICS_MODULES,
    }
}

#[inline]
fn eval_tile<T: FullposFloat, F: Fn(usize) -> f64>(tile_idx: usize, tile: &mut [T], f: &F) {
    let base = tile_idx * STREAM_TILE_COLS;
    for (offset, dst) in tile.iter_mut().enumerate() {
        *dst = T::from_f64(f(base + offset));
    }
}

/// Adaptive column-tile plan returning `(use_parallel, tile_cols)` for `ncol` columns
/// and `work_items` scalar operations, capping `tile_cols` in `[32, STREAM_TILE_COLS]`
/// and falling back to single-thread execution when only one tile covers `ncol`.
#[inline]
pub(crate) fn adaptive_tile_plan(ncol: usize, work_items: usize) -> (bool, usize) {
    if should_parallelize(work_items) {
        let n_threads = active_rayon_threads().max(1);
        let tile_cols = if ncol >= STREAM_TILE_COLS.saturating_mul(n_threads.saturating_mul(2)) {
            STREAM_TILE_COLS
        } else {
            ncol.checked_div(n_threads.saturating_mul(4))
                .unwrap_or(STREAM_TILE_COLS)
                .clamp(32, STREAM_TILE_COLS)
        };
        if ncol.div_ceil(tile_cols) > 1 {
            return (true, tile_cols);
        }
    }
    (false, STREAM_TILE_COLS)
}

#[inline(never)]
fn run_indices_par(n: usize, f: &(dyn Fn(usize) + Sync)) {
    (0..n).into_par_iter().for_each(f);
}

/// Dispatch a vector of disjoint tiles either in parallel via Rayon or sequentially,
/// erasing both the closure type and the tile tuple type at the Rayon boundary so
/// `rayon_core` is instantiated once instead of once per physics kernel signature.
#[inline(never)]
pub(crate) fn run_tiles<Tile: Send>(tiles: Vec<Tile>, par: bool, run: &(dyn Fn(Tile) + Sync)) {
    if !par || tiles.len() <= 1 {
        for tile in tiles {
            run(tile);
        }
        return;
    }
    let slots: Vec<std::sync::Mutex<Option<Tile>>> = tiles
        .into_iter()
        .map(|t| std::sync::Mutex::new(Some(t)))
        .collect();
    run_indices_par(slots.len(), &|i| {
        if let Some(slot) = slots.get(i) {
            let tile = match slot.lock() {
                Ok(mut guard) => guard.take(),
                Err(poisoned) => poisoned.into_inner().take(),
            };
            if let Some(t) = tile {
                run(t);
            }
        }
    });
}

/// Dispatch a vector of disjoint tiles with call-scoped per-worker scratch reuse via
/// [`fullpos_core::streaming::ScratchPool`], while erasing closure and tile types at the
/// Rayon boundary so `rayon_core` is instantiated once instead of once per kernel signature.
#[inline(never)]
pub(crate) fn run_tiles_with_scratch<Tile: Send, S: Send>(
    tiles: Vec<Tile>,
    par: bool,
    init: &(dyn Fn() -> S + Sync),
    run: &(dyn Fn(&mut S, Tile) + Sync),
) {
    if !par || tiles.len() <= 1 {
        let mut scratch = init();
        for tile in tiles {
            run(&mut scratch, tile);
        }
        return;
    }
    let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
    let slots: Vec<std::sync::Mutex<Option<Tile>>> = tiles
        .into_iter()
        .map(|t| std::sync::Mutex::new(Some(t)))
        .collect();
    run_indices_par(slots.len(), &|i| {
        if let Some(slot) = slots.get(i) {
            let tile = match slot.lock() {
                Ok(mut guard) => guard.take(),
                Err(poisoned) => poisoned.into_inner().take(),
            };
            if let Some(t) = tile {
                let mut scratch = scratch_pool.checkout(init);
                run(&mut scratch, t);
            }
        }
    });
}

#[inline(never)]
pub(crate) fn try_for_each_tile_index(
    n_tiles: usize,
    par: bool,
    f: &(dyn Fn(usize) -> Result<()> + Sync),
) -> Result<()> {
    if par {
        (0..n_tiles).into_par_iter().try_for_each(f)
    } else {
        (0..n_tiles).try_for_each(f)
    }
}

#[inline(never)]
fn eval_chunks_1d_dyn<T: Send>(
    out: &mut [T],
    work_items: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    if should_parallelize(work_items) {
        out.par_chunks_mut(STREAM_TILE_COLS)
            .enumerate()
            .for_each(|(tile_idx, tile)| f(tile_idx * STREAM_TILE_COLS, tile));
    } else {
        for (tile_idx, tile) in out.chunks_mut(STREAM_TILE_COLS).enumerate() {
            f(tile_idx * STREAM_TILE_COLS, tile);
        }
    }
}

/// Apply `f(start_col, tile_slice)` across `STREAM_TILE_COLS`-sized chunks of `out`,
/// parallelized via Rayon when `should_parallelize(work_items)` holds.
#[inline]
pub(crate) fn eval_chunks_1d<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    out: &mut [T],
    work_items: usize,
    f: F,
) {
    eval_chunks_1d_dyn(out, work_items, &f);
}

#[inline(never)]
fn try_eval_chunks_1d_dyn<T: Send>(
    out: &mut [T],
    work_items: usize,
    f: &(dyn Fn(usize, &mut [T]) -> Result<()> + Sync),
) -> Result<()> {
    if should_parallelize(work_items) {
        out.par_chunks_mut(STREAM_TILE_COLS)
            .enumerate()
            .try_for_each(|(tile_idx, tile)| f(tile_idx * STREAM_TILE_COLS, tile))
    } else {
        out.chunks_mut(STREAM_TILE_COLS)
            .enumerate()
            .try_for_each(|(tile_idx, tile)| f(tile_idx * STREAM_TILE_COLS, tile))
    }
}

/// Fallible variant of [`eval_chunks_1d`]: the first `Err` returned by `f` aborts the sweep.
#[inline]
pub(crate) fn try_eval_chunks_1d<T: Send, F: Fn(usize, &mut [T]) -> Result<()> + Sync>(
    out: &mut [T],
    work_items: usize,
    f: F,
) -> Result<()> {
    try_eval_chunks_1d_dyn(out, work_items, &f)
}

/// Evaluate `f(index)` across `0..n` in cache-resident `STREAM_TILE_COLS` tiles,
/// dispatching across Rayon when `should_parallelize(n)` is true and narrowing each
/// scalar output via [`FullposFloat::from_f64`].
pub fn eval_pointwise_tiled<T: FullposFloat, F: Fn(usize) -> f64 + Sync>(
    n: usize,
    f: F,
) -> Result<Vec<T>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![T::ZERO; n];
    eval_chunks_1d(&mut out, n, |start, tile| {
        eval_tile(start / STREAM_TILE_COLS, tile, &f);
    });
    Ok(out)
}

/// Physical vertical ordering convention for `(nlev, ncol)` top-down grids (`k = 0` at TOA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VerticalOrder {
    /// Pressure (`p`, `p_h`): finite levels must be non-decreasing with `k`.
    Pressure,
    /// Geopotential (`geom`, `geom_h`): finite levels must be non-increasing with `k`.
    Geopotential,
}

#[cold]
#[inline(never)]
fn top_down_order_err(
    caller: &str,
    level: usize,
    col: usize,
    field: &str,
    neighbor: &str,
    cur: f64,
    other: f64,
) -> FullposError {
    FullposError::InvalidArgument(format!(
        "{caller}: expected top-down vertical ordering (col {col} level {level} has {field}={cur}, incompatible with {neighbor} {field}={other})"
    ))
}

#[inline(always)]
fn is_ordered_sample(order: VerticalOrder, v: f64) -> bool {
    v.is_finite()
        && match order {
            VerticalOrder::Pressure => v > 0.0,
            VerticalOrder::Geopotential => true,
        }
}

#[inline(always)]
fn violates_top_down(order: VerticalOrder, cur: f64, prev_upper: f64) -> bool {
    match order {
        VerticalOrder::Pressure => cur < prev_upper,
        VerticalOrder::Geopotential => cur > prev_upper,
    }
}

#[inline]
pub(crate) fn validate_top_down_field<T: FullposFloat>(
    caller: &str,
    field: &str,
    slice: &[T],
    nlev: usize,
    ncol: usize,
    order: VerticalOrder,
) -> Result<()> {
    if nlev <= 1 || ncol == 0 {
        return Ok(());
    }
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let n_tiles = ncol.div_ceil(tile_cols);
    let check_tile = |tile_idx: usize| -> Result<()> {
        let start = tile_idx * tile_cols;
        let w = (ncol - start).min(tile_cols);
        let mut prev = [f64::NAN; STREAM_TILE_COLS];
        for k in 0..nlev {
            let row = &slice[k * ncol + start..k * ncol + start + w];
            for (lj, v) in row.iter().enumerate() {
                let cur = v.to_f64();
                if is_ordered_sample(order, cur) {
                    let upper = prev[lj];
                    if violates_top_down(order, cur, upper) {
                        return Err(top_down_order_err(
                            caller,
                            k,
                            start + lj,
                            field,
                            "upper level",
                            cur,
                            upper,
                        ));
                    }
                    prev[lj] = cur;
                }
            }
        }
        Ok(())
    };
    try_for_each_tile_index(n_tiles, par, &check_tile)
}

#[inline]
pub(crate) fn validate_top_down_fields<T: FullposFloat>(
    caller: &str,
    ncol: usize,
    fields: &[(&str, &[T], usize, VerticalOrder)],
) -> Result<()> {
    for &(field, slice, nlev, order) in fields {
        validate_top_down_field(caller, field, slice, nlev, ncol, order)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_bottom_up_chunk_field<T: FullposFloat>(
    caller: &str,
    field: &str,
    slice: &[T],
    k_start: usize,
    chunk_levels: usize,
    ncol: usize,
    last_finite: &[f64],
    order: VerticalOrder,
) -> Result<()> {
    if chunk_levels == 0 || ncol == 0 {
        return Ok(());
    }
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));
    let n_tiles = ncol.div_ceil(tile_cols);
    let check_tile = |tile_idx: usize| -> Result<()> {
        let start = tile_idx * tile_cols;
        let w = (ncol - start).min(tile_cols);
        let mut prev = [f64::NAN; STREAM_TILE_COLS];
        prev[..w].copy_from_slice(&last_finite[start..start + w]);
        for lk in (0..chunk_levels).rev() {
            let row = &slice[lk * ncol + start..lk * ncol + start + w];
            for (lj, v) in row.iter().enumerate() {
                let cur = v.to_f64();
                if is_ordered_sample(order, cur) {
                    let lower = prev[lj];
                    if lower.is_finite() && violates_top_down(order, lower, cur) {
                        return Err(top_down_order_err(
                            caller,
                            k_start + lk,
                            start + lj,
                            field,
                            "lower level",
                            cur,
                            lower,
                        ));
                    }
                    prev[lj] = cur;
                }
            }
        }
        Ok(())
    };
    try_for_each_tile_index(n_tiles, par, &check_tile)
}

pub(crate) fn update_last_finite_bottom_up<T: FullposFloat>(
    slice: &[T],
    chunk_levels: usize,
    ncol: usize,
    last_finite: &mut [f64],
    order: VerticalOrder,
) {
    if chunk_levels == 0 || ncol == 0 {
        return;
    }
    for (j, slot) in last_finite.iter_mut().enumerate().take(ncol) {
        for lk in 0..chunk_levels {
            let v = slice[lk * ncol + j].to_f64();
            if is_ordered_sample(order, v) {
                *slot = v;
                break;
            }
        }
    }
}

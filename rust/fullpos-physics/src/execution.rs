//! Execution capabilities and cache-tiled pointwise evaluation for `fullpos-physics`.

use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::{active_rayon_threads, FullposFloat, Result};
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

/// Apply `f(start_col, tile_slice)` across `STREAM_TILE_COLS`-sized chunks of `out`,
/// parallelized via Rayon when `should_parallelize(work_items)` holds.
#[inline]
pub(crate) fn eval_chunks_1d<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    out: &mut [T],
    work_items: usize,
    f: F,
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
    if should_parallelize(n) {
        out.par_chunks_mut(STREAM_TILE_COLS)
            .enumerate()
            .for_each(|(tile_idx, tile)| eval_tile(tile_idx, tile, &f));
    } else {
        for (tile_idx, tile) in out.chunks_mut(STREAM_TILE_COLS).enumerate() {
            eval_tile(tile_idx, tile, &f);
        }
    }
    Ok(out)
}

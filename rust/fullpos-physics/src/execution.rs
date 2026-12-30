//! Execution capabilities and cache-tiled pointwise evaluation for `fullpos-physics`.

use core::sync::atomic::{AtomicBool, Ordering};

use fullpos_core::streaming::{should_parallelize, StackScratchBuf, STREAM_TILE_COLS};
use fullpos_core::{active_rayon_threads, FloatSliceRef, FullposError, FullposFloat, Result};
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
#[inline(always)]
pub(crate) fn eval_chunks_1d<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    out: &mut [T],
    work_items: usize,
    f: F,
) {
    eval_chunks_1d_dyn(out, work_items, &f);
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

/// Fallible variant of [`eval_chunks_1d`]: the first `Err` returned by `f` aborts the sweep.
#[inline(always)]
pub(crate) fn try_eval_chunks_1d<T: Send, F: Fn(usize, &mut [T]) -> Result<()> + Sync>(
    out: &mut [T],
    work_items: usize,
    f: F,
) -> Result<()> {
    try_eval_chunks_1d_dyn(out, work_items, &f)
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
    eval_chunks_1d(&mut out, n, |base, tile| {
        for (offset, dst) in tile.iter_mut().enumerate() {
            *dst = T::from_f64(f(base + offset));
        }
    });
    Ok(out)
}

/// Physical vertical ordering convention for `(nlev, ncol)` top-down grids (`k = 0` at TOA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VerticalOrder {
    /// Pressure (`p`): finite strictly positive levels (`v > 0.0`) must be non-decreasing with `k`.
    Pressure,
    /// Half-level pressure (`p_h`, `p_half`, `paph`): finite non-negative levels (`v >= 0.0`) must be non-decreasing with `k`.
    HalfLevelPressure,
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
pub(crate) fn validate_top_down_field<T: FullposFloat>(
    caller: &str,
    field: &str,
    slice: &[T],
    nlev: usize,
    ncol: usize,
    order: VerticalOrder,
) -> Result<()> {
    validate_top_down_field_ref(caller, field, T::as_float_slice(slice), nlev, ncol, order)
}

pub(crate) fn validate_top_down_field_ref(
    caller: &str,
    field: &str,
    slice: FloatSliceRef<'_>,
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
        let mut row_scratch = StackScratchBuf::<STREAM_TILE_COLS>::new();
        match order {
            VerticalOrder::HalfLevelPressure => {
                let mut prev = [0.0_f64; STREAM_TILE_COLS];
                for k in 0..nlev {
                    let row = slice.read_slice_f64(k * ncol + start, w, &mut row_scratch);
                    for (lj, (&cur, slot)) in row.iter().zip(prev[..w].iter_mut()).enumerate() {
                        if cur >= *slot && cur < f64::INFINITY {
                            *slot = cur;
                        } else if cur >= 0.0 && cur < f64::INFINITY {
                            return Err(top_down_order_err(
                                caller,
                                k,
                                start + lj,
                                field,
                                "upper level",
                                cur,
                                *slot,
                            ));
                        }
                    }
                }
            }
            VerticalOrder::Pressure => {
                let min_pos = f64::from_bits(1);
                let mut prev = [min_pos; STREAM_TILE_COLS];
                for k in 0..nlev {
                    let row = slice.read_slice_f64(k * ncol + start, w, &mut row_scratch);
                    for (lj, (&cur, slot)) in row.iter().zip(prev[..w].iter_mut()).enumerate() {
                        if cur >= *slot && cur < f64::INFINITY {
                            *slot = cur;
                        } else if cur > 0.0 && cur < f64::INFINITY {
                            return Err(top_down_order_err(
                                caller,
                                k,
                                start + lj,
                                field,
                                "upper level",
                                cur,
                                *slot,
                            ));
                        }
                    }
                }
            }
            VerticalOrder::Geopotential => {
                let mut prev = [f64::MAX; STREAM_TILE_COLS];
                for k in 0..nlev {
                    let row = slice.read_slice_f64(k * ncol + start, w, &mut row_scratch);
                    for (lj, (&cur, slot)) in row.iter().zip(prev[..w].iter_mut()).enumerate() {
                        if cur <= *slot && cur > f64::NEG_INFINITY {
                            *slot = cur;
                        } else if cur.is_finite() {
                            return Err(top_down_order_err(
                                caller,
                                k,
                                start + lj,
                                field,
                                "upper level",
                                cur,
                                *slot,
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    };
    if par {
        (0..n_tiles).into_par_iter().try_for_each(check_tile)
    } else {
        (0..n_tiles).try_for_each(check_tile)
    }
}

#[inline(always)]
pub(crate) fn validate_top_down_fields<T: FullposFloat>(
    caller: &str,
    ncol: usize,
    fields: &[(&str, &[T], usize, VerticalOrder)],
) -> Result<()> {
    for &(field, slice, nlev, order) in fields {
        validate_top_down_field_ref(caller, field, T::as_float_slice(slice), nlev, ncol, order)?;
    }
    Ok(())
}

/// Per-field slice and bottom-up exit-row state for fused chunk ordering checks.
pub(crate) struct BottomUpOrderField<'a> {
    pub(crate) name: &'static str,
    pub(crate) slice: FloatSliceRef<'a>,
    pub(crate) last_finite: &'a mut [f64],
    pub(crate) order: VerticalOrder,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn check_bottom_up_tile(
    caller: &str,
    field: &str,
    slice: FloatSliceRef<'_>,
    k_start: usize,
    chunk_levels: usize,
    ncol: usize,
    start: usize,
    prev: &mut [f64],
    order: VerticalOrder,
    has_invalid_geom: &AtomicBool,
    has_invalid_p: &AtomicBool,
    has_invalid_half_p: &AtomicBool,
) -> Result<()> {
    let w = prev.len();
    let mut tile_invalid = false;
    let mut row_scratch = StackScratchBuf::<STREAM_TILE_COLS>::new();
    match order {
        VerticalOrder::Geopotential => {
            for slot in prev.iter_mut() {
                if !slot.is_finite() {
                    *slot = f64::MIN;
                }
            }
            for lk in (0..chunk_levels).rev() {
                let row = slice.read_slice_f64(lk * ncol + start, w, &mut row_scratch);
                for (lj, (&cur, slot)) in row.iter().zip(prev.iter_mut()).enumerate() {
                    if cur >= *slot && cur < f64::INFINITY {
                        *slot = cur;
                    } else if cur.is_finite() {
                        return Err(top_down_order_err(
                            caller,
                            k_start + lk,
                            start + lj,
                            field,
                            "lower level",
                            cur,
                            *slot,
                        ));
                    } else {
                        tile_invalid = true;
                    }
                }
            }
            if tile_invalid {
                has_invalid_geom.store(true, Ordering::Relaxed);
            }
        }
        VerticalOrder::Pressure => {
            for slot in prev.iter_mut() {
                if !(*slot > 0.0 && *slot < f64::INFINITY) {
                    *slot = f64::MAX;
                }
            }
            for lk in (0..chunk_levels).rev() {
                let row = slice.read_slice_f64(lk * ncol + start, w, &mut row_scratch);
                for (lj, (&cur, slot)) in row.iter().zip(prev.iter_mut()).enumerate() {
                    if cur > 0.0 && cur <= *slot {
                        *slot = cur;
                    } else if cur > 0.0 && cur < f64::INFINITY {
                        return Err(top_down_order_err(
                            caller,
                            k_start + lk,
                            start + lj,
                            field,
                            "lower level",
                            cur,
                            *slot,
                        ));
                    } else {
                        tile_invalid = true;
                    }
                }
            }
            if tile_invalid {
                has_invalid_p.store(true, Ordering::Relaxed);
            }
        }
        VerticalOrder::HalfLevelPressure => {
            for slot in prev.iter_mut() {
                if !(*slot >= 0.0 && *slot < f64::INFINITY) {
                    *slot = f64::MAX;
                }
            }
            for lk in (0..chunk_levels).rev() {
                let row = slice.read_slice_f64(lk * ncol + start, w, &mut row_scratch);
                for (lj, (&cur, slot)) in row.iter().zip(prev.iter_mut()).enumerate() {
                    if cur >= 0.0 && cur <= *slot {
                        *slot = cur;
                    } else if cur >= 0.0 && cur < f64::INFINITY {
                        return Err(top_down_order_err(
                            caller,
                            k_start + lk,
                            start + lj,
                            field,
                            "lower level",
                            cur,
                            *slot,
                        ));
                    } else {
                        tile_invalid = true;
                    }
                }
            }
            if tile_invalid {
                has_invalid_half_p.store(true, Ordering::Relaxed);
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn commit_bottom_up_tile(
    chunk_levels: usize,
    ncol: usize,
    start: usize,
    slice: FloatSliceRef<'_>,
    dst: &mut [f64],
    order: VerticalOrder,
    has_invalid: bool,
) {
    let w = dst.len();
    if !has_invalid {
        slice.copy_range_to_f64(start, dst);
        return;
    }
    let mut row_scratch = StackScratchBuf::<STREAM_TILE_COLS>::new();
    let exit_row = slice.read_slice_f64(start, w, &mut row_scratch);
    match order {
        VerticalOrder::Geopotential => {
            for (lj, (slot, &f)) in dst.iter_mut().zip(exit_row).enumerate() {
                if f.is_finite() {
                    *slot = f;
                } else {
                    for lk in 1..chunk_levels {
                        let cur = slice.get_f64(lk * ncol + start + lj);
                        if cur.is_finite() {
                            *slot = cur;
                            break;
                        }
                    }
                }
            }
        }
        VerticalOrder::Pressure => {
            for (lj, (slot, &f)) in dst.iter_mut().zip(exit_row).enumerate() {
                if f > 0.0 && f.is_finite() {
                    *slot = f;
                } else {
                    for lk in 1..chunk_levels {
                        let cur = slice.get_f64(lk * ncol + start + lj);
                        if cur > 0.0 && cur.is_finite() {
                            *slot = cur;
                            break;
                        }
                    }
                }
            }
        }
        VerticalOrder::HalfLevelPressure => {
            for (lj, (slot, &f)) in dst.iter_mut().zip(exit_row).enumerate() {
                if f >= 0.0 && f.is_finite() {
                    *slot = f;
                } else {
                    for lk in 1..chunk_levels {
                        let cur = slice.get_f64(lk * ncol + start + lj);
                        if cur >= 0.0 && cur.is_finite() {
                            *slot = cur;
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Fused parallel tiled bottom-up vertical ordering validation and exit-row commit.
///
/// Validates all provided fields in a single tiled sweep (leaving every `last_finite`
/// buffer completely unmutated on error), then commits exit-row samples in parallel
/// pairs via [`adaptive_tile_plan`] and `par_chunks_mut`.
///
/// Returns `Ok(has_invalid_pressure)` where `has_invalid_pressure` is `true` iff any
/// [`VerticalOrder::Pressure`] field in `fields` contained a non-finite or non-positive value,
/// or any [`VerticalOrder::HalfLevelPressure`] field contained a non-finite or negative value.
pub(crate) fn validate_and_update_bottom_up_chunks(
    caller: &str,
    k_start: usize,
    chunk_levels: usize,
    ncol: usize,
    fields: &mut [BottomUpOrderField<'_>],
) -> Result<bool> {
    if chunk_levels == 0 || ncol == 0 || fields.is_empty() {
        return Ok(false);
    }
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));
    let n_tiles = ncol.div_ceil(tile_cols);
    let has_invalid_geom = AtomicBool::new(false);
    let has_invalid_p = AtomicBool::new(false);
    let has_invalid_half_p = AtomicBool::new(false);

    {
        let ro_fields: &[BottomUpOrderField<'_>] = fields;
        let check_tile = |tile_idx: usize| -> Result<()> {
            let start = tile_idx * tile_cols;
            let w = (ncol - start).min(tile_cols);
            let mut prev = [f64::NAN; STREAM_TILE_COLS];
            for f in ro_fields {
                prev[..w].copy_from_slice(&f.last_finite[start..start + w]);
                check_bottom_up_tile(
                    caller,
                    f.name,
                    f.slice,
                    k_start,
                    chunk_levels,
                    ncol,
                    start,
                    &mut prev[..w],
                    f.order,
                    &has_invalid_geom,
                    &has_invalid_p,
                    &has_invalid_half_p,
                )?;
            }
            Ok(())
        };
        if par {
            (0..n_tiles).into_par_iter().try_for_each(check_tile)?;
        } else {
            (0..n_tiles).try_for_each(check_tile)?;
        }
    }

    let invalid_geom = has_invalid_geom.load(Ordering::Relaxed);
    let invalid_p = has_invalid_p.load(Ordering::Relaxed);
    let invalid_half_p = has_invalid_half_p.load(Ordering::Relaxed);

    let mut pairs = fields.chunks_exact_mut(2);
    for pair in pairs.by_ref() {
        if let [f0, f1] = pair {
            let s0 = f0.slice;
            let o0 = f0.order;
            let inv0 = match o0 {
                VerticalOrder::Geopotential => invalid_geom,
                VerticalOrder::Pressure => invalid_p,
                VerticalOrder::HalfLevelPressure => invalid_half_p,
            };
            let s1 = f1.slice;
            let o1 = f1.order;
            let inv1 = match o1 {
                VerticalOrder::Geopotential => invalid_geom,
                VerticalOrder::Pressure => invalid_p,
                VerticalOrder::HalfLevelPressure => invalid_half_p,
            };
            let commit_pair = |(tile_idx, (d0, d1)): (usize, (&mut [f64], &mut [f64]))| {
                let start = tile_idx * tile_cols;
                commit_bottom_up_tile(chunk_levels, ncol, start, s0, d0, o0, inv0);
                commit_bottom_up_tile(chunk_levels, ncol, start, s1, d1, o1, inv1);
            };
            if par {
                f0.last_finite[..ncol]
                    .par_chunks_mut(tile_cols)
                    .zip(f1.last_finite[..ncol].par_chunks_mut(tile_cols))
                    .enumerate()
                    .for_each(commit_pair);
            } else {
                f0.last_finite[..ncol]
                    .chunks_mut(tile_cols)
                    .zip(f1.last_finite[..ncol].chunks_mut(tile_cols))
                    .enumerate()
                    .for_each(commit_pair);
            }
        }
    }
    if let [rem] = pairs.into_remainder() {
        let s0 = rem.slice;
        let o0 = rem.order;
        let inv0 = match o0 {
            VerticalOrder::Geopotential => invalid_geom,
            VerticalOrder::Pressure => invalid_p,
            VerticalOrder::HalfLevelPressure => invalid_half_p,
        };
        let commit_one = |(tile_idx, d0): (usize, &mut [f64])| {
            commit_bottom_up_tile(chunk_levels, ncol, tile_idx * tile_cols, s0, d0, o0, inv0);
        };
        if par {
            rem.last_finite[..ncol]
                .par_chunks_mut(tile_cols)
                .enumerate()
                .for_each(commit_one);
        } else {
            rem.last_finite[..ncol]
                .chunks_mut(tile_cols)
                .enumerate()
                .for_each(commit_one);
        }
    }
    Ok(invalid_p || invalid_half_p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_bottom_up_chunk_validation_parallel_commit_and_error_atomicity() {
        let ncol = 4096usize;
        let chunk_levels = 4usize;
        let n = chunk_levels * ncol;
        let mut geom = vec![0.0_f64; n];
        let mut p = vec![0.0_f64; n];
        for lk in 0..chunk_levels {
            let g_val = 40_000.0 - (lk as f64) * 5_000.0;
            let p_val = 60_000.0 + (lk as f64) * 10_000.0;
            for j in 0..ncol {
                geom[lk * ncol + j] = g_val + (j % 7) as f64;
                p[lk * ncol + j] = p_val + (j % 5) as f64;
            }
        }
        // First verify clean chunk returns Ok(false) and updates via branchless exit-row copy.
        let mut clean_g = vec![10_000.0_f64; ncol];
        let mut clean_p = vec![105_000.0_f64; ncol];
        let has_inv_clean = validate_and_update_bottom_up_chunks(
            "fused_test",
            4,
            chunk_levels,
            ncol,
            &mut [
                BottomUpOrderField {
                    name: "geom",
                    slice: FloatSliceRef::F64(&geom),
                    last_finite: &mut clean_g,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: FloatSliceRef::F64(&p),
                    last_finite: &mut clean_p,
                    order: VerticalOrder::Pressure,
                },
            ],
        )
        .unwrap();
        assert!(!has_inv_clean);
        assert_eq!(clean_g[0], geom[0]);
        assert_eq!(clean_p[ncol - 1], p[ncol - 1]);

        // Inject nonpositive exit-row pressure & NaN exit-row geopotential on specific columns,
        // plus an all-masked column that must retain its prior chunk state.
        p[13] = 0.0;
        p[137] = -25.0;
        geom[77] = f64::NAN;
        for lk in 0..chunk_levels {
            p[lk * ncol + 511] = -1.0;
            geom[lk * ncol + 511] = f64::NAN;
        }

        let mut last_g = vec![10_000.0_f64; ncol];
        let mut last_p = vec![105_000.0_f64; ncol];
        last_p[3] = 0.0; // nonpositive seed must be ignored by ordering check

        let has_inv_dirty = validate_and_update_bottom_up_chunks(
            "fused_test",
            4,
            chunk_levels,
            ncol,
            &mut [
                BottomUpOrderField {
                    name: "geom",
                    slice: FloatSliceRef::F64(&geom),
                    last_finite: &mut last_g,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: FloatSliceRef::F64(&p),
                    last_finite: &mut last_p,
                    order: VerticalOrder::Pressure,
                },
            ],
        )
        .unwrap();
        assert!(has_inv_dirty);

        assert_eq!(last_p[13], p[ncol + 13]);
        assert_eq!(last_p[137], p[ncol + 137]);
        assert_eq!(last_g[77], geom[ncol + 77]);
        assert_eq!(last_p[511], 105_000.0);
        assert_eq!(last_g[511], 10_000.0);
        assert_eq!(last_p[3], p[3]);
        assert_eq!(last_g[0], geom[0]);
        assert_eq!(last_p[ncol - 1], p[ncol - 1]);

        // Error atomicity: valid geom + failing pressure in a late tile must leave both states untouched.
        let snapshot_g = last_g.clone();
        let snapshot_p = last_p.clone();
        let mut p_bad = p.clone();
        p_bad[ncol - 5] = 120_000.0; // upper pressure > lower level pressure
        let err = validate_and_update_bottom_up_chunks(
            "fused_test",
            0,
            chunk_levels,
            ncol,
            &mut [
                BottomUpOrderField {
                    name: "geom",
                    slice: FloatSliceRef::F64(&geom),
                    last_finite: &mut last_g,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: FloatSliceRef::F64(&p_bad),
                    last_finite: &mut last_p,
                    order: VerticalOrder::Pressure,
                },
            ],
        );
        assert!(matches!(err, Err(FullposError::InvalidArgument(_))));
        assert_eq!(last_g, snapshot_g);
        assert_eq!(last_p, snapshot_p);
    }

    #[test]
    fn half_level_pressure_ordering_accepts_zero_toa_and_rejects_interior_zero() {
        // Valid top-down hybrid half-level pressure starting at 0.0 Pa at model top.
        let valid_ph = [0.0_f64, 10_000.0, 50_000.0, 100_000.0];
        assert!(validate_top_down_field(
            "half_p_test",
            "p_half",
            &valid_ph,
            4,
            1,
            VerticalOrder::HalfLevelPressure,
        )
        .is_ok());

        // Interior 0.0 Pa breaks top-down monotonicity and must fail.
        let interior_zero = [10_000.0_f64, 90_000.0, 0.0, 95_000.0];
        assert!(matches!(
            validate_top_down_field(
                "half_p_test",
                "p_half",
                &interior_zero,
                4,
                1,
                VerticalOrder::HalfLevelPressure,
            ),
            Err(FullposError::InvalidArgument(_))
        ));

        // Bottom-up 1-level streaming chunks: 0.0 Pa is committed across chunk seams,
        // so an upper chunk with 10_000.0 Pa above 0.0 Pa fails atomically.
        let mut last_ph = vec![100_000.0_f64];
        let inv1 = validate_and_update_bottom_up_chunks(
            "half_p_test",
            2,
            1,
            1,
            &mut [BottomUpOrderField {
                name: "p_half_top",
                slice: FloatSliceRef::F64(&[50_000.0_f64]),
                last_finite: &mut last_ph,
                order: VerticalOrder::HalfLevelPressure,
            }],
        )
        .unwrap();
        assert!(!inv1);
        assert_eq!(last_ph[0], 50_000.0);

        let inv2 = validate_and_update_bottom_up_chunks(
            "half_p_test",
            1,
            1,
            1,
            &mut [BottomUpOrderField {
                name: "p_half_top",
                slice: FloatSliceRef::F64(&[0.0_f64]),
                last_finite: &mut last_ph,
                order: VerticalOrder::HalfLevelPressure,
            }],
        )
        .unwrap();
        assert!(!inv2);
        assert_eq!(last_ph[0], 0.0);

        let err = validate_and_update_bottom_up_chunks(
            "half_p_test",
            0,
            1,
            1,
            &mut [BottomUpOrderField {
                name: "p_half_top",
                slice: FloatSliceRef::F64(&[10_000.0_f64]),
                last_finite: &mut last_ph,
                order: VerticalOrder::HalfLevelPressure,
            }],
        );
        assert!(matches!(err, Err(FullposError::InvalidArgument(_))));
        assert_eq!(last_ph[0], 0.0);

        // Valid 0.0 Pa at TOA (k = 0) succeeds and returns false (clean fast path).
        let mut last_valid = vec![100_000.0_f64];
        let inv_valid = validate_and_update_bottom_up_chunks(
            "half_p_test",
            0,
            3,
            1,
            &mut [BottomUpOrderField {
                name: "p_half_top",
                slice: FloatSliceRef::F64(&[0.0_f64, 10_000.0, 50_000.0]),
                last_finite: &mut last_valid,
                order: VerticalOrder::HalfLevelPressure,
            }],
        )
        .unwrap();
        assert!(!inv_valid);
        assert_eq!(last_valid[0], 0.0);

        // Negative half-level pressure flags invalid and retains lower valid exit value.
        let mut last_neg = vec![100_000.0_f64];
        let inv_neg = validate_and_update_bottom_up_chunks(
            "half_p_test",
            0,
            2,
            1,
            &mut [BottomUpOrderField {
                name: "p_half_top",
                slice: FloatSliceRef::F64(&[-500.0_f64, 50_000.0]),
                last_finite: &mut last_neg,
                order: VerticalOrder::HalfLevelPressure,
            }],
        )
        .unwrap();
        assert!(inv_neg);
        assert_eq!(last_neg[0], 50_000.0);
    }
}

//! Execution capabilities and cache-tiled pointwise evaluation for `fullpos-physics`.

use core::sync::atomic::{AtomicBool, Ordering};

use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_2, should_parallelize, try_par_chunks_mut,
    try_par_for_each_range, STREAM_TILE_COLS,
};
use fullpos_core::{active_rayon_threads, FullposError, FullposFloat, Result};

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
    par_chunks_mut(out, STREAM_TILE_COLS, should_parallelize(work_items), f);
}

/// Fallible variant of [`eval_chunks_1d`]: the first `Err` returned by `f` aborts the sweep.
#[inline]
pub(crate) fn try_eval_chunks_1d<T: Send, F: Fn(usize, &mut [T]) -> Result<()> + Sync>(
    out: &mut [T],
    work_items: usize,
    f: F,
) -> Result<()> {
    try_par_chunks_mut(out, STREAM_TILE_COLS, should_parallelize(work_items), f)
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
    par_chunks_mut(
        &mut out,
        STREAM_TILE_COLS,
        should_parallelize(n),
        |start, tile| {
            eval_tile(start / STREAM_TILE_COLS, tile, &f);
        },
    );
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

/// Per-field slice descriptor for fused per-tile top-down vertical ordering checks.
#[derive(Clone, Copy)]
pub(crate) struct TopDownOrderField<'a, T> {
    pub(crate) name: &'static str,
    pub(crate) slice: &'a [T],
    pub(crate) nlev: usize,
    pub(crate) order: VerticalOrder,
}

#[inline]
fn check_top_down_field_tile<T: FullposFloat>(
    caller: &str,
    ncol: usize,
    start: usize,
    width: usize,
    field: &TopDownOrderField<'_, T>,
) -> Result<()> {
    let nlev = field.nlev;
    if nlev <= 1 || width == 0 {
        return Ok(());
    }
    let slice = field.slice;
    let name = field.name;
    match field.order {
        VerticalOrder::HalfLevelPressure => {
            let mut prev = [0.0_f64; STREAM_TILE_COLS];
            for k in 0..nlev {
                let row = &slice[k * ncol + start..k * ncol + start + width];
                for (lj, (v, slot)) in row.iter().zip(prev[..width].iter_mut()).enumerate() {
                    let cur = v.to_f64();
                    if cur >= *slot && cur < f64::INFINITY {
                        *slot = cur;
                    } else if cur >= 0.0 && cur < f64::INFINITY {
                        return Err(top_down_order_err(
                            caller,
                            k,
                            start + lj,
                            name,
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
                let row = &slice[k * ncol + start..k * ncol + start + width];
                for (lj, (v, slot)) in row.iter().zip(prev[..width].iter_mut()).enumerate() {
                    let cur = v.to_f64();
                    if cur >= *slot && cur < f64::INFINITY {
                        *slot = cur;
                    } else if cur > 0.0 && cur < f64::INFINITY {
                        return Err(top_down_order_err(
                            caller,
                            k,
                            start + lj,
                            name,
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
                let row = &slice[k * ncol + start..k * ncol + start + width];
                for (lj, (v, slot)) in row.iter().zip(prev[..width].iter_mut()).enumerate() {
                    let cur = v.to_f64();
                    if cur <= *slot && cur > f64::NEG_INFINITY {
                        *slot = cur;
                    } else if cur.is_finite() {
                        return Err(top_down_order_err(
                            caller,
                            k,
                            start + lj,
                            name,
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
}

/// Validate top-down vertical ordering of one or more coordinate fields over a single
/// `[start..start + width]` column tile (`width <= STREAM_TILE_COLS`).
///
/// Designed to run inside each tiled physics worker so coordinate slices remain
/// cache-resident for the physics kernel operating on that tile.
#[inline]
pub(crate) fn validate_top_down_tile<T: FullposFloat>(
    caller: &str,
    ncol: usize,
    start: usize,
    width: usize,
    fields: &[TopDownOrderField<'_, T>],
) -> Result<()> {
    if ncol == 0 || width == 0 {
        return Ok(());
    }
    let mut sub_off = 0usize;
    while sub_off < width {
        let sub_w = (width - sub_off).min(STREAM_TILE_COLS);
        let sub_start = start + sub_off;
        for field in fields {
            check_top_down_field_tile(caller, ncol, sub_start, sub_w, field)?;
        }
        sub_off += sub_w;
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_top_down_field<T: FullposFloat>(
    caller: &str,
    field: &'static str,
    slice: &[T],
    nlev: usize,
    ncol: usize,
    order: VerticalOrder,
) -> Result<()> {
    if nlev <= 1 || ncol == 0 {
        return Ok(());
    }
    let desc = TopDownOrderField {
        name: field,
        slice,
        nlev,
        order,
    };
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let n_tiles = ncol.div_ceil(tile_cols);
    try_par_for_each_range(n_tiles, 1, par, |s, e| {
        for tile_idx in s..e {
            let start = tile_idx * tile_cols;
            let w = (ncol - start).min(tile_cols);
            check_top_down_field_tile(caller, ncol, start, w, &desc)?;
        }
        Ok(())
    })
}

/// Per-field slice and bottom-up exit-row state for fused chunk ordering checks.
pub(crate) struct BottomUpOrderField<'a, T> {
    pub(crate) name: &'static str,
    pub(crate) slice: &'a [T],
    pub(crate) last_finite: &'a mut [f64],
    pub(crate) order: VerticalOrder,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn check_bottom_up_tile<T: FullposFloat>(
    caller: &str,
    field: &str,
    slice: &[T],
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
    match order {
        VerticalOrder::Geopotential => {
            for slot in prev.iter_mut() {
                if !slot.is_finite() {
                    *slot = f64::MIN;
                }
            }
            for lk in (0..chunk_levels).rev() {
                let row = &slice[lk * ncol + start..lk * ncol + start + w];
                for (lj, (v, slot)) in row.iter().zip(prev.iter_mut()).enumerate() {
                    let cur = v.to_f64();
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
                let row = &slice[lk * ncol + start..lk * ncol + start + w];
                for (lj, (v, slot)) in row.iter().zip(prev.iter_mut()).enumerate() {
                    let cur = v.to_f64();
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
                let row = &slice[lk * ncol + start..lk * ncol + start + w];
                for (lj, (v, slot)) in row.iter().zip(prev.iter_mut()).enumerate() {
                    let cur = v.to_f64();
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
fn commit_bottom_up_tile<T: FullposFloat>(
    chunk_levels: usize,
    ncol: usize,
    start: usize,
    slice: &[T],
    dst: &mut [f64],
    order: VerticalOrder,
    has_invalid: bool,
) {
    let exit_row = &slice[start..start + dst.len()];
    if !has_invalid {
        for (slot, v) in dst.iter_mut().zip(exit_row) {
            *slot = v.to_f64();
        }
        return;
    }
    match order {
        VerticalOrder::Geopotential => {
            for (lj, (slot, v)) in dst.iter_mut().zip(exit_row).enumerate() {
                let f = v.to_f64();
                if f.is_finite() {
                    *slot = f;
                } else {
                    for lk in 1..chunk_levels {
                        let cur = slice[lk * ncol + start + lj].to_f64();
                        if cur.is_finite() {
                            *slot = cur;
                            break;
                        }
                    }
                }
            }
        }
        VerticalOrder::Pressure => {
            for (lj, (slot, v)) in dst.iter_mut().zip(exit_row).enumerate() {
                let f = v.to_f64();
                if f > 0.0 && f.is_finite() {
                    *slot = f;
                } else {
                    for lk in 1..chunk_levels {
                        let cur = slice[lk * ncol + start + lj].to_f64();
                        if cur > 0.0 && cur.is_finite() {
                            *slot = cur;
                            break;
                        }
                    }
                }
            }
        }
        VerticalOrder::HalfLevelPressure => {
            for (lj, (slot, v)) in dst.iter_mut().zip(exit_row).enumerate() {
                let f = v.to_f64();
                if f >= 0.0 && f.is_finite() {
                    *slot = f;
                } else {
                    for lk in 1..chunk_levels {
                        let cur = slice[lk * ncol + start + lj].to_f64();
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
pub(crate) fn validate_and_update_bottom_up_chunks<T: FullposFloat>(
    caller: &str,
    k_start: usize,
    chunk_levels: usize,
    ncol: usize,
    fields: &mut [BottomUpOrderField<'_, T>],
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
        let ro_fields: &[BottomUpOrderField<'_, T>] = fields;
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
        try_par_for_each_range(n_tiles, 1, par, |s, e| {
            for tile_idx in s..e {
                check_tile(tile_idx)?;
            }
            Ok(())
        })?;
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
            par_chunks_mut_2(
                &mut f0.last_finite[..ncol],
                &mut f1.last_finite[..ncol],
                tile_cols,
                par,
                |start, d0, d1| {
                    commit_bottom_up_tile(chunk_levels, ncol, start, s0, d0, o0, inv0);
                    commit_bottom_up_tile(chunk_levels, ncol, start, s1, d1, o1, inv1);
                },
            );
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
        par_chunks_mut(&mut rem.last_finite[..ncol], tile_cols, par, |start, d0| {
            commit_bottom_up_tile(chunk_levels, ncol, start, s0, d0, o0, inv0);
        });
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
                    slice: &geom,
                    last_finite: &mut clean_g,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: &p,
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
                    slice: &geom,
                    last_finite: &mut last_g,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: &p,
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
                    slice: &geom,
                    last_finite: &mut last_g,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: &p_bad,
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
                slice: &[50_000.0_f64],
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
                slice: &[0.0_f64],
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
                slice: &[10_000.0_f64],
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
                slice: &[0.0_f64, 10_000.0, 50_000.0],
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
                slice: &[-500.0_f64, 50_000.0],
                last_finite: &mut last_neg,
                order: VerticalOrder::HalfLevelPressure,
            }],
        )
        .unwrap();
        assert!(inv_neg);
        assert_eq!(last_neg[0], 50_000.0);
    }

    #[test]
    fn validate_top_down_tile_multi_field_ordering_nan_and_error_format() {
        let nlev = 4usize;
        let nhalf = nlev + 1;
        let ncol = 300usize; // > STREAM_TILE_COLS to exercise multi-tile offsets
        let mut p = vec![0.0_f64; nlev * ncol];
        let mut p_h = vec![0.0_f64; nhalf * ncol];
        let mut geom = vec![0.0_f64; nlev * ncol];
        let mut geom_h = vec![0.0_f64; nhalf * ncol];

        for k in 0..nlev {
            for j in 0..ncol {
                p[k * ncol + j] = 10_000.0 * (k + 1) as f64 + (j % 11) as f64;
                geom[k * ncol + j] = 50_000.0 - 10_000.0 * k as f64 + (j % 7) as f64;
            }
        }
        for k in 0..nhalf {
            for j in 0..ncol {
                p_h[k * ncol + j] = if k == 0 {
                    0.0
                } else {
                    10_000.0 * k as f64 + (j % 11) as f64
                };
                geom_h[k * ncol + j] = 55_000.0 - 10_000.0 * k as f64 + (j % 7) as f64;
            }
        }

        // Inject non-finite / non-positive values that must be skipped without breaking order.
        p[1 * ncol + 5] = f64::NAN;
        p[2 * ncol + 5] = 0.0;
        p[1 * ncol + 6] = f64::INFINITY;
        p_h[2 * ncol + 7] = -10.0;
        p_h[3 * ncol + 7] = f64::NAN;
        geom[1 * ncol + 8] = f64::NAN;
        geom[2 * ncol + 8] = f64::NEG_INFINITY;
        geom_h[2 * ncol + 9] = f64::INFINITY;

        let fields = [
            TopDownOrderField {
                name: "p",
                slice: &p,
                nlev,
                order: VerticalOrder::Pressure,
            },
            TopDownOrderField {
                name: "p_h",
                slice: &p_h,
                nlev: nhalf,
                order: VerticalOrder::HalfLevelPressure,
            },
            TopDownOrderField {
                name: "geom",
                slice: &geom,
                nlev,
                order: VerticalOrder::Geopotential,
            },
            TopDownOrderField {
                name: "geom_h",
                slice: &geom_h,
                nlev: nhalf,
                order: VerticalOrder::Geopotential,
            },
        ];

        // Validate two tiles covering [0..256) and [256..300), plus empty/single-level edge cases.
        assert!(validate_top_down_tile("tile_test", ncol, 0, 256, &fields).is_ok());
        assert!(validate_top_down_tile("tile_test", ncol, 256, ncol - 256, &fields).is_ok());
        assert!(validate_top_down_tile("tile_test", ncol, 0, 0, &fields).is_ok());
        assert!(validate_top_down_tile("tile_test", 0, 0, 0, &fields).is_ok());

        // Pressure inversion in second tile reports exact global col, level, field, and neighbor values.
        let mut p_bad = p.clone();
        let bad_col = 270usize;
        let upper_p = p_bad[1 * ncol + bad_col];
        p_bad[2 * ncol + bad_col] = upper_p - 500.0;
        let err = validate_top_down_tile(
            "tile_test",
            ncol,
            256,
            ncol - 256,
            &[TopDownOrderField {
                name: "p",
                slice: &p_bad,
                nlev,
                order: VerticalOrder::Pressure,
            }],
        )
        .unwrap_err();
        let expected = format!(
            "tile_test: expected top-down vertical ordering (col {bad_col} level 2 has p={}, incompatible with upper level p={upper_p})",
            upper_p - 500.0
        );
        assert!(
            matches!(err, FullposError::InvalidArgument(ref msg) if msg == &expected),
            "unexpected error: {err:?}"
        );

        // Half-level pressure interior 0.0 Pa inversion.
        let mut ph_bad = p_h.clone();
        ph_bad[2 * ncol + 12] = 0.0;
        let upper_ph = ph_bad[1 * ncol + 12];
        let err_ph = validate_top_down_tile(
            "tile_test",
            ncol,
            0,
            256,
            &[TopDownOrderField {
                name: "p_h",
                slice: &ph_bad,
                nlev: nhalf,
                order: VerticalOrder::HalfLevelPressure,
            }],
        )
        .unwrap_err();
        let expected_ph = format!(
            "tile_test: expected top-down vertical ordering (col 12 level 2 has p_h=0, incompatible with upper level p_h={upper_ph})"
        );
        assert!(
            matches!(err_ph, FullposError::InvalidArgument(ref msg) if msg == &expected_ph),
            "unexpected error: {err_ph:?}"
        );

        // Geopotential inversion (increasing downward) in f32 mode.
        let mut g_f32: Vec<f32> = geom.iter().map(|&v| v as f32).collect();
        let upper_g = g_f32[1 * ncol + 42];
        g_f32[2 * ncol + 42] = upper_g + 100.0;
        let err_g = validate_top_down_tile(
            "tile_test",
            ncol,
            0,
            256,
            &[TopDownOrderField {
                name: "geom",
                slice: &g_f32,
                nlev,
                order: VerticalOrder::Geopotential,
            }],
        )
        .unwrap_err();
        let expected_g = format!(
            "tile_test: expected top-down vertical ordering (col 42 level 2 has geom={}, incompatible with upper level geom={})",
            f64::from(upper_g + 100.0),
            f64::from(upper_g)
        );
        assert!(
            matches!(err_g, FullposError::InvalidArgument(ref msg) if msg == &expected_g),
            "unexpected error: {err_g:?}"
        );
    }
}

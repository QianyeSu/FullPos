//! Bottom-up severe-weather and PBL streaming diagnostics with early exit:
//! - [`StreamingFreezingLevelAccumulator`] (`diagnose_freezing_level`)
//! - [`StreamingCloudBaseAccumulator`] (`diagnose_cloud_base`)
//! - [`StreamingSrhAccumulator`] (`diagnose_srh`)
//! - [`StreamingWindGustAccumulator`] (`diagnose_wind_gust`)
//! - [`StreamingPrecipitationTypeAccumulator`] (`diagnose_precipitation_type`)
//! - [`StreamingCapeCinAccumulator`] (`diagnose_cape_cin`)
//! - [`StreamingTropopauseAccumulator`] (`diagnose_tropopause`)

use std::sync::atomic::{AtomicUsize, Ordering};

use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_3, par_for_each_vec, try_par_for_each_vec,
};
use fullpos_core::{eval_troplev_stability_hit, FullposError, FullposFloat, Result};

use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::diagnostics::{
    eval_troplev_wmo_layer, eval_wmo_crossing_candidate, fast_foew_f64_with_tc, fortran_step,
    fpcincape_step_point_undiluted, validate_cape_config, CapeBounds, CapeCinResult, CapeConfig,
    CapeParcelState, SrhResult, StormMotionMode, TropopauseConfig, TropopauseResult,
};
use crate::fast_math::{fast_ln_f64, foqs_with_tc};
use crate::hydrostatic::gprcp_point_with;
use crate::pp_chain::{ppsta_t_fast_with_tc, should_parallelize};
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, finite_positive_surface_pressure_range,
    reset_vec_with, take_or_clone_vec, validate_hybrid_coeffs, validate_hybrid_monotonicity_range,
    validate_top_pressure_pa, ChunkSeamState, FloatSlice, FloatSliceIn, HydrostaticStreamState,
    OptionalPresenceLock, RowBuf, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
};
use crate::weather::{
    cloud_threshold_hits, effective_ptype_temp, freezing_crossing_accept,
    interpolate_freezing_bracket, is_freezing_surface_zero, is_subfreezing_surface_fallback,
    validate_wind_gust_config, CloudBaseResult, FreezingCrossingMode, FreezingLevelResult,
    PtypeStepState, PtypeThresholds, SubfreezingMode, WindGustConfig, PTYPE_FLAG_INIT,
    PTYPE_FLAG_RESOLVED,
};

#[inline]
#[allow(clippy::too_many_arguments)]
fn validate_weather_chunk(
    consumed: bool,
    seam: &ChunkSeamState,
    hydro: Option<&HydrostaticStreamState>,
    k_start: usize,
    k_stop: usize,
    ncol: usize,
    n_outer: usize,
    n_inner: usize,
    expected_label: &str,
    primary_len: usize,
    extra_lens: &[Option<usize>],
) -> Result<usize> {
    ensure_not_consumed(consumed)?;
    seam.validate_chunk_range(k_start, k_stop)?;
    if let Some(h) = hydro {
        h.validate_chunk_range(k_start, k_stop)?;
    }
    let chunk_levels = k_stop - k_start;
    let exp = ncol * chunk_levels;
    if n_outer * n_inner != ncol
        || primary_len != exp
        || extra_lens.iter().any(|opt| opt.is_some_and(|l| l != exp))
    {
        return Err(FullposError::DimensionMismatch {
            expected: format!("{expected_label} {exp}"),
            actual: primary_len.to_string(),
        });
    }
    Ok(chunk_levels)
}

#[inline]
fn weather_seam_dir(hydro: &HydrostaticStreamState) -> StreamDirection {
    if hydro.is_reversed() {
        StreamDirection::TopDown
    } else {
        StreamDirection::BottomUp
    }
}

#[inline(always)]
fn chunk_level_index(step: usize, chunk_levels: usize, reversed: bool) -> usize {
    if reversed {
        step
    } else {
        chunk_levels - 1 - step
    }
}

#[inline(always)]
fn ordered_hybrid_layer_pressures(
    p0: f64,
    p1: f64,
    k_glob: usize,
    nlev: usize,
    reversed: bool,
) -> ((f64, f64), bool) {
    if reversed {
        ((p1, p0), k_glob == nlev - 1)
    } else {
        ((p0, p1), k_glob == 0)
    }
}

/// Generate a disjoint horizontal tile struct + 1D / strided parallel dispatcher for a
/// streaming weather accumulator. Every tile owns non-overlapping `&mut [...]` slices of width
/// `stream_tile_cols()`, preventing locks and false sharing across Rayon workers.
macro_rules! define_weather_tile {
    ($tile_name:ident, { $( $field:ident : $ty:ty ),+ $(,)? }) => {
        define_weather_tile!(@build infallible, $tile_name, { $( $field : $ty ),+ } ; opt {});
    };
    ($tile_name:ident, { $( $field:ident : $ty:ty ),+ $(,)? } ; opt { $( $opt_field:ident : $opt_ty:ty ),* $(,)? }) => {
        define_weather_tile!(@build fallible, $tile_name, { $( $field : $ty ),+ } ; opt { $( $opt_field : $opt_ty ),* });
    };
    (@build $mode:ident, $tile_name:ident, { $( $field:ident : $ty:ty ),+ $(,)? } ; opt { $( $opt_field:ident : $opt_ty:ty ),* $(,)? }) => {
        struct $tile_name<'a> {
            $( $field: &'a mut [$ty], )+
            $( $opt_field: Option<&'a mut [$opt_ty]>, )*
        }

        impl<'a> $tile_name<'a> {
            #[inline(never)]
            fn collect_1d(self, tile_w: usize, cap: usize) -> Vec<Self> {
                let mut out = Vec::with_capacity(cap);
                $( let mut $field = self.$field.chunks_mut(tile_w); )+
                $( let mut $opt_field = self.$opt_field.map(|s| s.chunks_mut(tile_w)); )*
                while let ( $( Some($field), )+ ) = ( $( $field.next(), )+ ) {
                    out.push(Self {
                        $( $field, )+
                        $( $opt_field: $opt_field.as_mut().and_then(Iterator::next), )*
                    });
                }
                out
            }

            #[inline(never)]
            fn collect_strided(
                self,
                n_outer: usize,
                n_inner: usize,
                tile_w: usize,
            ) -> Vec<(usize, usize, Self)> {
                let tiles_per_row = n_inner.div_ceil(tile_w);
                let mut out = Vec::with_capacity(n_outer.saturating_mul(tiles_per_row));
                $( let mut $field = self.$field.chunks_exact_mut(n_inner); )+
                $( let mut $opt_field = self.$opt_field.map(|s| s.chunks_exact_mut(n_inner)); )*
                let mut o = 0usize;
                while let ( $( Some($field), )+ ) = ( $( $field.next(), )+ ) {
                    if o >= n_outer {
                        break;
                    }
                    $( let mut $field = $field.chunks_mut(tile_w); )+
                    $(
                        let mut $opt_field = $opt_field
                            .as_mut()
                            .and_then(Iterator::next)
                            .map(|row| row.chunks_mut(tile_w));
                    )*
                    let mut t_idx = 0usize;
                    while let ( $( Some($field), )+ ) = ( $( $field.next(), )+ ) {
                        out.push((
                            o,
                            t_idx * tile_w,
                            Self {
                                $( $field, )+
                                $( $opt_field: $opt_field.as_mut().and_then(Iterator::next), )*
                            },
                        ));
                        t_idx += 1;
                    }
                    o += 1;
                }
                out
            }

            define_weather_tile!(@dispatch $mode);
        }
    };
    (@dispatch infallible) => {
            #[inline(never)]
            fn dispatch(
                self,
                ncol: usize,
                chunk_levels: usize,
                n_outer: usize,
                n_inner: usize,
                run_1d: &(dyn Fn(usize, Self) -> usize + Sync),
                run_strided: &(dyn Fn(usize, usize, Self) -> usize + Sync),
            ) -> usize {
                if ncol == 0 || chunk_levels == 0 || n_outer == 0 || n_inner == 0 {
                    return 0;
                }
                let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);
                let parallel = should_parallelize(ncol.saturating_mul(chunk_levels));
                if n_inner == 1 {
                    if !parallel {
                        run_1d(0, self)
                    } else {
                        let tiles: Vec<_> = self
                            .collect_1d(tile_w, ncol.div_ceil(tile_w))
                            .into_iter()
                            .enumerate()
                            .collect();
                        let total = AtomicUsize::new(0);
                        par_for_each_vec(tiles, true, |(t_idx, tile)| {
                            total.fetch_add(run_1d(t_idx * tile_w, tile), Ordering::Relaxed);
                        });
                        total.into_inner()
                    }
                } else if !parallel && n_outer == 1 && n_inner <= tile_w {
                    run_strided(0, 0, self)
                } else {
                    let tiles = self.collect_strided(n_outer, n_inner, tile_w);
                    if parallel {
                        let total = AtomicUsize::new(0);
                        par_for_each_vec(tiles, true, |(o, col_start, tile)| {
                            total.fetch_add(run_strided(o, col_start, tile), Ordering::Relaxed);
                        });
                        total.into_inner()
                    } else {
                        tiles
                            .into_iter()
                            .map(|(o, col_start, tile)| run_strided(o, col_start, tile))
                            .sum()
                    }
                }
            }
    };
    (@dispatch fallible) => {
            #[inline(never)]
            fn dispatch_try(
                self,
                ncol: usize,
                chunk_levels: usize,
                n_outer: usize,
                n_inner: usize,
                run_1d: &(dyn Fn(usize, Self) -> Result<usize> + Sync),
                run_strided: &(dyn Fn(usize, usize, Self) -> Result<usize> + Sync),
            ) -> Result<usize> {
                if ncol == 0 || chunk_levels == 0 || n_outer == 0 || n_inner == 0 {
                    return Ok(0);
                }
                let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);
                let parallel = should_parallelize(ncol.saturating_mul(chunk_levels));
                if n_inner == 1 {
                    if !parallel {
                        run_1d(0, self)
                    } else {
                        let tiles: Vec<_> = self
                            .collect_1d(tile_w, ncol.div_ceil(tile_w))
                            .into_iter()
                            .enumerate()
                            .collect();
                        let total = AtomicUsize::new(0);
                        try_par_for_each_vec(tiles, true, |(t_idx, tile)| {
                            total.fetch_add(run_1d(t_idx * tile_w, tile)?, Ordering::Relaxed);
                            Ok(())
                        })?;
                        Ok(total.into_inner())
                    }
                } else if !parallel && n_outer == 1 && n_inner <= tile_w {
                    run_strided(0, 0, self)
                } else {
                    let tiles = self.collect_strided(n_outer, n_inner, tile_w);
                    if parallel {
                        let total = AtomicUsize::new(0);
                        try_par_for_each_vec(tiles, true, |(o, col_start, tile)| {
                            total.fetch_add(run_strided(o, col_start, tile)?, Ordering::Relaxed);
                            Ok(())
                        })?;
                        Ok(total.into_inner())
                    } else {
                        tiles
                            .into_iter()
                            .try_fold(0usize, |acc, (o, col_start, tile)| {
                                Ok(acc + run_strided(o, col_start, tile)?)
                            })
                    }
                }
            }
    };
}

// ============================================================================
// 1. StreamingFreezingLevelAccumulator (FPZ0 with early exit)
// ============================================================================

const FZ_HAS_FINITE: u8 = 1 << 0;
const FZ_TWO_FINITE: u8 = 1 << 1;
const FZ_NAN_AFTER_FINITE: u8 = 1 << 2;
const FZ_GAP: u8 = 1 << 3;
const FZ_INVALID_COL: u8 = 1 << 4;

#[inline(always)]
fn is_invalid_surface_col(ps: f64, zs: f64) -> bool {
    !zs.is_finite() || !ps.is_finite() || ps <= 0.0
}

fn init_freezing_t_state_and_mark(
    ps: &[f64],
    zs: &[f64],
    seam: &mut ChunkSeamState,
    skip_scan: bool,
) -> (Vec<u8>, bool) {
    if skip_scan {
        return (vec![0; ps.len()], false);
    }
    let sm = seam.split_mut();
    let mut t_state = vec![0_u8; ps.len()];
    let mut has_invalid = false;
    for (j, (&p, &z)) in ps.iter().zip(zs.iter()).enumerate() {
        if is_invalid_surface_col(p, z) {
            t_state[j] = FZ_INVALID_COL;
            sm.done[j] = 1;
            *sm.done_count += 1;
            has_invalid = true;
        }
    }
    (t_state, has_invalid)
}

#[inline(always)]
fn record_freezing_t_state(state: &mut u8, t_k: f64) {
    if t_k.is_finite() {
        if (*state & FZ_NAN_AFTER_FINITE) != 0 {
            *state |= FZ_GAP;
        }
        if (*state & FZ_HAS_FINITE) != 0 {
            *state |= FZ_TWO_FINITE;
        }
        *state |= FZ_HAS_FINITE;
    } else if (*state & FZ_HAS_FINITE) != 0 {
        *state |= FZ_NAN_AFTER_FINITE;
    }
}

/// Bottom-up cross-chunk freezing-level (`FPZ0`) accumulator with early exit.
#[derive(Debug, Clone)]
pub struct StreamingFreezingLevelAccumulator {
    ncol: usize,
    nlev: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    z_sfc: Vec<f64>,
    hydro: HydrostaticStreamState,
    seam: ChunkSeamState,
    t_bot: Vec<f64>,
    out_h: Vec<f64>,
    out_h_agl: Vec<f64>,
    out_p: Vec<f64>,
    found: Vec<u8>,
    found_up: Vec<u8>,
    t_state: Vec<u8>,
    has_invalid_col: bool,
    has_q: OptionalPresenceLock,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingFreezingLevelAccumulator {
    /// Initialize a bottom-up hybrid freezing-level (`FPZ0`) accumulator.
    ///
    /// `target_temp` is the isotherm threshold in Kelvin (e.g. `273.15`); `z_sfc` defaults to `0.0` m.
    /// When `crossing_mode` is `Lowest` or `SurfaceZero`, `update_chunk` can short-circuit
    /// remaining upper chunks once all columns resolve.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        z_sfc: Option<&[f64]>,
        target_temp: f64,
        crossing_mode: FreezingCrossingMode,
        subfreezing_mode: SubfreezingMode,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        if !target_temp.is_finite() || target_temp <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "target_temp must be positive and finite [K], got {target_temp}"
            )));
        }
        let ncol = ps.len();
        let nlev_ab = ak.len().saturating_sub(1);
        if ncol == 0 || nlev_ab < 2 {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingFreezingLevelAccumulator requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev_ab})"
            )));
        }
        let zs = match z_sfc {
            Some(z) => {
                if z.len() != ncol {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("z_sfc len {ncol}"),
                        actual: z.len().to_string(),
                    });
                }
                z.to_vec()
            }
            None => vec![0.0; ncol],
        };
        let phis: Vec<f64> = zs.iter().map(|&z| z * constants.g).collect();
        let hydro =
            HydrostaticStreamState::new_hybrid_tolerant(ak, bk, ps, Some(&phis), constants)?;
        let nlev = hydro.nlev();
        let mut seam =
            ChunkSeamState::new(ncol, nlev, 1, 1, weather_seam_dir(&hydro), true)?.with_half_seam();
        seam.fill_nan();
        let skip_scan = !hydro.has_invalid_ps() && z_sfc.is_none();
        let (t_state, has_invalid_col) =
            init_freezing_t_state_and_mark(hydro.ps(), &zs, &mut seam, skip_scan);
        Ok(Self {
            ncol,
            nlev,
            target_temp,
            crossing_mode,
            subfreezing_mode,
            z_sfc: zs,
            hydro,
            seam,
            t_bot: vec![f64::NAN; ncol],
            out_h: vec![f64::NAN; ncol],
            out_h_agl: vec![f64::NAN; ncol],
            out_p: vec![f64::NAN; ncol],
            found: vec![0; ncol],
            found_up: vec![0; ncol],
            t_state,
            has_invalid_col,
            has_q: OptionalPresenceLock::new(),
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)`. Returns `Ok(true)` when all columns
    /// have completed (early exit possible in `Lowest` / `SurfaceZero` mode).
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(t_chunk),
            q_chunk.map(T::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)` using per-field borrowed `f32`/`f64` slices.
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(t_chunk),
            q_chunk.map(FloatSlice::from),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            Some(&self.hydro),
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "t_chunk len",
            t_chunk.len(),
            &[q_chunk.map(FloatSlice::len)],
        )?;
        let has_q = q_chunk.is_some();
        self.has_q
            .validate(has_q, "q_chunk", "StreamingFreezingLevelAccumulator")?;
        let ncol = self.ncol;
        let nlev = self.nlev;
        let target_temp = self.target_temp;
        let crossing_mode = self.crossing_mode;
        let Self {
            z_sfc,
            hydro,
            seam,
            t_bot,
            out_h,
            out_h_agl,
            out_p,
            found,
            found_up,
            t_state,
            ..
        } = self;

        let hparts = hydro.update_parts_mut();
        let constants = hparts.constants;
        let top_pressure = constants.effective_top_pressure();
        let inv_g = 1.0 / constants.g;
        let ak = hparts.ak;
        let bk = hparts.bk;
        let ps = hparts.ps;
        let reversed = hparts.reversed;
        let has_zero_top = hparts.has_zero_top;

        let sm = seam.split_mut();
        let prev_t = &mut sm.field_seams[..ncol];
        let prev_p = &mut sm.coord_seam[..ncol];
        let prev_z = &mut sm.half_seam[..ncol];
        let can_early_exit = matches!(
            crossing_mode,
            FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero
        );
        let ctx = FreezingStepCtx {
            nlev,
            reversed,
            target_temp,
            crossing_mode,
            can_early_exit,
            has_q: q_chunk.is_some(),
            has_zero_top,
            top_pressure,
            inv_g,
            constants,
        };

        let newly_done = FreezingTile {
            phi_half: hparts.phi_half,
            prev_t,
            prev_p,
            prev_z,
            t_bot,
            out_h,
            out_h_agl,
            out_p,
            found,
            found_up,
            t_state,
            done: sm.done,
        }
        .dispatch(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut tile_done = 0usize;
                for lj in 0..tile_cols {
                    if (tile.t_state[lj] & (FZ_INVALID_COL | FZ_GAP)) != 0 {
                        continue;
                    }
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let zs_j = z_sfc[j];
                    let off = j * chunk_levels;
                    for step in 0..chunk_levels {
                        let lk = chunk_level_index(step, chunk_levels, reversed);
                        let k_glob = k_start + lk;
                        let t_k = t_chunk.get_f64(off + lk);
                        if can_early_exit && tile.done[lj] != 0 {
                            record_freezing_t_state(&mut tile.t_state[lj], t_k);
                            if (tile.t_state[lj] & FZ_GAP) != 0 {
                                tile_done += 1;
                                break;
                            }
                            continue;
                        }
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let q_k = q_chunk.map_or(0.0, |q| clamp_finite_nonneg(q.get_f64(off + lk)));
                        tile.step_col(lj, &ctx, k_glob, (p0, p1), (ps_j, zs_j), (t_k, q_k));
                        if (tile.t_state[lj] & FZ_GAP) != 0 {
                            tile_done += 1;
                            break;
                        }
                    }
                }
                tile_done
            },
            &|o, col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut active_cols = tile
                    .t_state
                    .iter()
                    .filter(|&&st| (st & (FZ_INVALID_COL | FZ_GAP)) == 0)
                    .count();
                if active_cols == 0 {
                    return 0;
                }
                let global_col_start = o * n_inner + col_start;
                let ps_row = &ps[global_col_start..global_col_start + tile_cols];
                let zs_row = &z_sfc[global_col_start..global_col_start + tile_cols];
                let mut t_scratch = RowBuf::new();
                let mut q_scratch = RowBuf::new();
                let mut tile_done = 0usize;
                for step in 0..chunk_levels {
                    if active_cols == 0 {
                        break;
                    }
                    let lk = chunk_level_index(step, chunk_levels, reversed);
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_scratch);
                    let q_row =
                        q_chunk.map(|q| q.read_slice_f64(row_off, tile_cols, &mut q_scratch));
                    for lj in 0..tile_cols {
                        if (tile.t_state[lj] & (FZ_INVALID_COL | FZ_GAP)) != 0 {
                            continue;
                        }
                        let t_k = t_row[lj];
                        if can_early_exit && tile.done[lj] != 0 {
                            record_freezing_t_state(&mut tile.t_state[lj], t_k);
                            if (tile.t_state[lj] & FZ_GAP) != 0 {
                                tile_done += 1;
                                active_cols -= 1;
                            }
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let p0 = a0 + b0 * ps_j;
                        let p1 = a1 + b1 * ps_j;
                        let q_k = q_row.map_or(0.0, |q| clamp_finite_nonneg(q[lj]));
                        tile.step_col(lj, &ctx, k_glob, (p0, p1), (ps_j, zs_row[lj]), (t_k, q_k));
                        if (tile.t_state[lj] & FZ_GAP) != 0 {
                            tile_done += 1;
                            active_cols -= 1;
                        }
                    }
                }
                tile_done
            },
        );
        *sm.done_count += newly_done;

        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        let all_done = seam.is_complete() || seam.is_all_done();
        self.has_q.commit(has_q);
        Ok(all_done)
    }

    fn finalize_outputs(&self, h: &mut [f64], h_agl: &mut [f64], p: &mut [f64]) {
        if self.ncol == 0 {
            return;
        }
        let ps = self.hydro.ps();
        let apply_subfreezing = self.subfreezing_mode == SubfreezingMode::Surface;
        let apply_tile = |col_start: usize, h_t: &mut [f64], ha_t: &mut [f64], p_t: &mut [f64]| {
            for lj in 0..h_t.len() {
                let j = col_start + lj;
                let st = self.t_state[j];
                if (st & (FZ_INVALID_COL | FZ_GAP)) != 0 || (st & FZ_TWO_FINITE) == 0 {
                    h_t[lj] = f64::NAN;
                    ha_t[lj] = f64::NAN;
                    p_t[lj] = f64::NAN;
                } else if apply_subfreezing
                    && self.found[j] == 0
                    && is_subfreezing_surface_fallback(
                        self.subfreezing_mode,
                        self.t_bot[j],
                        self.target_temp,
                    )
                {
                    h_t[lj] = self.z_sfc[j];
                    ha_t[lj] = 0.0;
                    p_t[lj] = ps[j];
                }
            }
        };
        let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);
        par_chunks_mut_3(
            h,
            h_agl,
            p,
            tile_w,
            should_parallelize(self.ncol),
            apply_tile,
        );
    }
}

define_weather_tile!(FreezingTile, {
    phi_half: f64,
    prev_t: f64,
    prev_p: f64,
    prev_z: f64,
    t_bot: f64,
    out_h: f64,
    out_h_agl: f64,
    out_p: f64,
    found: u8,
    found_up: u8,
    t_state: u8,
    done: u8,
});

struct FreezingStepCtx {
    nlev: usize,
    reversed: bool,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    can_early_exit: bool,
    has_q: bool,
    has_zero_top: bool,
    top_pressure: f64,
    inv_g: f64,
    constants: ThermodynamicConstants,
}

impl FreezingTile<'_> {
    #[inline(never)]
    fn step_col(
        &mut self,
        lj: usize,
        ctx: &FreezingStepCtx,
        k_glob: usize,
        p_pair: (f64, f64),
        sfc: (f64, f64),
        tq: (f64, f64),
    ) -> bool {
        let (p0, p1) = p_pair;
        let (ps_j, zs_j) = sfc;
        let (t_k, q_k) = tq;
        let was_first_finite = (self.t_state[lj] & FZ_HAS_FINITE) == 0;
        record_freezing_t_state(&mut self.t_state[lj], t_k);
        if (self.t_state[lj] & FZ_GAP) != 0 {
            self.done[lj] = 1;
            return true;
        }
        let ((pt, pb), is_top) =
            ordered_hybrid_layer_pressures(p0, p1, k_glob, ctx.nlev, ctx.reversed);
        let pf_k = 0.5 * (pt + pb);
        let (lnpr, alph) =
            eval_gphpre_layer_fast(pt, pb, is_top, ctx.has_zero_top, ctx.top_pressure);
        let r_moist = if ctx.has_q {
            ctx.constants.rd + (ctx.constants.rv - ctx.constants.rd) * q_k
        } else {
            ctx.constants.rd
        };
        let rt = r_moist * t_k;
        let z_k = (self.phi_half[lj] + alph * rt) * ctx.inv_g;
        self.phi_half[lj] += rt * lnpr;

        if t_k.is_finite() && was_first_finite {
            self.t_bot[lj] = t_k;
            if is_freezing_surface_zero(ctx.crossing_mode, t_k, ctx.target_temp) {
                self.out_h[lj] = zs_j;
                self.out_h_agl[lj] = 0.0;
                self.out_p[lj] = ps_j;
                self.found[lj] = 1;
                self.done[lj] = 1;
                return true;
            }
        }

        if t_k.is_finite() && self.prev_t[lj].is_finite() {
            let lo_t = self.prev_t[lj];
            if (lo_t - ctx.target_temp) * (t_k - ctx.target_temp) <= 0.0 {
                let (z_iso, z_agl, p_iso) = interpolate_freezing_bracket(
                    t_k,
                    lo_t,
                    pf_k,
                    self.prev_p[lj],
                    z_k,
                    self.prev_z[lj],
                    zs_j,
                    ctx.target_temp,
                );
                let accept = freezing_crossing_accept(
                    ctx.crossing_mode,
                    t_k,
                    lo_t,
                    ctx.target_temp,
                    self.found[lj] != 0,
                    &mut self.found_up[lj],
                );
                if accept {
                    self.out_h[lj] = z_iso;
                    self.out_h_agl[lj] = z_agl;
                    self.out_p[lj] = p_iso;
                    self.found[lj] = 1;
                    if ctx.can_early_exit {
                        self.done[lj] = 1;
                        return true;
                    }
                }
            }
        }
        self.prev_t[lj] = t_k;
        self.prev_p[lj] = pf_k;
        self.prev_z[lj] = z_k;
        false
    }
}

impl StreamingAccumulator for StreamingFreezingLevelAccumulator {
    type Output = FreezingLevelResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.z_sfc.len()
            + self.t_bot.len()
            + self.out_h.len()
            + self.out_h_agl.len()
            + self.out_p.len()) as u64)
            * 8
            + (self.found.len() + self.t_state.len()) as u64
            + self.hydro.memory_bytes()
            + self.seam.memory_bytes();
        let per_level_input_bytes = (self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 16;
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
        self.hydro.reset();
        self.seam.reset();
        self.seam.fill_nan();
        reset_vec_with(&mut self.t_bot, self.ncol, f64::NAN);
        reset_vec_with(&mut self.out_h, self.ncol, f64::NAN);
        reset_vec_with(&mut self.out_h_agl, self.ncol, f64::NAN);
        reset_vec_with(&mut self.out_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.found, self.ncol, 0);
        reset_vec_with(&mut self.found_up, self.ncol, 0);
        if self.has_invalid_col {
            let (t_state, _) =
                init_freezing_t_state_and_mark(self.hydro.ps(), &self.z_sfc, &mut self.seam, false);
            self.t_state = t_state;
        } else {
            reset_vec_with(&mut self.t_state, self.ncol, 0);
        }
        self.has_q.reset();
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingFreezingLevelAccumulator::finalize", true)?;
        let mut h = self.out_h.clone();
        let mut h_agl = self.out_h_agl.clone();
        let mut p = self.out_p.clone();
        self.finalize_outputs(&mut h, &mut h_agl, &mut p);
        Ok(FreezingLevelResult {
            height: h,
            height_above_orography: h_agl,
            pressure: p,
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingFreezingLevelAccumulator::finalize", true)?;
        if !consume {
            return self.finalize();
        }
        let mut h = std::mem::take(&mut self.out_h);
        let mut h_agl = std::mem::take(&mut self.out_h_agl);
        let mut p = std::mem::take(&mut self.out_p);
        self.finalize_outputs(&mut h, &mut h_agl, &mut p);
        drop(std::mem::take(&mut self.t_bot));
        drop(std::mem::take(&mut self.found));
        drop(std::mem::take(&mut self.found_up));
        drop(std::mem::take(&mut self.t_state));
        self.hydro.release_working_buffers();
        self.consumed = true;
        Ok(FreezingLevelResult {
            height: h,
            height_above_orography: h_agl,
            pressure: p,
        })
    }
}

// ============================================================================
// 2. StreamingCloudBaseAccumulator (with early exit)
// ============================================================================

/// Bottom-up cross-chunk cloud-base & BKN ceiling accumulator with early exit.
#[derive(Debug, Clone)]
pub struct StreamingCloudBaseAccumulator {
    ncol: usize,
    nlev: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    z_sfc: Vec<f64>,
    hydro: HydrostaticStreamState,
    seam: ChunkSeamState,
    cloud_base: Vec<f64>,
    ceiling: Vec<f64>,
    cloud_base_agl: Vec<f64>,
    ceiling_agl: Vec<f64>,
    cloud_base_p: Vec<f64>,
    ceiling_p: Vec<f64>,
    found_base: Vec<u8>,
    found_ceil: Vec<u8>,
    has_q: OptionalPresenceLock,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingCloudBaseAccumulator {
    /// Initialize a bottom-up hybrid cloud-base and BKN-ceiling accumulator.
    ///
    /// Tracks first levels where cloud fraction reaches `base_threshold` and `ceiling_threshold`;
    /// `z_sfc` defaults to `0.0` m when omitted.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        z_sfc: Option<&[f64]>,
        base_threshold: f64,
        ceiling_threshold: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        crate::weather::validate_cloud_thresholds(base_threshold, ceiling_threshold)?;
        let ncol = ps.len();
        let nlev_ab = ak.len().saturating_sub(1);
        if ncol == 0 || nlev_ab < 2 {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingCloudBaseAccumulator requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev_ab})"
            )));
        }
        let zs = match z_sfc {
            Some(z) => {
                if z.len() != ncol {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("z_sfc len {ncol}"),
                        actual: z.len().to_string(),
                    });
                }
                z.to_vec()
            }
            None => vec![0.0; ncol],
        };
        let phis: Vec<f64> = zs.iter().map(|&z| z * constants.g).collect();
        let hydro =
            HydrostaticStreamState::new_hybrid_tolerant(ak, bk, ps, Some(&phis), constants)?;
        let nlev = hydro.nlev();
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, weather_seam_dir(&hydro), true)?;
        seam.fill_nan();
        Self::mark_invalid_columns(&mut seam, hydro.ps(), &zs);
        Ok(Self {
            ncol,
            nlev,
            base_threshold,
            ceiling_threshold,
            z_sfc: zs,
            hydro,
            seam,
            cloud_base: vec![f64::NAN; ncol],
            ceiling: vec![f64::NAN; ncol],
            cloud_base_agl: vec![f64::NAN; ncol],
            ceiling_agl: vec![f64::NAN; ncol],
            cloud_base_p: vec![f64::NAN; ncol],
            ceiling_p: vec![f64::NAN; ncol],
            found_base: vec![0; ncol],
            found_ceil: vec![0; ncol],
            has_q: OptionalPresenceLock::new(),
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)`. Returns `Ok(true)` when all columns
    /// have found both cloud base and ceiling (early exit).
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        cc_chunk: &[T],
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(cc_chunk),
            T::as_float_slice(t_chunk),
            q_chunk.map(T::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)` using per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        cc_chunk: FloatSliceIn<'_>,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(cc_chunk),
            FloatSlice::from(t_chunk),
            q_chunk.map(FloatSlice::from),
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        cc_chunk: FloatSlice<'_>,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            Some(&self.hydro),
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "chunk len",
            cc_chunk.len(),
            &[Some(t_chunk.len()), q_chunk.map(FloatSlice::len)],
        )?;
        let has_q = q_chunk.is_some();
        self.has_q
            .validate(has_q, "q_chunk", "StreamingCloudBaseAccumulator")?;
        let ncol = self.ncol;
        let nlev = self.nlev;
        let base_threshold = self.base_threshold;
        let ceiling_threshold = self.ceiling_threshold;
        let Self {
            z_sfc,
            hydro,
            seam,
            cloud_base,
            ceiling,
            cloud_base_agl,
            ceiling_agl,
            cloud_base_p,
            ceiling_p,
            found_base,
            found_ceil,
            ..
        } = self;

        let hparts = hydro.update_parts_mut();
        let constants = hparts.constants;
        let top_pressure = constants.effective_top_pressure();
        let inv_g = 1.0 / constants.g;
        let ak = hparts.ak;
        let bk = hparts.bk;
        let ps = hparts.ps;
        let reversed = hparts.reversed;
        let has_zero_top = hparts.has_zero_top;
        let thermo = resolve_custom_thermo(Some(&constants))?;
        let sm = seam.split_mut();
        let ctx = CloudBaseStepCtx {
            nlev,
            reversed,
            base_threshold,
            ceiling_threshold,
            has_q: q_chunk.is_some(),
            has_zero_top,
            top_pressure,
            inv_g,
            constants,
            thermo,
        };

        let newly_done = CloudBaseTile {
            phi_half: hparts.phi_half,
            cloud_base,
            ceiling,
            cloud_base_agl,
            ceiling_agl,
            cloud_base_p,
            ceiling_p,
            found_base,
            found_ceil,
            done: sm.done,
        }
        .dispatch(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut tile_done = 0usize;
                for lj in 0..tile_cols {
                    if tile.done[lj] != 0 {
                        continue;
                    }
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let zs_j = z_sfc[j];
                    let off = j * chunk_levels;
                    for step in 0..chunk_levels {
                        let lk = chunk_level_index(step, chunk_levels, reversed);
                        let k_glob = k_start + lk;
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let cc = cc_chunk.get_f64(off + lk);
                        let t_k = t_chunk.get_f64(off + lk);
                        let q_k = q_chunk.map_or(0.0, |q| clamp_finite_nonneg(q.get_f64(off + lk)));
                        if tile.step_col(lj, &ctx, k_glob, (p0, p1), zs_j, (cc, t_k, q_k)) {
                            tile_done += 1;
                            break;
                        }
                    }
                }
                tile_done
            },
            &|o, col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut active_cols = tile.done.iter().filter(|&&d| d == 0).count();
                if active_cols == 0 {
                    return 0;
                }
                let global_col_start = o * n_inner + col_start;
                let ps_row = &ps[global_col_start..global_col_start + tile_cols];
                let zs_row = &z_sfc[global_col_start..global_col_start + tile_cols];
                let mut cc_scratch = RowBuf::new();
                let mut t_scratch = RowBuf::new();
                let mut q_scratch = RowBuf::new();
                let mut tile_done = 0usize;
                for step in 0..chunk_levels {
                    if active_cols == 0 {
                        break;
                    }
                    let lk = chunk_level_index(step, chunk_levels, reversed);
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let cc_row = cc_chunk.read_slice_f64(row_off, tile_cols, &mut cc_scratch);
                    let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_scratch);
                    let q_row =
                        q_chunk.map(|q| q.read_slice_f64(row_off, tile_cols, &mut q_scratch));
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let p0 = a0 + b0 * ps_j;
                        let p1 = a1 + b1 * ps_j;
                        let cc = cc_row[lj];
                        let t_k = t_row[lj];
                        let q_k = q_row.map_or(0.0, |q| clamp_finite_nonneg(q[lj]));
                        if tile.step_col(lj, &ctx, k_glob, (p0, p1), zs_row[lj], (cc, t_k, q_k)) {
                            tile_done += 1;
                            active_cols -= 1;
                        }
                    }
                }
                tile_done
            },
        );
        *sm.done_count += newly_done;
        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 0)?;
        let all_done = seam.is_all_done();
        self.has_q.commit(has_q);
        Ok(all_done)
    }

    fn mark_invalid_columns(seam: &mut ChunkSeamState, ps: &[f64], zs: &[f64]) {
        let sm = seam.split_mut();
        for (j, (&p, &z)) in ps.iter().zip(zs.iter()).enumerate() {
            if is_invalid_surface_col(p, z) {
                sm.done[j] = 1;
                *sm.done_count += 1;
            }
        }
    }
}

define_weather_tile!(CloudBaseTile, {
    phi_half: f64,
    cloud_base: f64,
    ceiling: f64,
    cloud_base_agl: f64,
    ceiling_agl: f64,
    cloud_base_p: f64,
    ceiling_p: f64,
    found_base: u8,
    found_ceil: u8,
    done: u8,
});

struct CloudBaseStepCtx {
    nlev: usize,
    reversed: bool,
    base_threshold: f64,
    ceiling_threshold: f64,
    has_q: bool,
    has_zero_top: bool,
    top_pressure: f64,
    inv_g: f64,
    constants: ThermodynamicConstants,
    thermo: CustomThermo,
}

impl CloudBaseTile<'_> {
    #[inline(never)]
    fn step_col(
        &mut self,
        lj: usize,
        ctx: &CloudBaseStepCtx,
        k_glob: usize,
        p_pair: (f64, f64),
        zs_j: f64,
        cctq: (f64, f64, f64),
    ) -> bool {
        let (p0, p1) = p_pair;
        let (cc, t_raw, q_k) = cctq;
        let ((pt, pb), is_top) =
            ordered_hybrid_layer_pressures(p0, p1, k_glob, ctx.nlev, ctx.reversed);
        let pf_k = 0.5 * (pt + pb);
        let t_k = if t_raw.is_finite() {
            t_raw
        } else {
            ppsta_t_fast_with_tc(pf_k, fast_ln_f64(pf_k), ctx.thermo)
        };
        let (lnpr, alph) =
            eval_gphpre_layer_fast(pt, pb, is_top, ctx.has_zero_top, ctx.top_pressure);
        let r_moist = if ctx.has_q {
            ctx.constants.rd + (ctx.constants.rv - ctx.constants.rd) * q_k
        } else {
            ctx.constants.rd
        };
        let rt = r_moist * t_k;
        let z_k = (self.phi_half[lj] + alph * rt) * ctx.inv_g;
        self.phi_half[lj] += rt * lnpr;

        let (hit_base, hit_ceil) =
            cloud_threshold_hits(cc, ctx.base_threshold, ctx.ceiling_threshold);
        if hit_base && self.found_base[lj] == 0 {
            self.cloud_base[lj] = z_k;
            self.cloud_base_agl[lj] = z_k - zs_j;
            self.cloud_base_p[lj] = pf_k;
            self.found_base[lj] = 1;
        }
        if hit_ceil && self.found_ceil[lj] == 0 {
            self.ceiling[lj] = z_k;
            self.ceiling_agl[lj] = z_k - zs_j;
            self.ceiling_p[lj] = pf_k;
            self.found_ceil[lj] = 1;
        }
        if self.found_base[lj] != 0 && self.found_ceil[lj] != 0 {
            self.done[lj] = 1;
            return true;
        }
        false
    }
}

impl StreamingAccumulator for StreamingCloudBaseAccumulator {
    type Output = CloudBaseResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.z_sfc.len() * 7) as u64) * 8
            + (self.found_base.len() + self.found_ceil.len()) as u64
            + self.hydro.memory_bytes()
            + self.seam.memory_bytes();
        let per_level_input_bytes =
            (2 * self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 16;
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
        self.hydro.reset();
        self.seam.reset();
        Self::mark_invalid_columns(&mut self.seam, self.hydro.ps(), &self.z_sfc);
        reset_vec_with(&mut self.cloud_base, self.ncol, f64::NAN);
        reset_vec_with(&mut self.ceiling, self.ncol, f64::NAN);
        reset_vec_with(&mut self.cloud_base_agl, self.ncol, f64::NAN);
        reset_vec_with(&mut self.ceiling_agl, self.ncol, f64::NAN);
        reset_vec_with(&mut self.cloud_base_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.ceiling_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.found_base, self.ncol, 0);
        reset_vec_with(&mut self.found_ceil, self.ncol, 0);
        self.has_q.reset();
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingCloudBaseAccumulator::finalize", true)?;
        Ok(CloudBaseResult {
            cloud_base: self.cloud_base.clone(),
            ceiling: self.ceiling.clone(),
            cloud_base_above_orography: self.cloud_base_agl.clone(),
            ceiling_above_orography: self.ceiling_agl.clone(),
            cloud_base_pressure: Some(self.cloud_base_p.clone()),
            ceiling_pressure: Some(self.ceiling_p.clone()),
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingCloudBaseAccumulator::finalize", true)?;
        let out = CloudBaseResult {
            cloud_base: take_or_clone_vec(&mut self.cloud_base, consume),
            ceiling: take_or_clone_vec(&mut self.ceiling, consume),
            cloud_base_above_orography: take_or_clone_vec(&mut self.cloud_base_agl, consume),
            ceiling_above_orography: take_or_clone_vec(&mut self.ceiling_agl, consume),
            cloud_base_pressure: Some(take_or_clone_vec(&mut self.cloud_base_p, consume)),
            ceiling_pressure: Some(take_or_clone_vec(&mut self.ceiling_p, consume)),
        };
        if consume {
            drop(std::mem::take(&mut self.found_base));
            drop(std::mem::take(&mut self.found_ceil));
            self.hydro.release_working_buffers();
            self.consumed = true;
        }
        Ok(out)
    }
}

// ============================================================================
// 3. StreamingSrhAccumulator (with early exit above top_height_m)
// ============================================================================

/// Bottom-up Storm-Relative Helicity (`FPSRH`) streaming accumulator with early exit.
#[derive(Debug, Clone)]
pub struct StreamingSrhAccumulator {
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    storm_u: Vec<f64>,
    storm_v: Vec<f64>,
    orog: Vec<f64>,
    hydro: HydrostaticStreamState,
    seam: ChunkSeamState,
    srh: Vec<f64>,
    has_invalid_surface: bool,
    has_q: OptionalPresenceLock,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingSrhAccumulator {
    /// Initialize a bottom-up Storm-Relative Helicity (`FPSRH`) accumulator up to `top_height_m` AGL.
    ///
    /// Requires per-column storm-motion vectors `(storm_u, storm_v)` of length `ps.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: Option<&[f64]>,
        top_height_m: f64,
        storm_u: &[f64],
        storm_v: &[f64],
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        if !top_height_m.is_finite() || top_height_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "top_height_m must be positive and finite, got {top_height_m}"
            )));
        }
        let ncol = ps.len();
        let nlev_ab = ak.len().saturating_sub(1);
        if ncol == 0 || nlev_ab < 2 {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingSrhAccumulator requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev_ab})"
            )));
        }
        if storm_u.len() != ncol || storm_v.len() != ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("storm_u/v len {ncol}"),
                actual: format!("{}, {}", storm_u.len(), storm_v.len()),
            });
        }
        let orog_v = match orog {
            Some(o) => o.to_vec(),
            None => vec![0.0; ncol],
        };
        let hydro =
            HydrostaticStreamState::new_hybrid_tolerant(ak, bk, ps, Some(&orog_v), constants)?;
        let nlev = hydro.nlev();
        let mut seam =
            ChunkSeamState::new(ncol, nlev, 1, 2, weather_seam_dir(&hydro), true)?.with_half_seam();
        let mut srh = vec![0.0; ncol];
        let has_invalid_surface =
            hydro.has_invalid_ps() || orog.is_some_and(|o| o.iter().any(|v| !v.is_finite()));
        if has_invalid_surface {
            Self::mark_invalid_columns(&mut seam, &mut srh, hydro.ps(), &orog_v);
        }
        Ok(Self {
            ncol,
            nlev,
            top_height_m,
            mode: StormMotionMode::Explicit,
            storm_u: storm_u.to_vec(),
            storm_v: storm_v.to_vec(),
            orog: orog_v,
            hydro,
            seam,
            srh,
            has_invalid_surface,
            has_q: OptionalPresenceLock::new(),
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)`. Returns `Ok(true)` when all columns
    /// exceed `top_height_m` AGL (early exit).
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: &[T],
        v_chunk: &[T],
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(u_chunk),
            T::as_float_slice(v_chunk),
            T::as_float_slice(t_chunk),
            q_chunk.map(T::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)` using per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSliceIn<'_>,
        v_chunk: FloatSliceIn<'_>,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(u_chunk),
            FloatSlice::from(v_chunk),
            FloatSlice::from(t_chunk),
            q_chunk.map(FloatSlice::from),
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSlice<'_>,
        v_chunk: FloatSlice<'_>,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            Some(&self.hydro),
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "chunk len",
            u_chunk.len(),
            &[
                Some(v_chunk.len()),
                Some(t_chunk.len()),
                q_chunk.map(FloatSlice::len),
            ],
        )?;
        let has_q = q_chunk.is_some();
        self.has_q
            .validate(has_q, "q_chunk", "StreamingSrhAccumulator")?;

        let ncol = self.ncol;
        let nlev = self.nlev;
        let top_height_m = self.top_height_m;
        let has_prev = self.seam.populated_levels > 0;
        let Self {
            storm_u,
            storm_v,
            orog,
            hydro,
            seam,
            srh,
            ..
        } = self;

        let hparts = hydro.update_parts_mut();
        let constants = hparts.constants;
        let top_pressure = constants.effective_top_pressure();
        let rg = constants.g;
        let ak = hparts.ak;
        let bk = hparts.bk;
        let ps = hparts.ps;
        let reversed = hparts.reversed;
        let has_zero_top = hparts.has_zero_top;

        let sm = seam.split_mut();
        let (prev_u, prev_v) = sm.field_seams.split_at_mut(ncol);
        let prev_v = &mut prev_v[..ncol];
        let prev_phi = &mut sm.half_seam[..ncol];
        let ctx = SrhStepCtx {
            nlev,
            reversed,
            has_q: q_chunk.is_some(),
            has_zero_top,
            top_pressure,
            rg,
            constants,
        };

        let newly_done = SrhTile {
            phi_half: hparts.phi_half,
            srh,
            prev_u,
            prev_v,
            prev_phi,
            done: sm.done,
        }
        .dispatch(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut tile_done = 0usize;
                for lj in 0..tile_cols {
                    if tile.done[lj] != 0 {
                        continue;
                    }
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let z_thresh = top_height_m * rg + orog[j];
                    let cu = storm_u[j];
                    let cv = storm_v[j];
                    let off = j * chunk_levels;
                    for step in 0..chunk_levels {
                        let lk = chunk_level_index(step, chunk_levels, reversed);
                        let k_glob = k_start + lk;
                        let can_pair = (has_prev || step > 0)
                            && if reversed {
                                k_glob > 0
                            } else {
                                k_glob < nlev - 1
                            };
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let uk = u_chunk.get_f64(off + lk);
                        let vk = v_chunk.get_f64(off + lk);
                        let tk = t_chunk.get_f64(off + lk);
                        let qk = q_chunk.map_or(0.0, |q| q.get_f64(off + lk));
                        if tile.step_col(
                            lj,
                            &ctx,
                            (k_glob, can_pair),
                            (p0, p1),
                            (z_thresh, cu, cv),
                            (uk, vk, tk, qk),
                        ) {
                            tile_done += 1;
                            break;
                        }
                    }
                }
                tile_done
            },
            &|o, col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut active_cols = tile.done.iter().filter(|&&d| d == 0).count();
                if active_cols == 0 {
                    return 0;
                }
                let global_col_start = o * n_inner + col_start;
                let ps_row = &ps[global_col_start..global_col_start + tile_cols];
                let orog_row = &orog[global_col_start..global_col_start + tile_cols];
                let cu_row = &storm_u[global_col_start..global_col_start + tile_cols];
                let cv_row = &storm_v[global_col_start..global_col_start + tile_cols];
                let mut u_scratch = RowBuf::new();
                let mut v_scratch = RowBuf::new();
                let mut t_scratch = RowBuf::new();
                let mut q_scratch = RowBuf::new();
                let mut tile_done = 0usize;
                for step in 0..chunk_levels {
                    if active_cols == 0 {
                        break;
                    }
                    let lk = chunk_level_index(step, chunk_levels, reversed);
                    let k_glob = k_start + lk;
                    let can_pair = (has_prev || step > 0)
                        && if reversed {
                            k_glob > 0
                        } else {
                            k_glob < nlev - 1
                        };
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let u_row = u_chunk.read_slice_f64(row_off, tile_cols, &mut u_scratch);
                    let v_row = v_chunk.read_slice_f64(row_off, tile_cols, &mut v_scratch);
                    let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_scratch);
                    let q_row =
                        q_chunk.map(|q| q.read_slice_f64(row_off, tile_cols, &mut q_scratch));
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let p0 = a0 + b0 * ps_j;
                        let p1 = a1 + b1 * ps_j;
                        let z_thresh = top_height_m * rg + orog_row[lj];
                        let uk = u_row[lj];
                        let vk = v_row[lj];
                        let tk = t_row[lj];
                        let qk = q_row.map_or(0.0, |q| q[lj]);
                        if tile.step_col(
                            lj,
                            &ctx,
                            (k_glob, can_pair),
                            (p0, p1),
                            (z_thresh, cu_row[lj], cv_row[lj]),
                            (uk, vk, tk, qk),
                        ) {
                            tile_done += 1;
                            active_cols -= 1;
                        }
                    }
                }
                tile_done
            },
        );
        *sm.done_count += newly_done;
        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        let all_done = seam.is_all_done();
        self.has_q.commit(has_q);
        Ok(all_done)
    }

    fn mark_invalid_columns(seam: &mut ChunkSeamState, srh: &mut [f64], ps: &[f64], orog: &[f64]) {
        let sm = seam.split_mut();
        for (j, (&p, &o)) in ps.iter().zip(orog.iter()).enumerate() {
            if is_invalid_surface_col(p, o) {
                srh[j] = f64::NAN;
                sm.done[j] = 1;
                *sm.done_count += 1;
            }
        }
    }
}

define_weather_tile!(SrhTile, {
    phi_half: f64,
    srh: f64,
    prev_u: f64,
    prev_v: f64,
    prev_phi: f64,
    done: u8,
});

struct SrhStepCtx {
    nlev: usize,
    reversed: bool,
    has_q: bool,
    has_zero_top: bool,
    top_pressure: f64,
    rg: f64,
    constants: ThermodynamicConstants,
}

impl SrhTile<'_> {
    #[inline(never)]
    fn step_col(
        &mut self,
        lj: usize,
        ctx: &SrhStepCtx,
        k_info: (usize, bool),
        p_pair: (f64, f64),
        storm: (f64, f64, f64),
        uvtq: (f64, f64, f64, f64),
    ) -> bool {
        let (k_glob, can_pair) = k_info;
        let (p0, p1) = p_pair;
        let (z_thresh, cu, cv) = storm;
        let (uk, vk, tk, qk) = uvtq;
        let ((pt, pb), is_top) =
            ordered_hybrid_layer_pressures(p0, p1, k_glob, ctx.nlev, ctx.reversed);
        let (lnpr, alph) =
            eval_gphpre_layer_fast(pt, pb, is_top, ctx.has_zero_top, ctx.top_pressure);
        let r_moist = if ctx.has_q {
            ctx.constants.rd + (ctx.constants.rv - ctx.constants.rd) * qk
        } else {
            ctx.constants.rd
        };
        let rt = r_moist * tk;
        let phi_f = self.phi_half[lj] + alph * rt;
        self.phi_half[lj] += rt * lnpr;

        if !can_pair {
            if !phi_f.is_finite() || !z_thresh.is_finite() {
                self.srh[lj] = f64::NAN;
                self.done[lj] = 1;
                return true;
            }
            if phi_f > z_thresh {
                self.done[lj] = 1;
                return true;
            }
        } else {
            if !self.prev_phi[lj].is_finite() || !z_thresh.is_finite() {
                self.srh[lj] = f64::NAN;
                self.done[lj] = 1;
                return true;
            }
            // Exact match to `fpsrh_col_with_tc`: `mask = 1 if prev_phi <= z_thresh else 0`
            if self.prev_phi[lj] <= z_thresh {
                if !phi_f.is_finite() {
                    self.srh[lj] = f64::NAN;
                    self.done[lj] = 1;
                    return true;
                }
                let dz = (phi_f - self.prev_phi[lj]) / ctx.rg;
                if dz.abs() > 0.0 {
                    let dudz = (uk - self.prev_u[lj]) / dz;
                    let dvdz = (vk - self.prev_v[lj]) / dz;
                    self.srh[lj] +=
                        ((self.prev_v[lj] - cv) * dudz - (self.prev_u[lj] - cu) * dvdz) * dz;
                }
                if phi_f > z_thresh {
                    self.done[lj] = 1;
                    return true;
                }
            } else {
                self.done[lj] = 1;
                return true;
            }
        }
        self.prev_u[lj] = uk;
        self.prev_v[lj] = vk;
        self.prev_phi[lj] = phi_f;
        false
    }
}

#[inline(always)]
fn clamp_finite_nonneg(q: f64) -> f64 {
    if q.is_finite() && q > 0.0 {
        q
    } else {
        0.0
    }
}

impl StreamingAccumulator for StreamingSrhAccumulator {
    type Output = SrhResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes =
            ((self.srh.len() + self.storm_u.len() + self.storm_v.len() + self.orog.len()) as u64)
                * 8
                + self.hydro.memory_bytes()
                + self.seam.memory_bytes();
        let per_level_input_bytes =
            (3 * self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 16;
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
        self.hydro.reset();
        self.seam.reset();
        reset_vec_with(&mut self.srh, self.ncol, 0.0);
        if self.has_invalid_surface {
            Self::mark_invalid_columns(&mut self.seam, &mut self.srh, self.hydro.ps(), &self.orog);
        }
        self.has_q.reset();
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingSrhAccumulator::finalize", true)?;
        let _ = self.mode;
        Ok(SrhResult {
            srh: self.srh.clone(),
            storm_u: self.storm_u.clone(),
            storm_v: self.storm_v.clone(),
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingSrhAccumulator::finalize", true)?;
        let _ = self.mode;
        let out = SrhResult {
            srh: take_or_clone_vec(&mut self.srh, consume),
            storm_u: self.storm_u.clone(),
            storm_v: self.storm_v.clone(),
        };
        if consume {
            self.hydro.release_working_buffers();
            self.consumed = true;
        }
        Ok(out)
    }
}

// ============================================================================
// 4–7. Streaming PBL/Severe-Weather Accumulators with Early Exit:
//      WindGust, PrecipitationType, CapeCin, Tropopause
// ============================================================================

/// Optional OpenIFS `SPPGUST` surface/turbulence fields and scaling parameters
/// for [`StreamingWindGustAccumulator`].
#[derive(Debug, Clone, Copy)]
pub struct WindGustOptions<'a> {
    /// Friction velocity `u*` [m s-1].
    pub u_star: Option<&'a [f64]>,
    /// Aerodynamic surface roughness length `z0` \[m\].
    pub roughness_length: Option<&'a [f64]>,
    /// Obukhov length `L` \[m\].
    pub obukhov_length: Option<&'a [f64]>,
    /// 2 m air temperature \[K\] (must be paired with `t_skin` if supplied).
    pub t2m: Option<&'a [f64]>,
    /// Skin / surface temperature \[K\] (must be paired with `t2m` if supplied).
    pub t_skin: Option<&'a [f64]>,
    /// Convective precipitation [kg m-2 / m] gating the 850–950 hPa downdraft boost.
    pub convective_precip: Option<&'a [f64]>,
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
    /// Optional custom [`ThermodynamicConstants`].
    pub constants: Option<&'a ThermodynamicConstants>,
    /// von Karman constant `kappa` (default `0.4`).
    pub von_karman: f64,
    /// Optional full [`WindGustConfig`] override (supersedes scalar option fields when provided).
    pub config: Option<WindGustConfig>,
}

impl Default for WindGustOptions<'_> {
    fn default() -> Self {
        Self {
            u_star: None,
            roughness_length: None,
            obukhov_length: None,
            t2m: None,
            t_skin: None,
            convective_precip: None,
            c_ugn: 7.71,
            c_conv: 0.3,
            pbl_height: 1000.0,
            default_roughness: 0.03,
            conv_precip_threshold: 0.0,
            conv_precip_scale: 0.0,
            constants: None,
            von_karman: 0.4,
            config: None,
        }
    }
}

fn validate_hybrid_half_pressures(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
) -> Result<(Option<(f64, f64)>, bool, bool)> {
    let nlev = ak.len().saturating_sub(1);
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let (range, has_invalid) = finite_positive_surface_pressure_range(ps, ps.len())?;
    let reversed = if let Some((ps_min, ps_max)) = range {
        validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?
    } else if !ps.is_empty() {
        validate_hybrid_monotonicity_range(ak, bk, nlev, 101_325.0, 101_325.0)?
    } else {
        false
    };
    Ok((range, has_invalid, reversed))
}

fn mark_invalid_ps_columns(seam: &mut ChunkSeamState, ps: &[f64]) {
    let sm = seam.split_mut();
    for (j, &p) in ps.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            sm.done[j] = 1;
            *sm.done_count += 1;
        }
    }
}

/// Bottom-up PBL & 850/950 hPa wind-gust accumulator (`SPPGUST`) with early exit above 850 hPa.
#[derive(Debug, Clone)]
pub struct StreamingWindGustAccumulator {
    ncol: usize,
    nlev: usize,
    ak: Vec<f64>,
    bk: Vec<f64>,
    ps: Vec<f64>,
    reversed: bool,
    seam: ChunkSeamState,
    u10: Vec<f64>,
    v10: Vec<f64>,
    u_star: Option<Vec<f64>>,
    roughness_length: Option<Vec<f64>>,
    obukhov_length: Option<Vec<f64>>,
    t2m: Option<Vec<f64>>,
    t_skin: Option<Vec<f64>>,
    convective_precip: Option<Vec<f64>>,
    u950: Vec<f64>,
    v950: Vec<f64>,
    u850: Vec<f64>,
    v850: Vec<f64>,
    got_950: Vec<u8>,
    got_850: Vec<u8>,
    has_invalid_ps: bool,
    config: WindGustConfig,
    thermo: CustomThermo,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingWindGustAccumulator {
    /// Initialize a bottom-up `SPPGUST` wind-gust accumulator with full surface turbulence options.
    pub fn new_hybrid_with_options(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        u10: &[f64],
        v10: &[f64],
        options: WindGustOptions<'_>,
        input_itemsize: usize,
    ) -> Result<Self> {
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev == 0 || ncol == 0 || ak.len() != bk.len() || u10.len() != ncol || v10.len() != ncol
        {
            return Err(FullposError::InvalidArgument(
                "invalid dimensions for StreamingWindGustAccumulator".to_string(),
            ));
        }
        let (_, has_invalid_ps, reversed) = validate_hybrid_half_pressures(ak, bk, ps)?;
        for (opt, name) in [
            (options.u_star, "u_star"),
            (options.roughness_length, "roughness_length"),
            (options.obukhov_length, "obukhov_length"),
            (options.t2m, "t2m"),
            (options.t_skin, "t_skin"),
            (options.convective_precip, "convective_precip"),
        ] {
            if let Some(s) = opt {
                if s.len() != ncol {
                    return Err(FullposError::dim_mismatch(
                        format!("{name} length {ncol}"),
                        s.len().to_string(),
                    ));
                }
            }
        }
        let config = options.config.unwrap_or_else(|| WindGustConfig {
            c_ugn: options.c_ugn,
            c_conv: options.c_conv,
            pbl_height: options.pbl_height,
            default_roughness: options.default_roughness,
            conv_precip_threshold: options.conv_precip_threshold,
            conv_precip_scale: options.conv_precip_scale,
            von_karman: options.von_karman,
            ..WindGustConfig::default()
        });
        validate_wind_gust_config(&config, options.t2m.is_some(), options.t_skin.is_some())?;
        let thermo = resolve_custom_thermo(options.constants)?;
        let dir = if reversed {
            StreamDirection::TopDown
        } else {
            StreamDirection::BottomUp
        };
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 2, dir, true)?;
        seam.fill_nan();
        if has_invalid_ps {
            mark_invalid_ps_columns(&mut seam, ps);
        }
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            reversed,
            seam,
            u10: u10.to_vec(),
            v10: v10.to_vec(),
            u_star: options.u_star.map(<[f64]>::to_vec),
            roughness_length: options.roughness_length.map(<[f64]>::to_vec),
            obukhov_length: options.obukhov_length.map(<[f64]>::to_vec),
            t2m: options.t2m.map(<[f64]>::to_vec),
            t_skin: options.t_skin.map(<[f64]>::to_vec),
            convective_precip: options.convective_precip.map(<[f64]>::to_vec),
            u950: vec![f64::NAN; ncol],
            v950: vec![f64::NAN; ncol],
            u850: vec![f64::NAN; ncol],
            v850: vec![f64::NAN; ncol],
            got_950: vec![0; ncol],
            got_850: vec![0; ncol],
            has_invalid_ps,
            config,
            thermo,
            input_itemsize,
            consumed: false,
        })
    }

    /// Initialize a bottom-up `SPPGUST` wind-gust accumulator with default surface options.
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        u10: &[f64],
        v10: &[f64],
        c_conv: f64,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_hybrid_with_options(
            ak,
            bk,
            ps,
            u10,
            v10,
            WindGustOptions {
                c_conv,
                ..Default::default()
            },
            input_itemsize,
        )
    }

    /// Ingest bottom-up `(u, v)` chunks `[k_start, k_stop)`. Returns `Ok(true)` once all
    /// columns pass `850 hPa` (early exit).
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: &[T],
        v_chunk: &[T],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(u_chunk),
            T::as_float_slice(v_chunk),
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up `(u, v)` chunks `[k_start, k_stop)` using per-field borrowed `f32`/`f64` slices.
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSliceIn<'_>,
        v_chunk: FloatSliceIn<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(u_chunk),
            FloatSlice::from(v_chunk),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSlice<'_>,
        v_chunk: FloatSlice<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            None,
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "chunk len",
            u_chunk.len(),
            &[Some(v_chunk.len())],
        )?;
        let ncol = self.ncol;
        let reversed = self.reversed;
        let p_low = self.config.shear_low_pressure_pa;
        let p_high = self.config.shear_high_pressure_pa;
        let Self {
            ak,
            bk,
            ps,
            seam,
            u950,
            v950,
            u850,
            v850,
            got_950,
            got_850,
            ..
        } = self;
        let sm = seam.split_mut();
        let prev_p = &mut sm.coord_seam[..ncol];
        let (prev_u, prev_v) = sm.field_seams.split_at_mut(ncol);
        let prev_v = &mut prev_v[..ncol];

        let newly_done = WindGustTile {
            prev_p,
            prev_u,
            prev_v,
            u950,
            v950,
            u850,
            v850,
            got_950,
            got_850,
            done: sm.done,
        }
        .dispatch(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut tile_done = 0usize;
                for lj in 0..tile_cols {
                    if tile.done[lj] != 0 {
                        continue;
                    }
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let off = j * chunk_levels;
                    for step in 0..chunk_levels {
                        let lk = chunk_level_index(step, chunk_levels, reversed);
                        let k_glob = k_start + lk;
                        let pf = 0.5
                            * (ak[k_glob]
                                + bk[k_glob] * ps_j
                                + ak[k_glob + 1]
                                + bk[k_glob + 1] * ps_j);
                        let uk = u_chunk.get_f64(off + lk);
                        let vk = v_chunk.get_f64(off + lk);
                        if tile.step_col(lj, pf, uk, vk, p_low, p_high) {
                            tile_done += 1;
                            break;
                        }
                    }
                }
                tile_done
            },
            &|o, col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut active_cols = tile.done.iter().filter(|&&d| d == 0).count();
                if active_cols == 0 {
                    return 0;
                }
                let global_col_start = o * n_inner + col_start;
                let ps_row = &ps[global_col_start..global_col_start + tile_cols];
                let mut u_scratch = RowBuf::new();
                let mut v_scratch = RowBuf::new();
                let mut tile_done = 0usize;
                for step in 0..chunk_levels {
                    if active_cols == 0 {
                        break;
                    }
                    let lk = chunk_level_index(step, chunk_levels, reversed);
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let u_row = u_chunk.read_slice_f64(row_off, tile_cols, &mut u_scratch);
                    let v_row = v_chunk.read_slice_f64(row_off, tile_cols, &mut v_scratch);
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let pf = 0.5 * (a0 + b0 * ps_j + a1 + b1 * ps_j);
                        if tile.step_col(lj, pf, u_row[lj], v_row[lj], p_low, p_high) {
                            tile_done += 1;
                            active_cols -= 1;
                        }
                    }
                }
                tile_done
            },
        );
        *sm.done_count += newly_done;
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(seam.is_all_done())
    }
}

define_weather_tile!(WindGustTile, {
    prev_p: f64,
    prev_u: f64,
    prev_v: f64,
    u950: f64,
    v950: f64,
    u850: f64,
    v850: f64,
    got_950: u8,
    got_850: u8,
    done: u8,
});

impl WindGustTile<'_> {
    #[inline(never)]
    fn step_col(&mut self, lj: usize, pf: f64, uk: f64, vk: f64, p_low: f64, p_high: f64) -> bool {
        if self.got_950[lj] == 0 {
            if pf == p_low {
                self.u950[lj] = uk;
                self.v950[lj] = vk;
                self.got_950[lj] = 1;
            } else if self.prev_p[lj].is_finite() && self.prev_p[lj] >= p_low && pf <= p_low {
                if self.prev_p[lj] == p_low {
                    self.u950[lj] = self.prev_u[lj];
                    self.v950[lj] = self.prev_v[lj];
                } else {
                    let dp = pf - self.prev_p[lj];
                    let w = if dp.abs() > 0.0 {
                        (p_low - self.prev_p[lj]) / dp
                    } else {
                        0.0
                    };
                    self.u950[lj] = self.prev_u[lj] + w * (uk - self.prev_u[lj]);
                    self.v950[lj] = self.prev_v[lj] + w * (vk - self.prev_v[lj]);
                }
                self.got_950[lj] = 1;
            }
        }
        if self.got_850[lj] == 0 && pf == p_high {
            self.u850[lj] = uk;
            self.v850[lj] = vk;
            self.got_850[lj] = 1;
            self.done[lj] = 1;
            return true;
        }
        if self.prev_p[lj].is_finite() {
            let dp = pf - self.prev_p[lj];
            if self.got_850[lj] == 0 && self.prev_p[lj] >= p_high && pf <= p_high {
                if self.prev_p[lj] == p_high {
                    self.u850[lj] = self.prev_u[lj];
                    self.v850[lj] = self.prev_v[lj];
                } else {
                    let w = if dp.abs() > 0.0 {
                        (p_high - self.prev_p[lj]) / dp
                    } else {
                        0.0
                    };
                    self.u850[lj] = self.prev_u[lj] + w * (uk - self.prev_u[lj]);
                    self.v850[lj] = self.prev_v[lj] + w * (vk - self.prev_v[lj]);
                }
                self.got_850[lj] = 1;
                self.done[lj] = 1;
                return true;
            }
        }
        if pf < p_high && self.got_850[lj] == 0 {
            self.u850[lj] = uk;
            self.v850[lj] = vk;
            self.got_850[lj] = 1;
            self.done[lj] = 1;
            return true;
        }
        self.prev_p[lj] = pf;
        self.prev_u[lj] = uk;
        self.prev_v[lj] = vk;
        false
    }
}

impl StreamingWindGustAccumulator {
    fn compute_gust(&self) -> Result<Vec<f64>> {
        let mut out = crate::weather::diagnose_wind_gust_f64_with_config(
            &self.u10,
            Some(&self.v10),
            self.u_star.as_deref(),
            self.roughness_length.as_deref(),
            self.obukhov_length.as_deref(),
            self.t2m.as_deref(),
            self.t_skin.as_deref(),
            Some(&self.u850),
            Some(&self.v850),
            Some(&self.u950),
            Some(&self.v950),
            self.convective_precip.as_deref(),
            &self.config,
            self.thermo,
        )?;
        if self.has_invalid_ps {
            for (j, &p) in self.ps.iter().enumerate() {
                if !p.is_finite() || p <= 0.0 {
                    out[j] = f64::NAN;
                }
            }
        }
        Ok(out)
    }
}

impl StreamingAccumulator for StreamingWindGustAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let opt_2d = usize::from(self.u_star.is_some())
            + usize::from(self.roughness_length.is_some())
            + usize::from(self.obukhov_length.is_some())
            + usize::from(self.t2m.is_some())
            + usize::from(self.t_skin.is_some())
            + usize::from(self.convective_precip.is_some());
        let state_bytes = ((self.ncol * (9 + opt_2d)) as u64) * 8
            + (self.got_950.len() + self.got_850.len()) as u64
            + self.seam.memory_bytes();
        let per_level_input_bytes =
            (2 * self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 16;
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
        self.seam.reset();
        self.seam.fill_nan();
        if self.has_invalid_ps {
            mark_invalid_ps_columns(&mut self.seam, &self.ps);
        }
        reset_vec_with(&mut self.u950, self.ncol, f64::NAN);
        reset_vec_with(&mut self.v950, self.ncol, f64::NAN);
        reset_vec_with(&mut self.u850, self.ncol, f64::NAN);
        reset_vec_with(&mut self.v850, self.ncol, f64::NAN);
        reset_vec_with(&mut self.got_950, self.ncol, 0);
        reset_vec_with(&mut self.got_850, self.ncol, 0);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingWindGustAccumulator::finalize", true)?;
        self.compute_gust()
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingWindGustAccumulator::finalize", true)?;
        let out = self.compute_gust()?;
        if consume {
            drop(std::mem::take(&mut self.u950));
            drop(std::mem::take(&mut self.v950));
            drop(std::mem::take(&mut self.u850));
            drop(std::mem::take(&mut self.v850));
            drop(std::mem::take(&mut self.got_950));
            drop(std::mem::take(&mut self.got_850));
            self.consumed = true;
        }
        Ok(out)
    }
}

/// Optional physical configuration and surface inputs for [`StreamingPrecipitationTypeAccumulator`].
#[derive(Debug, Clone, Copy)]
pub struct PtypeOptions<'a> {
    pub top_pressure_pa: f64,
    pub constants: Option<&'a ThermodynamicConstants>,
    pub thresholds: Option<PtypeThresholds>,
    pub t_sfc: Option<&'a [f64]>,
    pub use_wet_bulb: bool,
    pub precip_threshold: f64,
}

impl Default for PtypeOptions<'_> {
    fn default() -> Self {
        Self {
            top_pressure_pa: 0.0,
            constants: None,
            thresholds: None,
            t_sfc: None,
            use_wet_bulb: false,
            precip_threshold: 0.0,
        }
    }
}

/// Bottom-up precipitation type (`PTYPE` / WMO 4.201) accumulator with early exit above `top_pressure_pa`.
#[derive(Debug, Clone)]
pub struct StreamingPrecipitationTypeAccumulator {
    ncol: usize,
    nlev: usize,
    ak: Vec<f64>,
    bk: Vec<f64>,
    ps: Vec<f64>,
    reversed: bool,
    t_sfc_opt: Option<Vec<f64>>,
    top_pressure_pa: f64,
    thermo: CustomThermo,
    thresholds: PtypeThresholds,
    use_wet_bulb: bool,
    precip_threshold: f64,
    seam: ChunkSeamState,
    prev_p: Vec<f64>,
    prev_te: Vec<f64>,
    t_ground: Vec<f64>,
    pa_accum: Vec<f64>,
    na_sfc_cold: Vec<f64>,
    t_warm_max: Vec<f64>,
    flags: Vec<u8>,
    ptype: Vec<f64>,
    has_q: OptionalPresenceLock,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingPrecipitationTypeAccumulator {
    /// Initialize a bottom-up WMO 4.201 precipitation-type accumulator with full physical options.
    pub fn new_hybrid_with_options(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        options: PtypeOptions<'_>,
        input_itemsize: usize,
    ) -> Result<Self> {
        let constants = options.constants.copied().unwrap_or_default();
        constants.validate()?;
        let thermo = resolve_custom_thermo(Some(&constants))?;
        let thresholds = options.thresholds.unwrap_or_default();
        thresholds.validate()?;
        validate_top_pressure_pa(options.top_pressure_pa)?;
        if !options.precip_threshold.is_finite() {
            return Err(FullposError::InvalidArgument(
                "precip_threshold must be finite".to_string(),
            ));
        }
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if ncol == 0 || nlev < 2 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(format!(
                "invalid ak/bk or ps for StreamingPrecipitationTypeAccumulator (requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev}))"
            )));
        }
        let (_, _, reversed) = validate_hybrid_half_pressures(ak, bk, ps)?;
        let t_sfc_opt = if let Some(ts) = options.t_sfc {
            if ts.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("t_sfc len {ncol}"),
                    actual: ts.len().to_string(),
                });
            }
            Some(ts.to_vec())
        } else {
            None
        };
        let dir = if reversed {
            StreamDirection::TopDown
        } else {
            StreamDirection::BottomUp
        };
        let seam = ChunkSeamState::new(ncol, nlev, 0, 0, dir, true)?;
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            reversed,
            t_sfc_opt,
            top_pressure_pa: options.top_pressure_pa,
            thermo,
            thresholds,
            use_wet_bulb: options.use_wet_bulb,
            precip_threshold: options.precip_threshold,
            seam,
            prev_p: vec![f64::NAN; ncol],
            prev_te: vec![f64::NAN; ncol],
            t_ground: vec![f64::NAN; ncol],
            pa_accum: vec![0.0; ncol],
            na_sfc_cold: vec![0.0; ncol],
            t_warm_max: vec![f64::NEG_INFINITY; ncol],
            flags: vec![0; ncol],
            ptype: vec![0.0; ncol],
            has_q: OptionalPresenceLock::new(),
            input_itemsize,
            consumed: false,
        })
    }

    /// Initialize a bottom-up WMO 4.201 precipitation-type accumulator bounded aloft at `top_pressure_pa`.
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        top_pressure_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_hybrid_with_options(
            ak,
            bk,
            ps,
            PtypeOptions {
                top_pressure_pa,
                constants: Some(&constants),
                thresholds: Some(PtypeThresholds::default()),
                ..PtypeOptions::default()
            },
            input_itemsize,
        )
    }

    /// Initialize a bottom-up WMO 4.201 precipitation-type accumulator with custom melting thresholds.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_with_thresholds(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        top_pressure_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
        t_melt: Option<f64>,
        warm_nose_offset: f64,
    ) -> Result<Self> {
        let mut thresholds = PtypeThresholds::default();
        thresholds.apply_legacy_overrides(t_melt, Some(warm_nose_offset))?;
        Self::new_hybrid_with_options(
            ak,
            bk,
            ps,
            PtypeOptions {
                top_pressure_pa,
                constants: Some(&constants),
                thresholds: Some(thresholds),
                ..PtypeOptions::default()
            },
            input_itemsize,
        )
    }

    /// Ingest bottom-up temperature chunk `[k_start, k_stop)` of layout `(n_outer, chunk_levels, n_inner)`.
    ///
    /// Dry columns (`precip_rate <= precip_threshold`) and columns completing early are marked done;
    /// returns `Ok(true)` once every column has finished so callers can skip upper chunks.
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        precip_rate: Option<&[f64]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_with_humidity::<T>(
            k_start,
            k_stop,
            t_chunk,
            None,
            precip_rate,
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up temperature and optional specific humidity chunks `[k_start, k_stop)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk_with_humidity<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        precip_rate: Option<&[f64]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(t_chunk),
            q_chunk.map(T::as_float_slice),
            precip_rate,
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up temperature and optional specific humidity chunks `[k_start, k_stop)`
    /// using per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: Option<FloatSliceIn<'_>>,
        precip_rate: Option<&[f64]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(t_chunk),
            q_chunk.map(FloatSlice::from),
            precip_rate,
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        precip_rate: Option<&[f64]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            None,
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "t_chunk len",
            t_chunk.len(),
            &[q_chunk.map(FloatSlice::len)],
        )?;
        if precip_rate.is_some_and(|pr| pr.len() != self.ncol) {
            return Err(FullposError::DimensionMismatch {
                expected: format!("precip_rate len {}", self.ncol),
                actual: precip_rate.map_or(0, <[f64]>::len).to_string(),
            });
        }
        let has_q = q_chunk.is_some();
        self.has_q
            .validate(has_q, "q_chunk", "StreamingPrecipitationTypeAccumulator")?;
        let ncol = self.ncol;
        let nlev = self.nlev;
        let top_pressure_pa = self.top_pressure_pa;
        let precip_threshold = self.precip_threshold;
        let active_wb = self.use_wet_bulb && q_chunk.is_some();
        let ctx = PrecipTypeStepCtx {
            nlev,
            reversed: self.reversed,
            top_pressure_pa,
            thermo: self.thermo,
            thresholds: self.thresholds,
        };
        let Self {
            ak,
            bk,
            ps,
            t_sfc_opt,
            seam,
            prev_p,
            prev_te,
            t_ground,
            pa_accum,
            na_sfc_cold,
            t_warm_max,
            flags,
            ptype,
            ..
        } = self;
        let ts_slice = t_sfc_opt.as_deref();
        let sm = seam.split_mut();

        let newly_done = PrecipTypeTile {
            prev_p,
            prev_te,
            t_ground,
            pa_accum,
            na_sfc_cold,
            t_warm_max,
            flags,
            ptype,
            done: sm.done,
        }
        .dispatch(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                if active_wb {
                    tile.run_1d::<true>(
                        col_start,
                        k_start,
                        chunk_levels,
                        nlev,
                        ak,
                        bk,
                        ps,
                        ts_slice,
                        precip_rate,
                        precip_threshold,
                        t_chunk,
                        q_chunk,
                        &ctx,
                    )
                } else {
                    tile.run_1d::<false>(
                        col_start,
                        k_start,
                        chunk_levels,
                        nlev,
                        ak,
                        bk,
                        ps,
                        ts_slice,
                        precip_rate,
                        precip_threshold,
                        t_chunk,
                        None,
                        &ctx,
                    )
                }
            },
            &|o, col_start, mut tile| {
                if active_wb {
                    tile.run_strided::<true>(
                        o,
                        col_start,
                        k_start,
                        chunk_levels,
                        nlev,
                        n_inner,
                        ak,
                        bk,
                        ps,
                        ts_slice,
                        precip_rate,
                        precip_threshold,
                        t_chunk,
                        q_chunk,
                        &ctx,
                    )
                } else {
                    tile.run_strided::<false>(
                        o,
                        col_start,
                        k_start,
                        chunk_levels,
                        nlev,
                        n_inner,
                        ak,
                        bk,
                        ps,
                        ts_slice,
                        precip_rate,
                        precip_threshold,
                        t_chunk,
                        None,
                        &ctx,
                    )
                }
            },
        );
        *sm.done_count += newly_done;
        seam.commit_chunk_range(k_start, k_stop, 0)?;
        let all_done = seam.is_all_done();
        self.has_q.commit(has_q);
        Ok(all_done)
    }
}

define_weather_tile!(PrecipTypeTile, {
    prev_p: f64,
    prev_te: f64,
    t_ground: f64,
    pa_accum: f64,
    na_sfc_cold: f64,
    t_warm_max: f64,
    flags: u8,
    ptype: f64,
    done: u8,
});

struct PrecipTypeStepCtx {
    nlev: usize,
    reversed: bool,
    top_pressure_pa: f64,
    thermo: CustomThermo,
    thresholds: PtypeThresholds,
}

impl PrecipTypeTile<'_> {
    #[inline(always)]
    fn resolve_dry_or_invalid(&mut self, lj: usize) -> bool {
        self.ptype[lj] = 0.0;
        self.flags[lj] |= PTYPE_FLAG_RESOLVED;
        self.done[lj] = 1;
        true
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_1d<const USE_WET_BULB: bool>(
        &mut self,
        col_start: usize,
        k_start: usize,
        chunk_levels: usize,
        _nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        ts_slice: Option<&[f64]>,
        precip_rate: Option<&[f64]>,
        precip_threshold: f64,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        ctx: &PrecipTypeStepCtx,
    ) -> usize {
        let tile_cols = self.done.len();
        let mut tile_done = 0usize;
        for lj in 0..tile_cols {
            if self.done[lj] != 0 {
                continue;
            }
            let j = col_start + lj;
            let is_dry =
                precip_rate.is_some_and(|pr| !pr[j].is_finite() || pr[j] <= precip_threshold);
            let ps_j = ps[j];
            if is_dry || !ps_j.is_finite() || ps_j <= 0.0 {
                self.resolve_dry_or_invalid(lj);
                tile_done += 1;
                continue;
            }
            let ts_j = ts_slice.map(|s| s[j]);
            let off = j * chunk_levels;
            for step in 0..chunk_levels {
                let lk = chunk_level_index(step, chunk_levels, ctx.reversed);
                let k_glob = k_start + lk;
                let pb = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                let pf = 0.5 * (ak[k_glob] + bk[k_glob] * ps_j + pb);
                let tk = t_chunk.get_f64(off + lk);
                let qk = if USE_WET_BULB {
                    q_chunk.map(|qc| qc.get_f64(off + lk))
                } else {
                    None
                };
                if self.step_col::<USE_WET_BULB>(lj, ctx, k_glob, pf, tk, qk, ts_j) {
                    tile_done += 1;
                    break;
                }
            }
        }
        tile_done
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_strided<const USE_WET_BULB: bool>(
        &mut self,
        o: usize,
        col_start: usize,
        k_start: usize,
        chunk_levels: usize,
        _nlev: usize,
        n_inner: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        ts_slice: Option<&[f64]>,
        precip_rate: Option<&[f64]>,
        precip_threshold: f64,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        ctx: &PrecipTypeStepCtx,
    ) -> usize {
        let tile_cols = self.done.len();
        let global_col_start = o * n_inner + col_start;
        let mut tile_done = 0usize;
        let ps_row = &ps[global_col_start..global_col_start + tile_cols];
        let pr_row = precip_rate.map(|pr| &pr[global_col_start..global_col_start + tile_cols]);
        for lj in 0..tile_cols {
            if self.done[lj] != 0 {
                continue;
            }
            let is_dry = pr_row.is_some_and(|pr| !pr[lj].is_finite() || pr[lj] <= precip_threshold);
            let ps_j = ps_row[lj];
            if is_dry || !ps_j.is_finite() || ps_j <= 0.0 {
                self.resolve_dry_or_invalid(lj);
                tile_done += 1;
            }
        }
        let mut active_cols = self.done.iter().filter(|&&d| d == 0).count();
        if active_cols == 0 {
            return tile_done;
        }
        let ts_row = ts_slice.map(|s| &s[global_col_start..global_col_start + tile_cols]);
        let mut t_scratch = RowBuf::new();
        let mut q_scratch = RowBuf::new();
        for step in 0..chunk_levels {
            if active_cols == 0 {
                break;
            }
            let lk = chunk_level_index(step, chunk_levels, ctx.reversed);
            let k_glob = k_start + lk;
            let a0 = ak[k_glob];
            let b0 = bk[k_glob];
            let a1 = ak[k_glob + 1];
            let b1 = bk[k_glob + 1];
            let row_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_scratch);
            let q_row = if USE_WET_BULB {
                q_chunk.map(|qc| qc.read_slice_f64(row_off, tile_cols, &mut q_scratch))
            } else {
                None
            };
            for lj in 0..tile_cols {
                if self.done[lj] != 0 {
                    continue;
                }
                let ps_j = ps_row[lj];
                let pf = 0.5 * (a0 + b0 * ps_j + a1 + b1 * ps_j);
                let tk = t_row[lj];
                let qk = if USE_WET_BULB {
                    q_row.as_ref().map(|r| r[lj])
                } else {
                    None
                };
                let ts_j = ts_row.map(|r| r[lj]);
                if self.step_col::<USE_WET_BULB>(lj, ctx, k_glob, pf, tk, qk, ts_j) {
                    tile_done += 1;
                    active_cols -= 1;
                }
            }
        }
        tile_done
    }

    #[inline(always)]
    fn load_state(&self, lj: usize) -> PtypeStepState {
        PtypeStepState {
            prev_p: self.prev_p[lj],
            prev_te: self.prev_te[lj],
            t_ground: self.t_ground[lj],
            pa_accum: self.pa_accum[lj],
            na_sfc_cold: self.na_sfc_cold[lj],
            t_warm_max: self.t_warm_max[lj],
            flags: self.flags[lj],
        }
    }

    #[inline(always)]
    fn store_state(&mut self, lj: usize, st: PtypeStepState) {
        self.prev_p[lj] = st.prev_p;
        self.prev_te[lj] = st.prev_te;
        self.t_ground[lj] = st.t_ground;
        self.pa_accum[lj] = st.pa_accum;
        self.na_sfc_cold[lj] = st.na_sfc_cold;
        self.t_warm_max[lj] = st.t_warm_max;
        self.flags[lj] = st.flags;
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn step_col<const USE_WET_BULB: bool>(
        &mut self,
        lj: usize,
        ctx: &PrecipTypeStepCtx,
        k_glob: usize,
        pf: f64,
        tk: f64,
        qk: Option<f64>,
        t_sfc_j: Option<f64>,
    ) -> bool {
        if !tk.is_finite() || !pf.is_finite() || pf <= 0.0 {
            return self.resolve_dry_or_invalid(lj);
        }
        let te_k = effective_ptype_temp(tk, qk, pf, USE_WET_BULB, ctx.thermo);
        if !te_k.is_finite() {
            return self.resolve_dry_or_invalid(lj);
        }

        let mut st = self.load_state(lj);
        let is_bottom = if ctx.reversed {
            k_glob == 0
        } else {
            k_glob == ctx.nlev - 1
        };
        if is_bottom || (st.flags & PTYPE_FLAG_INIT) == 0 {
            if let Some(code) = st.init_bottom(pf, te_k, t_sfc_j, &ctx.thresholds) {
                self.store_state(lj, st);
                self.ptype[lj] = code as f64;
                self.done[lj] = 1;
                return true;
            }
        } else if let Some(early) = st.step_above(pf, te_k, &ctx.thresholds, ctx.thermo.rd()) {
            self.store_state(lj, st);
            if let Some(code) = early {
                self.ptype[lj] = code as f64;
            }
            self.done[lj] = 1;
            return true;
        }
        self.store_state(lj, st);

        if pf < ctx.top_pressure_pa {
            self.done[lj] = 1;
            return true;
        }
        false
    }
}

impl StreamingAccumulator for StreamingPrecipitationTypeAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let opt_2d = usize::from(self.t_sfc_opt.is_some());
        let state_bytes = ((self.ncol * (8 + opt_2d)) as u64) * 8
            + (self.flags.len() as u64)
            + self.seam.memory_bytes();
        let n_3d = 1_u64 + u64::from(self.use_wet_bulb);
        let per_level_input_bytes =
            (n_3d * self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * (n_3d * 8);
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
        self.seam.reset();
        reset_vec_with(&mut self.prev_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.prev_te, self.ncol, f64::NAN);
        reset_vec_with(&mut self.t_ground, self.ncol, f64::NAN);
        reset_vec_with(&mut self.pa_accum, self.ncol, 0.0);
        reset_vec_with(&mut self.na_sfc_cold, self.ncol, 0.0);
        reset_vec_with(&mut self.t_warm_max, self.ncol, f64::NEG_INFINITY);
        reset_vec_with(&mut self.flags, self.ncol, 0);
        reset_vec_with(&mut self.ptype, self.ncol, 0.0);
        self.has_q.reset();
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingPrecipitationTypeAccumulator::finalize", true)?;
        let mut out = self.ptype.clone();
        self.finalize_ptype_in_place(&mut out);
        Ok(out)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingPrecipitationTypeAccumulator::finalize", true)?;
        if !consume {
            return self.finalize();
        }
        let mut out = std::mem::take(&mut self.ptype);
        self.finalize_ptype_in_place(&mut out);
        drop(std::mem::take(&mut self.prev_p));
        drop(std::mem::take(&mut self.prev_te));
        drop(std::mem::take(&mut self.t_ground));
        drop(std::mem::take(&mut self.pa_accum));
        drop(std::mem::take(&mut self.na_sfc_cold));
        drop(std::mem::take(&mut self.t_warm_max));
        drop(std::mem::take(&mut self.flags));
        self.consumed = true;
        Ok(out)
    }
}

impl StreamingPrecipitationTypeAccumulator {
    fn finalize_ptype_in_place(&self, out: &mut [f64]) {
        let thresholds = self.thresholds;
        let apply_tile = |col_start: usize, out_t: &mut [f64]| {
            for (lj, dst) in out_t.iter_mut().enumerate() {
                let j = col_start + lj;
                let fl = self.flags[j];
                if (fl & PTYPE_FLAG_RESOLVED) != 0 {
                    continue;
                }
                let st = PtypeStepState {
                    prev_p: self.prev_p[j],
                    prev_te: self.prev_te[j],
                    t_ground: self.t_ground[j],
                    pa_accum: self.pa_accum[j],
                    na_sfc_cold: self.na_sfc_cold[j],
                    t_warm_max: self.t_warm_max[j],
                    flags: fl,
                };
                *dst = st.classify(&thresholds) as f64;
            }
        };
        let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);
        par_chunks_mut(out, tile_w, should_parallelize(self.ncol), apply_tile);
    }
}

/// Bottom-up CAPE/CIN streaming accumulator with exact OpenIFS `FPCINCAPE` parity
/// and optional early exit above `top_pressure_pa`.
#[derive(Debug, Clone)]
pub struct StreamingCapeCinAccumulator {
    ncol: usize,
    nlev: usize,
    config: CapeConfig,
    bounds: CapeBounds,
    top_pressure_pa: f64,
    hydro: HydrostaticStreamState,
    seam: ChunkSeamState,
    zt: Vec<f64>,
    zqv: Vec<f64>,
    cached_zqs: Vec<f64>,
    prev_zlog: Vec<f64>,
    cape: Vec<f64>,
    cin: Vec<f64>,
    klcl: Vec<i32>,
    kfcl: Vec<i32>,
    klnb: Vec<i32>,
    iprevious_null_zrt: Vec<i32>,
    lcl_pressure: Vec<f64>,
    lfc_pressure: Vec<f64>,
    el_pressure: Vec<f64>,
    has_parcel: Vec<u8>,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingCapeCinAccumulator {
    /// Initialize a bottom-up surface-parcel CAPE/CIN accumulator integrated from surface to `top_pressure_pa`.
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: Option<&[f64]>,
        config: CapeConfig,
        top_pressure_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        let def = CapeConfig::default();
        if config.cape_type != 1 {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingCapeCinAccumulator only supports surface-parcel CAPE (cape_type=1), got {}",
                config.cape_type
            )));
        }
        if config.pentra != 0.0
            || config.ladae
            || !config.ldmul
            || !config.lneige
            || config.pmldep != def.pmldep
            || config.gcapepsd != def.gcapepsd
            || config.ncapepsd.is_some()
        {
            return Err(FullposError::InvalidArgument(
                "StreamingCapeCinAccumulator does not support entrainment (pentra/ladae), mixed-layer (pmldep/ldmul), or screen-level (lneige/gcapepsd/ncapepsd) CapeConfig overrides".to_string(),
            ));
        }
        let bounds = CapeBounds::from_runtime_config();
        bounds.validate()?;
        validate_top_pressure_pa(top_pressure_pa)?;
        let hydro = HydrostaticStreamState::new_hybrid_tolerant(ak, bk, ps, orog, constants)?;
        let ncol = hydro.ncol();
        let nlev = hydro.nlev();
        validate_cape_config(&config, nlev)?;
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, weather_seam_dir(&hydro), true)?;
        seam.fill_nan();
        let mut cape = vec![0.0; ncol];
        let mut cin = vec![0.0; ncol];
        if hydro.has_invalid_ps() {
            Self::mark_invalid_columns(&mut seam, &mut cape, &mut cin, hydro.ps());
        }
        Ok(Self {
            ncol,
            nlev,
            config,
            bounds,
            top_pressure_pa,
            hydro,
            seam,
            zt: vec![f64::NAN; ncol],
            zqv: vec![f64::NAN; ncol],
            cached_zqs: vec![f64::NAN; ncol],
            prev_zlog: vec![0.0; ncol],
            cape,
            cin,
            klcl: vec![-1; ncol],
            kfcl: vec![-1; ncol],
            klnb: vec![-1; ncol],
            iprevious_null_zrt: vec![999_999; ncol],
            lcl_pressure: vec![f64::NAN; ncol],
            lfc_pressure: vec![f64::NAN; ncol],
            el_pressure: vec![f64::NAN; ncol],
            has_parcel: vec![0; ncol],
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up `(t_chunk, q_chunk)` for `[k_start, k_stop)` in `(n_outer, chunk_levels, n_inner)` order.
    ///
    /// Returns `Ok(true)` once all columns ascend above `top_pressure_pa` (or reach `ntcvim`).
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: &[T],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(t_chunk),
            T::as_float_slice(q_chunk),
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up `(t_chunk, q_chunk)` using per-field borrowed `f32`/`f64` slices.
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: FloatSliceIn<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(t_chunk),
            FloatSlice::from(q_chunk),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSlice<'_>,
        q_chunk: FloatSlice<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            Some(&self.hydro),
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "chunk len",
            t_chunk.len(),
            &[Some(q_chunk.len())],
        )?;
        let ncol = self.ncol;
        let nlev = self.nlev;
        let top_pressure_pa = self.top_pressure_pa;
        let ntcvim = self.config.ntcvim.clamp(1, self.nlev);
        let ncapeiter = self.config.ncapeiter;
        let gcapemin = self.config.gcapemin;
        let bounds = self.bounds;
        let Self {
            hydro,
            seam,
            zt,
            zqv,
            cached_zqs,
            prev_zlog,
            cape,
            cin,
            klcl,
            kfcl,
            klnb,
            iprevious_null_zrt,
            lcl_pressure,
            lfc_pressure,
            el_pressure,
            has_parcel,
            ..
        } = self;

        let hparts = hydro.update_parts_mut();
        let thermo = hparts.constants.into_effective_custom()?;
        let foew_tmin = fast_foew_f64_with_tc(
            bounds.t_min,
            fortran_step(thermo.t_ref() - bounds.t_min),
            &thermo,
        );
        let ak = hparts.ak;
        let bk = hparts.bk;
        let ps = hparts.ps;
        let reversed = hparts.reversed;
        let sm = seam.split_mut();
        let ctx = CapeCinStepCtx {
            nlev,
            reversed,
            top_pressure_pa,
            ntcvim,
            ncapeiter,
            gcapemin,
            foew_tmin,
            bounds,
            thermo,
            ak,
            bk,
        };

        let newly_done = CapeCinTile {
            zt,
            zqv,
            cached_zqs,
            prev_zlog,
            cape,
            cin,
            klcl,
            kfcl,
            klnb,
            iprevious_null_zrt,
            lcl_pressure,
            lfc_pressure,
            el_pressure,
            has_parcel,
            done: sm.done,
        }
        .dispatch(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut tile_done = 0usize;
                for lj in 0..tile_cols {
                    if tile.done[lj] != 0 {
                        continue;
                    }
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let off = j * chunk_levels;
                    for step in 0..chunk_levels {
                        let lk = chunk_level_index(step, chunk_levels, reversed);
                        let k_glob = k_start + lk;
                        let tk = t_chunk.get_f64(off + lk);
                        let qk = q_chunk.get_f64(off + lk);
                        if tile.step_col(lj, &ctx, k_glob, ps_j, tk, qk) {
                            tile_done += 1;
                            break;
                        }
                    }
                }
                tile_done
            },
            &|o, col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut active_cols = tile.done.iter().filter(|&&d| d == 0).count();
                if active_cols == 0 {
                    return 0;
                }
                let global_col_start = o * n_inner + col_start;
                let ps_row = &ps[global_col_start..global_col_start + tile_cols];
                let mut t_scratch = RowBuf::new();
                let mut q_scratch = RowBuf::new();
                let mut tile_done = 0usize;
                for step in 0..chunk_levels {
                    if active_cols == 0 {
                        break;
                    }
                    let lk = chunk_level_index(step, chunk_levels, reversed);
                    let k_glob = k_start + lk;
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_scratch);
                    let q_row = q_chunk.read_slice_f64(row_off, tile_cols, &mut q_scratch);
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        if tile.step_col(lj, &ctx, k_glob, ps_row[lj], t_row[lj], q_row[lj]) {
                            tile_done += 1;
                            active_cols -= 1;
                        }
                    }
                }
                tile_done
            },
        );
        *sm.done_count += newly_done;
        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 0)?;
        Ok(seam.is_all_done())
    }

    fn mark_invalid_columns(
        seam: &mut ChunkSeamState,
        cape: &mut [f64],
        cin: &mut [f64],
        ps: &[f64],
    ) {
        let sm = seam.split_mut();
        for (j, &p) in ps.iter().enumerate() {
            if !p.is_finite() || p <= 0.0 {
                cape[j] = f64::NAN;
                cin[j] = f64::NAN;
                sm.done[j] = 1;
                *sm.done_count += 1;
            }
        }
    }
}

define_weather_tile!(CapeCinTile, {
    zt: f64,
    zqv: f64,
    cached_zqs: f64,
    prev_zlog: f64,
    cape: f64,
    cin: f64,
    klcl: i32,
    kfcl: i32,
    klnb: i32,
    iprevious_null_zrt: i32,
    lcl_pressure: f64,
    lfc_pressure: f64,
    el_pressure: f64,
    has_parcel: u8,
    done: u8,
});

struct CapeCinStepCtx<'a> {
    nlev: usize,
    reversed: bool,
    top_pressure_pa: f64,
    ntcvim: usize,
    ncapeiter: usize,
    gcapemin: f64,
    foew_tmin: f64,
    bounds: CapeBounds,
    thermo: CustomThermo,
    ak: &'a [f64],
    bk: &'a [f64],
}

impl CapeCinTile<'_> {
    #[inline(never)]
    fn step_col(
        &mut self,
        lj: usize,
        ctx: &CapeCinStepCtx<'_>,
        k_glob: usize,
        ps_j: f64,
        tk: f64,
        qk: f64,
    ) -> bool {
        let k_top = if ctx.reversed {
            ctx.nlev - 1 - k_glob
        } else {
            k_glob
        };
        if k_top < ctx.ntcvim {
            self.done[lj] = 1;
            return true;
        }
        let p0 = ctx.ak[k_glob] + ctx.bk[k_glob] * ps_j;
        let p1 = ctx.ak[k_glob + 1] + ctx.bk[k_glob + 1] * ps_j;
        let pf = 0.5 * (p0 + p1);
        let inv_p = 1.0 / pf;
        let tk_cl = tk.clamp(ctx.bounds.t_min, ctx.bounds.t_max);
        let qk_cl = qk.clamp(ctx.bounds.q_min, ctx.bounds.q_max);

        let is_launch = self.has_parcel[lj] == 0;
        let mut st = if is_launch {
            let zqs0 = foqs_with_tc(
                fast_foew_f64_with_tc(tk_cl, fortran_step(ctx.thermo.t_ref() - tk_cl), &ctx.thermo)
                    * inv_p,
                ctx.thermo,
            );
            self.has_parcel[lj] = 1;
            CapeParcelState::new(tk_cl, qk_cl, Some(zqs0), zqs0)
        } else {
            let cached = if self.cached_zqs[lj].is_nan() {
                None
            } else {
                Some(self.cached_zqs[lj])
            };
            CapeParcelState {
                zt: self.zt[lj],
                zqv: self.zqv[lj],
                cached_zqs: cached,
                pcape: self.cape[lj],
                pcin: self.cin[lj],
                klcl: self.klcl[lj],
                kfcl: self.kfcl[lj],
                klnb: self.klnb[lj],
                iprevious_null_zrt: self.iprevious_null_zrt[lj],
                zqscl: 0.0,
            }
        };

        let ztv2_k = tk_cl * (1.0 + ctx.thermo.retv() * qk_cl);
        let zrt_env_zdlog_k = if is_launch {
            0.0
        } else {
            ctx.thermo.r_moist(qk_cl) * tk_cl * (-self.prev_zlog[lj])
        };
        let stop_here =
            (k_top == ctx.ntcvim) || (ctx.top_pressure_pa > 0.0 && pf < ctx.top_pressure_pa);
        let (inv_p_up, zlog_up) = if !stop_here {
            let pf_up = if ctx.reversed {
                0.5 * (p1 + (ctx.ak[k_glob + 2] + ctx.bk[k_glob + 2] * ps_j))
            } else {
                0.5 * ((ctx.ak[k_glob - 1] + ctx.bk[k_glob - 1] * ps_j) + p0)
            };
            (1.0 / pf_up, fast_ln_f64(pf_up / pf))
        } else {
            (0.0, 0.0)
        };

        let prev_klcl = st.klcl;
        let prev_kfcl = st.kfcl;
        let prev_klnb = st.klnb;
        fpcincape_step_point_undiluted(
            &mut st,
            k_top + 1,
            is_launch,
            !stop_here,
            inv_p,
            ztv2_k,
            zrt_env_zdlog_k,
            0.0,
            inv_p_up,
            zlog_up,
            ctx.foew_tmin,
            ctx.gcapemin,
            ctx.ncapeiter,
            &ctx.bounds,
            &ctx.thermo,
        );
        if st.klcl != prev_klcl && st.klcl >= 1 {
            self.lcl_pressure[lj] = pf;
        }
        if st.kfcl != prev_kfcl && st.kfcl >= 1 {
            self.lfc_pressure[lj] = pf;
        }
        if st.klnb != prev_klnb && st.klnb >= 1 {
            self.el_pressure[lj] = pf;
        }
        self.zt[lj] = st.zt;
        self.zqv[lj] = st.zqv;
        self.cached_zqs[lj] = st.cached_zqs.unwrap_or(f64::NAN);
        self.prev_zlog[lj] = zlog_up;
        self.cape[lj] = st.pcape;
        self.cin[lj] = st.pcin;
        self.klcl[lj] = st.klcl;
        self.kfcl[lj] = st.kfcl;
        self.klnb[lj] = st.klnb;
        self.iprevious_null_zrt[lj] = st.iprevious_null_zrt;
        if stop_here {
            self.done[lj] = 1;
            return true;
        }
        false
    }
}

impl StreamingCapeCinAccumulator {
    fn clamp_cin(&self, cape: &[f64], raw_cin: &[f64]) -> Vec<f64> {
        let gcapemin = self.config.gcapemin;
        let gcinmax = self.config.gcinmax;
        let gmiscinv = self.config.gmiscinv;
        raw_cin
            .iter()
            .zip(cape.iter())
            .map(|(&ci, &ca)| {
                if !ca.is_finite() || !ci.is_finite() {
                    return f64::NAN;
                }
                if ca >= gcapemin {
                    gcinmax.min(ci)
                } else {
                    gmiscinv
                }
            })
            .collect()
    }

    fn build_cape_result(&mut self, consume: bool) -> CapeCinResult<f64> {
        let cape = take_or_clone_vec(&mut self.cape, consume);
        let cin = if consume {
            let raw = std::mem::take(&mut self.cin);
            self.clamp_cin(&cape, &raw)
        } else {
            self.clamp_cin(&cape, &self.cin)
        };
        let mut lcl_level = take_or_clone_vec(&mut self.klcl, consume);
        let mut lfc_level = take_or_clone_vec(&mut self.kfcl, consume);
        let mut el_level = take_or_clone_vec(&mut self.klnb, consume);
        let mut lcl_pressure = take_or_clone_vec(&mut self.lcl_pressure, consume);
        let mut lfc_pressure = take_or_clone_vec(&mut self.lfc_pressure, consume);
        let mut el_pressure = take_or_clone_vec(&mut self.el_pressure, consume);
        let is_rev = self.hydro.is_reversed();
        let nlev_i32 = self.nlev as i32;
        if consume {
            drop(std::mem::take(&mut self.zt));
            drop(std::mem::take(&mut self.zqv));
            drop(std::mem::take(&mut self.cached_zqs));
            drop(std::mem::take(&mut self.prev_zlog));
            drop(std::mem::take(&mut self.iprevious_null_zrt));
            drop(std::mem::take(&mut self.has_parcel));
            self.hydro.release_working_buffers();
            self.consumed = true;
        }
        // Normalize invalid -1 levels cleanly if any, and remap reversed 1-based indices.
        for idx in 0..self.ncol {
            if lcl_level[idx] < 1 {
                lcl_level[idx] = -1;
                lcl_pressure[idx] = f64::NAN;
            } else if is_rev {
                lcl_level[idx] = nlev_i32 + 1 - lcl_level[idx];
            }
            if lfc_level[idx] < 1 {
                lfc_level[idx] = -1;
                lfc_pressure[idx] = f64::NAN;
            } else if is_rev {
                lfc_level[idx] = nlev_i32 + 1 - lfc_level[idx];
            }
            if el_level[idx] < 1 {
                el_level[idx] = -1;
                el_pressure[idx] = f64::NAN;
            } else if is_rev {
                el_level[idx] = nlev_i32 + 1 - el_level[idx];
            }
        }
        CapeCinResult {
            cape,
            cin,
            lcl_level,
            lfc_level,
            el_level,
            lcl_pressure,
            lfc_pressure,
            el_pressure,
            tcvs: vec![0.0; self.ncol],
            mlcape: vec![0.0; self.ncol],
        }
    }
}

impl StreamingAccumulator for StreamingCapeCinAccumulator {
    type Output = CapeCinResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.ncol * 9) as u64) * 8
            + ((self.ncol * 4) as u64) * 4
            + self.has_parcel.len() as u64
            + self.hydro.memory_bytes()
            + self.seam.memory_bytes();
        let per_level_input_bytes =
            (2 * self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 16;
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
        self.hydro.reset();
        self.seam.reset();
        reset_vec_with(&mut self.zt, self.ncol, f64::NAN);
        reset_vec_with(&mut self.zqv, self.ncol, f64::NAN);
        reset_vec_with(&mut self.cached_zqs, self.ncol, f64::NAN);
        reset_vec_with(&mut self.prev_zlog, self.ncol, 0.0);
        reset_vec_with(&mut self.cape, self.ncol, 0.0);
        reset_vec_with(&mut self.cin, self.ncol, 0.0);
        if self.hydro.has_invalid_ps() {
            Self::mark_invalid_columns(
                &mut self.seam,
                &mut self.cape,
                &mut self.cin,
                self.hydro.ps(),
            );
        }
        reset_vec_with(&mut self.klcl, self.ncol, -1);
        reset_vec_with(&mut self.kfcl, self.ncol, -1);
        reset_vec_with(&mut self.klnb, self.ncol, -1);
        reset_vec_with(&mut self.iprevious_null_zrt, self.ncol, 999_999);
        reset_vec_with(&mut self.lcl_pressure, self.ncol, f64::NAN);
        reset_vec_with(&mut self.lfc_pressure, self.ncol, f64::NAN);
        reset_vec_with(&mut self.el_pressure, self.ncol, f64::NAN);
        reset_vec_with(&mut self.has_parcel, self.ncol, 0);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingCapeCinAccumulator::finalize", true)?;
        let mut cloned = self.clone();
        Ok(cloned.build_cape_result(false))
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingCapeCinAccumulator::finalize", true)?;
        Ok(self.build_cape_result(consume))
    }
}

#[cfg(test)]
mod capecin_parity_tests {
    use super::*;

    #[test]
    fn streaming_capecin_matches_fpcincape_exact() {
        let nlev = 16usize;
        let ncol = 4usize;
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        for k in 0..=nlev {
            let frac = k as f64 / nlev as f64;
            ak[k] = 18_000.0 * frac * (1.0 - frac);
            bk[k] = frac * frac;
        }
        let ps = vec![101_325.0, 100_500.0, 99_200.0, 96_000.0];
        let mut t = vec![0.0_f64; ncol * nlev];
        let mut q = vec![0.0_f64; ncol * nlev];
        let mut p3d = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                let frac = k as f64 / (nlev - 1) as f64;
                let p0 = ak[k] + bk[k] * ps[j];
                let p1 = ak[k + 1] + bk[k + 1] * ps[j];
                p3d[j * nlev + k] = 0.5 * (p0 + p1);
                // Unstable moist boundary layer below cooler aloft profile
                t[j * nlev + k] = 205.0 + 96.0 * frac + (j as f64) * 0.7;
                q[j * nlev + k] = if k >= nlev - 3 {
                    0.017 - 0.001 * (j as f64)
                } else {
                    1.0e-4 + 0.008 * frac.powi(3)
                };
            }
        }
        let tc = ThermodynamicConstants::default();
        let cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };
        let mono = crate::diagnostics::fpcincape_with_config_and_bounds(
            &t,
            &q,
            &p3d,
            ncol,
            nlev,
            false,
            nlev as i32,
            &cfg,
            Some(&tc),
            &CapeBounds::default(),
        )
        .expect("fpcincape mono");

        let mut acc = StreamingCapeCinAccumulator::new_hybrid(&ak, &bk, &ps, None, cfg, 0.0, tc, 8)
            .expect("capecin acc");
        for &(ks, ke) in &[(12usize, 16usize), (8, 12), (4, 8), (0, 4)] {
            let cl = ke - ks;
            let mut t_c = vec![0.0_f64; ncol * cl];
            let mut q_c = vec![0.0_f64; ncol * cl];
            for j in 0..ncol {
                t_c[j * cl..(j + 1) * cl].copy_from_slice(&t[j * nlev + ks..j * nlev + ke]);
                q_c[j * cl..(j + 1) * cl].copy_from_slice(&q[j * nlev + ks..j * nlev + ke]);
            }
            if acc
                .update_chunk(ks, ke, &t_c, &q_c, ncol, 1)
                .expect("update")
            {
                break;
            }
        }
        let got_clone = acc.finalize().expect("idempotent finalize");
        let got = acc.finalize_with_consume(true).expect("consume finalize");
        assert_eq!(got_clone.lcl_level, got.lcl_level);
        assert_eq!(got.lcl_level, mono.lcl_level);
        assert_eq!(got.lfc_level, mono.lfc_level);
        assert_eq!(got.el_level, mono.el_level);
        for (a, b) in got.cape.iter().zip(mono.cape.iter()) {
            assert!((a - b).abs() <= 1e-11, "cape diff {} vs {}", a, b);
        }
        for (a, b) in got.cin.iter().zip(mono.cin.iter()) {
            assert!((a - b).abs() <= 1e-11, "cin diff {} vs {}", a, b);
        }
        for ((a, b), name) in got
            .lcl_pressure
            .iter()
            .zip(mono.lcl_pressure.iter())
            .chain(got.lfc_pressure.iter().zip(mono.lfc_pressure.iter()))
            .chain(got.el_pressure.iter().zip(mono.el_pressure.iter()))
            .zip(std::iter::repeat("pressure"))
        {
            if b.is_nan() {
                assert!(a.is_nan(), "{name} expected NaN got {a}");
            } else {
                assert!((a - b).abs() <= 1e-11, "{name} diff {a} vs {b}");
            }
        }
    }
}

/// Options configuring bottom-up hybrid tropopause streaming accumulation.
#[derive(Debug, Clone, Copy, Default)]
pub struct TropopauseOptions<'a> {
    /// Algorithm selector: `0` = OpenIFS `TROPLEV` ($N^2$), `1` = `TROPLEV` humidity (`q` required),
    /// `2` = WMO (default), `3` = `TROPLEV` layer lower boundary (`q` required), `4` = `TROPLEV` discrete WMO.
    pub mode: u8,
    /// Optional explicit [`TropopauseConfig`] (defaults to [`TropopauseConfig::default()`]).
    pub config: Option<TropopauseConfig>,
    /// Optional surface orography geopotential [m2 s-2] (`ncol,`). When provided, `"geopotential"` is computed.
    pub orography_geopotential: Option<&'a [f64]>,
    /// Optional custom thermodynamic constants.
    pub constants: Option<&'a ThermodynamicConstants>,
}

#[derive(Debug, Clone, Copy)]
struct TropColHist {
    p1: f64,
    p2: f64,
    t1: f64,
    t2: f64,
    phi1: f64,
    phi2: f64,
    valid: u8,
}

impl Default for TropColHist {
    #[inline(always)]
    fn default() -> Self {
        Self {
            p1: f64::NAN,
            p2: f64::NAN,
            t1: f64::NAN,
            t2: f64::NAN,
            phi1: f64::NAN,
            phi2: f64::NAN,
            valid: 0,
        }
    }
}

const WMO_CAND_CHECKED_ANY: u8 = 1 << 0;
const WMO_CAND_CONFIRMED: u8 = 1 << 1;

#[derive(Debug, Clone, Copy, Default)]
struct WmoCandidate {
    z_c: f64,
    t_c: f64,
    p_cand: f64,
    k_cand: u32,
    flags: u8,
}

#[derive(Debug, Clone, Copy, Default)]
struct Wmo4Candidate {
    jlev: u32,
    p_out: f64,
    t_out: f64,
    phi_out: f64,
    zptph: f64,
    zp2km: f64,
    zasum: f64,
    icount: u32,
    confirmed: bool,
}

enum CandStep {
    Confirmed,
    Pending,
    Failed,
}

#[inline(always)]
fn test_wmo_cand_at_level(
    cand: &mut WmoCandidate,
    z_m: f64,
    t_m: f64,
    z_m1: f64,
    t_m1: f64,
    gamma_wmo: f64,
    check_depth_m: f64,
) -> CandStep {
    if (cand.flags & WMO_CAND_CONFIRMED) != 0 {
        return CandStep::Confirmed;
    }
    if !t_m.is_finite() || !z_m.is_finite() {
        return CandStep::Failed;
    }
    let dz = z_m - cand.z_c;
    if dz <= 1.0 {
        return CandStep::Pending;
    }
    let z_top = cand.z_c + check_depth_m;
    if z_m <= z_top {
        cand.flags |= WMO_CAND_CHECKED_ANY;
        let mean_gamma = -(t_m - cand.t_c) / dz;
        if !(mean_gamma <= gamma_wmo) {
            CandStep::Failed
        } else {
            CandStep::Pending
        }
    } else {
        if !t_m1.is_finite() || !z_m1.is_finite() {
            return CandStep::Failed;
        }
        let denom = z_m - z_m1;
        if denom > 0.0 {
            let frac = (z_top - z_m1) / denom;
            let t_top = t_m1 + frac * (t_m - t_m1);
            let mean_gamma = -(t_top - cand.t_c) / check_depth_m;
            if !(mean_gamma <= gamma_wmo) {
                return CandStep::Failed;
            }
            cand.flags |= WMO_CAND_CHECKED_ANY;
        }
        if (cand.flags & WMO_CAND_CHECKED_ANY) != 0 {
            cand.flags |= WMO_CAND_CONFIRMED;
            CandStep::Confirmed
        } else {
            CandStep::Failed
        }
    }
}

#[inline(always)]
fn test_wmo4_cand_at_level(
    cand: &mut Wmo4Candidate,
    zpm2: f64,
    zdtdz2: f64,
    dt_dz_thresh: f64,
) -> CandStep {
    if cand.confirmed {
        return CandStep::Confirmed;
    }
    if zpm2 > cand.zptph {
        return CandStep::Pending;
    }
    if zpm2 < cand.zp2km {
        cand.confirmed = true;
        return CandStep::Confirmed;
    }
    cand.zasum += zdtdz2;
    cand.icount += 1;
    let zaquer = cand.zasum / f64::from(cand.icount);
    if zaquer > dt_dz_thresh {
        CandStep::Pending
    } else {
        CandStep::Failed
    }
}

/// Compact FIFO queue of pending tropopause verification candidates (zero heap alloc for <= 2).
#[derive(Debug, Clone)]
struct CandQueue<T: Copy> {
    len: u16,
    inline: [T; 2],
    #[expect(
        clippy::box_collection,
        reason = "cold spill storage in per-column struct; Option<Box<Vec<T>>> is 8B vs 24B across columns"
    )]
    spill: Option<Box<Vec<T>>>,
}

impl<T: Copy + Default> Default for CandQueue<T> {
    #[inline]
    fn default() -> Self {
        Self {
            len: 0,
            inline: [T::default(); 2],
            spill: None,
        }
    }
}

impl<T: Copy> CandQueue<T> {
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn read(&self, idx: usize) -> Option<T> {
        if idx < 2 {
            Some(self.inline[idx])
        } else {
            self.spill
                .as_deref()
                .and_then(|sp| sp.get(idx - 2).copied())
        }
    }

    #[inline(always)]
    fn write(&mut self, idx: usize, val: T) {
        if idx < 2 {
            self.inline[idx] = val;
        } else if let Some(sp) = self.spill.as_deref_mut() {
            if let Some(slot) = sp.get_mut(idx - 2) {
                *slot = val;
            }
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        self.spill = None;
    }

    #[inline]
    fn push(&mut self, cand: T) {
        let n = self.len as usize;
        if n < 2 {
            self.inline[n] = cand;
        } else {
            let sp = self
                .spill
                .get_or_insert_with(|| Box::new(Vec::with_capacity(4)));
            if sp.len() > n - 2 {
                sp[n - 2] = cand;
            } else {
                sp.push(cand);
            }
        }
        self.len = (n + 1) as u16;
    }

    #[inline]
    fn first(&self) -> Option<T> {
        (self.len > 0).then(|| self.inline[0])
    }

    #[inline]
    fn first_where(&self, pred: impl Fn(&T) -> bool) -> Option<T> {
        for i in 0..(self.len as usize) {
            let c = self.read(i)?;
            if pred(&c) {
                return Some(c);
            }
        }
        None
    }

    #[inline]
    fn advance_with(
        &mut self,
        mut step_fn: impl FnMut(&mut T) -> CandStep,
        is_confirmed: impl Fn(&T) -> bool,
    ) -> Option<T> {
        let n = self.len as usize;
        if n == 0 {
            return None;
        }
        let mut w = 0usize;
        for r in 0..n {
            let Some(mut cand) = self.read(r) else {
                break;
            };
            match step_fn(&mut cand) {
                CandStep::Failed => {}
                CandStep::Pending | CandStep::Confirmed => {
                    self.write(w, cand);
                    w += 1;
                }
            }
        }
        self.len = w as u16;
        if w <= 2 {
            self.spill = None;
        } else if let Some(ref mut sp) = self.spill {
            sp.truncate(w - 2);
        }
        if w > 0 && is_confirmed(&self.inline[0]) {
            return Some(self.inline[0]);
        }
        None
    }
}

/// Per-column bitset recording `q[k] > troplev_q_lower` for bottom-up `mode=3` (zero heap alloc <= 192 levels).
#[derive(Debug, Clone, Default)]
struct QLowerMask {
    inline: [u64; 3],
    #[expect(
        clippy::box_collection,
        reason = "cold spill storage in per-column struct; Option<Box<Vec<u64>>> is 8B vs 24B across columns"
    )]
    spill: Option<Box<Vec<u64>>>,
}

impl QLowerMask {
    #[inline(always)]
    fn set(&mut self, k: usize) {
        let word = k >> 6;
        let bit = 1_u64 << (k & 63);
        if word < 3 {
            self.inline[word] |= bit;
        } else {
            let sp = self
                .spill
                .get_or_insert_with(|| Box::new(vec![0_u64; word - 2]));
            if sp.len() <= word - 3 {
                sp.resize(word - 2, 0);
            }
            sp[word - 3] |= bit;
        }
    }

    #[inline(always)]
    fn get(&self, k: usize) -> bool {
        let word = k >> 6;
        let bit = 1_u64 << (k & 63);
        if word < 3 {
            (self.inline[word] & bit) != 0
        } else if let Some(ref sp) = self.spill {
            sp.get(word - 3).is_some_and(|&w| (w & bit) != 0)
        } else {
            false
        }
    }
}

#[derive(Debug, Clone)]
struct WmoColState {
    z1: f64,
    z2: f64,
    ln_p1: f64,
    prev_gamma: f64,
    prev_z_mid: f64,
    prev_lnp_mid: f64,
    confirmed: u8,
    queue: CandQueue<WmoCandidate>,
}

impl Default for WmoColState {
    #[inline(always)]
    fn default() -> Self {
        Self {
            z1: f64::NAN,
            z2: f64::NAN,
            ln_p1: f64::NAN,
            prev_gamma: f64::NAN,
            prev_z_mid: f64::NAN,
            prev_lnp_mid: f64::NAN,
            confirmed: 0,
            queue: CandQueue::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct Wmo4ColState {
    p1_pow: f64,
    phi1: f64,
    zpm0: f64,
    zpmk0: f64,
    zdtdz0: f64,
    confirmed: u8,
    queue: CandQueue<Wmo4Candidate>,
}

impl Default for Wmo4ColState {
    #[inline(always)]
    fn default() -> Self {
        Self {
            p1_pow: f64::NAN,
            phi1: f64::NAN,
            zpm0: f64::NAN,
            zpmk0: f64::NAN,
            zdtdz0: f64::NAN,
            confirmed: 0,
            queue: CandQueue::default(),
        }
    }
}

/// Bottom-up hybrid tropopause streaming accumulator (`wmo`, `troplev`, `humidity`, `troplev_layer`, `troplev_wmo`) with early exit.
#[derive(Debug, Clone)]
pub struct StreamingTropopauseAccumulator {
    ncol: usize,
    nlev: usize,
    ak: Vec<f64>,
    bk: Vec<f64>,
    ps: Vec<f64>,
    reversed: bool,
    orog_init: Option<Vec<f64>>,
    mode: u8,
    config: TropopauseConfig,
    thermo: CustomThermo,
    has_zero_top: bool,
    has_invalid_ps: bool,
    top_pressure: f64,
    want_geop: bool,
    need_gpgeo: bool,
    seam: ChunkSeamState,
    hist: Vec<TropColHist>,
    q_hist: Vec<[f64; 2]>,
    q_lower_mask: Vec<QLowerMask>,
    phi_half: Vec<f64>,
    wmo: Vec<WmoColState>,
    wmo4: Vec<Wmo4ColState>,
    out_p: Vec<f64>,
    out_t: Vec<f64>,
    out_z: Vec<f64>,
    out_level: Vec<i32>,
    has_q: OptionalPresenceLock,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingTropopauseAccumulator {
    /// Initialize a bottom-up WMO tropopause accumulator bounded to `[p_min_pa, p_max_pa]`.
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        p_min_pa: f64,
        p_max_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_hybrid_with_lapse_rate(
            ak,
            bk,
            ps,
            p_min_pa,
            p_max_pa,
            constants,
            input_itemsize,
            0.002,
        )
    }

    /// Initialize a bottom-up WMO tropopause accumulator with legacy `[p_min_pa, p_max_pa]` and `lapse_rate` overrides.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_with_lapse_rate(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        p_min_pa: f64,
        p_max_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
        lapse_rate: f64,
    ) -> Result<Self> {
        let mut cfg = TropopauseConfig::default();
        cfg.apply_legacy_overrides(Some(p_min_pa), Some(p_max_pa), Some(lapse_rate))?;
        Self::new_hybrid_with_options(
            ak,
            bk,
            ps,
            TropopauseOptions {
                mode: 2,
                config: Some(cfg),
                orography_geopotential: None,
                constants: Some(&constants),
            },
            input_itemsize,
        )
    }

    /// Initialize a bottom-up tropopause streaming accumulator (`mode = 0..=4`, optional `config`, `orography_geopotential`, `constants`).
    pub fn new_hybrid_with_options(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        options: TropopauseOptions<'_>,
        input_itemsize: usize,
    ) -> Result<Self> {
        let thermo = resolve_custom_thermo(options.constants)?;
        let config = options.config.unwrap_or_default();
        config.validate()?;
        let mode = options.mode;
        if mode > 4 {
            return Err(FullposError::InvalidArgument(format!(
                "unsupported tropopause mode {mode} (expected 0=troplev, 1=humidity, 2=wmo, 3=troplev_layer, 4=troplev_wmo)"
            )));
        }
        let nlev = ak.len().saturating_sub(1);
        if nlev < 3 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(
                "invalid ak/bk for StreamingTropopauseAccumulator (requires nlev >= 3)".to_string(),
            ));
        }
        let (ps_range, has_invalid_ps, reversed) = validate_hybrid_half_pressures(ak, bk, ps)?;
        let ncol = ps.len();
        if ncol == 0 {
            return Err(FullposError::InvalidArgument(
                "StreamingTropopauseAccumulator requires ncol >= 1".to_string(),
            ));
        }
        if let Some(orog) = options.orography_geopotential {
            if orog.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("orography_geopotential length {ncol}"),
                    orog.len().to_string(),
                ));
            }
        }

        let top_pressure = thermo.top_pressure();
        let top_half_idx = if reversed { nlev } else { 0 };
        let has_zero_top = ps_range.is_some_and(|(ps_min, ps_max)| {
            ak[top_half_idx] + bk[top_half_idx] * ps_min <= top_pressure
                || ak[top_half_idx] + bk[top_half_idx] * ps_max <= top_pressure
        });
        let want_geop = options.orography_geopotential.is_some();
        let need_gpgeo = want_geop || mode == 2;
        let dir = if reversed {
            StreamDirection::TopDown
        } else {
            StreamDirection::BottomUp
        };
        let mut seam = ChunkSeamState::new(ncol, nlev, 0, 0, dir, true)?;
        if has_invalid_ps {
            mark_invalid_ps_columns(&mut seam, ps);
        }

        let orog_init = options.orography_geopotential.map(|o| o.to_vec());
        let phi_half = if need_gpgeo {
            orog_init.clone().unwrap_or_else(|| vec![0.0_f64; ncol])
        } else {
            Vec::new()
        };
        let q_hist = if mode == 1 {
            vec![[f64::NAN; 2]; ncol]
        } else {
            Vec::new()
        };
        let q_lower_mask = if mode == 3 {
            vec![QLowerMask::default(); ncol]
        } else {
            Vec::new()
        };
        let wmo = if mode == 2 {
            vec![WmoColState::default(); ncol]
        } else {
            Vec::new()
        };
        let wmo4 = if mode == 4 {
            vec![Wmo4ColState::default(); ncol]
        } else {
            Vec::new()
        };
        let out_z = if want_geop {
            vec![f64::NAN; ncol]
        } else {
            Vec::new()
        };

        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            reversed,
            orog_init,
            mode,
            config,
            thermo,
            has_zero_top,
            has_invalid_ps,
            top_pressure,
            want_geop,
            need_gpgeo,
            seam,
            hist: vec![TropColHist::default(); ncol],
            q_hist,
            q_lower_mask,
            phi_half,
            wmo,
            wmo4,
            out_p: vec![f64::NAN; ncol],
            out_t: vec![f64::NAN; ncol],
            out_z,
            out_level: vec![-1_i32; ncol],
            has_q: OptionalPresenceLock::new(),
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up temperature chunk `[k_start, k_stop)` of layout `(n_outer, chunk_levels, n_inner)`.
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_with_humidity(k_start, k_stop, t_chunk, None, n_outer, n_inner)
    }

    /// Ingest bottom-up temperature and optional specific humidity chunk `[k_start, k_stop)`.
    pub fn update_chunk_with_humidity<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(t_chunk),
            q_chunk.map(T::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Ingest bottom-up temperature and optional specific humidity chunk `[k_start, k_stop)`
    /// using per-field borrowed `f32`/`f64` slices.
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            FloatSlice::from(t_chunk),
            q_chunk.map(FloatSlice::from),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        if (self.mode == 1 || self.mode == 3) && q_chunk.is_none() {
            let label = if self.mode == 1 {
                "humidity tropopause (mode=1)"
            } else {
                "tropopause layer lower boundary (mode=3)"
            };
            return Err(FullposError::InvalidArgument(format!(
                "{label} requires specific_humidity"
            )));
        }
        let chunk_levels = validate_weather_chunk(
            self.consumed,
            &self.seam,
            None,
            k_start,
            k_stop,
            self.ncol,
            n_outer,
            n_inner,
            "t_chunk len",
            t_chunk.len(),
            &[q_chunk.map(FloatSlice::len)],
        )?;
        let has_q = q_chunk.is_some();
        self.has_q
            .validate(has_q, "q_chunk", "StreamingTropopauseAccumulator")?;

        let rg = self.thermo.g();
        let rkappa = self.thermo.rkappa();
        let ctx = TropopauseStepCtx {
            nlev: self.nlev,
            reversed: self.reversed,
            config: self.config,
            thermo: self.thermo,
            has_zero_top: self.has_zero_top,
            top_pressure: self.top_pressure,
            rd: self.thermo.rd(),
            rg,
            inv_rg: 1.0 / rg,
            stab_coeff: self.thermo.rd() * self.config.troplev_n2_threshold / (rg * rg),
            rkappa,
            inv_rkappa: 1.0 / rkappa,
        };

        let ncol = self.ncol;
        let nlev = self.nlev;
        let mode = self.mode;
        let need_gpgeo = self.need_gpgeo;
        let want_geop = self.want_geop;
        let Self {
            ak,
            bk,
            ps,
            seam,
            hist,
            q_hist,
            q_lower_mask,
            phi_half,
            wmo,
            wmo4,
            out_p,
            out_t,
            out_z,
            out_level,
            ..
        } = self;
        let sm = seam.split_mut();

        let tile = TropopauseTile {
            hist,
            out_p,
            out_t,
            out_level,
            done: sm.done,
            q_hist: (mode == 1).then_some(q_hist.as_mut_slice()),
            q_lower_mask: (mode == 3).then_some(q_lower_mask.as_mut_slice()),
            phi_half: need_gpgeo.then_some(phi_half.as_mut_slice()),
            wmo: (mode == 2).then_some(wmo.as_mut_slice()),
            wmo4: (mode == 4).then_some(wmo4.as_mut_slice()),
            out_z: want_geop.then_some(out_z.as_mut_slice()),
        };

        let newly_done = match (mode, need_gpgeo) {
            (0, false) => tile.dispatch_mode::<0, false>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (0, true) => tile.dispatch_mode::<0, true>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (1, false) => tile.dispatch_mode::<1, false>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (1, true) => tile.dispatch_mode::<1, true>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (2, true) => tile.dispatch_mode::<2, true>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (3, false) => tile.dispatch_mode::<3, false>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (3, true) => tile.dispatch_mode::<3, true>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (4, false) => tile.dispatch_mode::<4, false>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            (4, true) => tile.dispatch_mode::<4, true>(
                ncol,
                chunk_levels,
                n_outer,
                n_inner,
                k_start,
                nlev,
                ak,
                bk,
                ps,
                t_chunk,
                q_chunk,
                &ctx,
            ),
            _ => unreachable!("validated mode 0..=4 and mode=2 always sets need_gpgeo=true"),
        }?;

        *sm.done_count += newly_done;
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        let all_done = seam.is_all_done();
        self.has_q.commit(has_q);
        Ok(all_done)
    }

    fn resolve_pending_wmo_into(
        &self,
        level: &mut [i32],
        pressure: &mut [f64],
        temperature: &mut [f64],
        mut geopotential: Option<&mut [f64]>,
    ) {
        if self.mode == 2 {
            let rg = self.thermo.g();
            for (j, st) in self.wmo.iter().enumerate() {
                if st.confirmed == 0 {
                    if let Some(cand) = st
                        .queue
                        .first_where(|c| (c.flags & WMO_CAND_CHECKED_ANY) != 0)
                    {
                        level[j] = cand.k_cand as i32 + 2;
                        pressure[j] = cand.p_cand;
                        temperature[j] = cand.t_c;
                        if let Some(ref mut gz) = geopotential {
                            gz[j] = cand.z_c * rg;
                        }
                    }
                }
            }
        } else if self.mode == 4 {
            for (j, st) in self.wmo4.iter().enumerate() {
                if st.confirmed == 0 {
                    if let Some(cand) = st.queue.first() {
                        level[j] = cand.jlev as i32;
                        pressure[j] = cand.p_out;
                        temperature[j] = cand.t_out;
                        if let Some(ref mut gz) = geopotential {
                            gz[j] = cand.phi_out;
                        }
                    }
                }
            }
        }
    }
}

define_weather_tile!(
    TropopauseTile,
    {
        hist: TropColHist,
        out_p: f64,
        out_t: f64,
        out_level: i32,
        done: u8,
    };
    opt {
        q_hist: [f64; 2],
        q_lower_mask: QLowerMask,
        phi_half: f64,
        wmo: WmoColState,
        wmo4: Wmo4ColState,
        out_z: f64,
    }
);

struct TropopauseStepCtx {
    nlev: usize,
    reversed: bool,
    config: TropopauseConfig,
    thermo: CustomThermo,
    has_zero_top: bool,
    top_pressure: f64,
    rd: f64,
    rg: f64,
    inv_rg: f64,
    stab_coeff: f64,
    rkappa: f64,
    inv_rkappa: f64,
}

struct TropopauseTileRefs<'b> {
    hist: &'b mut [TropColHist],
    out_p: &'b mut [f64],
    out_t: &'b mut [f64],
    out_level: &'b mut [i32],
    out_z: Option<&'b mut [f64]>,
    done: &'b mut [u8],
    q_hist: &'b mut [[f64; 2]],
    q_lower_mask: &'b mut [QLowerMask],
    phi_half: &'b mut [f64],
    wmo: &'b mut [WmoColState],
    wmo4: &'b mut [Wmo4ColState],
}

impl<'a> TropopauseTile<'a> {
    fn resolve_refs<const MODE: u8, const NEED_GPGEO: bool>(
        &mut self,
    ) -> Result<TropopauseTileRefs<'_>> {
        let q_hist = if MODE == 1 {
            self.q_hist.as_deref_mut().ok_or_else(|| {
                FullposError::InvalidArgument("missing tropopause q_hist".to_string())
            })?
        } else {
            &mut []
        };
        let q_lower_mask = if MODE == 3 {
            self.q_lower_mask.as_deref_mut().ok_or_else(|| {
                FullposError::InvalidArgument("missing tropopause q_lower_mask".to_string())
            })?
        } else {
            &mut []
        };
        let phi_half = if NEED_GPGEO {
            self.phi_half.as_deref_mut().ok_or_else(|| {
                FullposError::InvalidArgument("missing tropopause phi_half".to_string())
            })?
        } else {
            &mut []
        };
        let wmo = if MODE == 2 {
            self.wmo.as_deref_mut().ok_or_else(|| {
                FullposError::InvalidArgument("missing tropopause wmo state".to_string())
            })?
        } else {
            &mut []
        };
        let wmo4 = if MODE == 4 {
            self.wmo4.as_deref_mut().ok_or_else(|| {
                FullposError::InvalidArgument("missing tropopause wmo4 state".to_string())
            })?
        } else {
            &mut []
        };
        Ok(TropopauseTileRefs {
            hist: self.hist,
            out_p: self.out_p,
            out_t: self.out_t,
            out_level: self.out_level,
            out_z: self.out_z.as_deref_mut(),
            done: self.done,
            q_hist,
            q_lower_mask,
            phi_half,
            wmo,
            wmo4,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_mode<const MODE: u8, const NEED_GPGEO: bool>(
        self,
        ncol: usize,
        chunk_levels: usize,
        n_outer: usize,
        n_inner: usize,
        k_start: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        ctx: &TropopauseStepCtx,
    ) -> Result<usize> {
        if (MODE == 1 || MODE == 3) && q_chunk.is_none() {
            return Err(FullposError::InvalidArgument(format!(
                "tropopause mode={MODE} requires specific_humidity"
            )));
        }
        self.dispatch_try(
            ncol,
            chunk_levels,
            n_outer,
            n_inner,
            &|col_start, mut tile| {
                tile.run_1d::<MODE, NEED_GPGEO>(
                    col_start,
                    k_start,
                    chunk_levels,
                    nlev,
                    ak,
                    bk,
                    ps,
                    t_chunk,
                    q_chunk,
                    ctx,
                )
            },
            &|o, col_start, mut tile| {
                tile.run_strided::<MODE, NEED_GPGEO>(
                    o,
                    col_start,
                    k_start,
                    chunk_levels,
                    n_inner,
                    nlev,
                    ak,
                    bk,
                    ps,
                    t_chunk,
                    q_chunk,
                    ctx,
                )
            },
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_1d<const MODE: u8, const NEED_GPGEO: bool>(
        &mut self,
        col_start: usize,
        k_start: usize,
        chunk_levels: usize,
        _nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        ctx: &TropopauseStepCtx,
    ) -> Result<usize> {
        let mut refs = self.resolve_refs::<MODE, NEED_GPGEO>()?;
        let tile_cols = refs.done.len();
        let mut tile_done = 0usize;
        for lj in 0..tile_cols {
            if refs.done[lj] != 0 {
                continue;
            }
            let j = col_start + lj;
            let ps_j = ps[j];
            let off = j * chunk_levels;
            for step in 0..chunk_levels {
                let lk = chunk_level_index(step, chunk_levels, ctx.reversed);
                let k_glob = k_start + lk;
                let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                let ((p_top, p_bot), is_top) =
                    ordered_hybrid_layer_pressures(p0, p1, k_glob, ctx.nlev, ctx.reversed);
                let tk = t_chunk.get_f64(off + lk);
                let qk = q_chunk.map(|qc| qc.get_f64(off + lk));
                if refs.step_col::<MODE, NEED_GPGEO>(
                    lj, ctx, k_glob, ak, bk, ps_j, p_top, p_bot, is_top, tk, qk,
                ) {
                    tile_done += 1;
                    break;
                }
            }
        }
        Ok(tile_done)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_strided<const MODE: u8, const NEED_GPGEO: bool>(
        &mut self,
        o: usize,
        col_start: usize,
        k_start: usize,
        chunk_levels: usize,
        n_inner: usize,
        _nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        ctx: &TropopauseStepCtx,
    ) -> Result<usize> {
        let mut refs = self.resolve_refs::<MODE, NEED_GPGEO>()?;
        let tile_cols = refs.done.len();
        let mut active_cols = refs.done.iter().filter(|&&d| d == 0).count();
        if active_cols == 0 {
            return Ok(0);
        }
        let global_col_start = o * n_inner + col_start;
        let ps_row = &ps[global_col_start..global_col_start + tile_cols];
        let mut t_scratch = RowBuf::new();
        let mut q_scratch = RowBuf::new();
        let mut tile_done = 0usize;
        for step in 0..chunk_levels {
            if active_cols == 0 {
                break;
            }
            let lk = chunk_level_index(step, chunk_levels, ctx.reversed);
            let k_glob = k_start + lk;
            let a0 = ak[k_glob];
            let b0 = bk[k_glob];
            let a1 = ak[k_glob + 1];
            let b1 = bk[k_glob + 1];
            let row_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_scratch);
            let q_row = q_chunk.map(|qc| qc.read_slice_f64(row_off, tile_cols, &mut q_scratch));
            for lj in 0..tile_cols {
                if refs.done[lj] != 0 {
                    continue;
                }
                let ps_j = ps_row[lj];
                let p0 = a0 + b0 * ps_j;
                let p1 = a1 + b1 * ps_j;
                let ((p_top, p_bot), is_top) =
                    ordered_hybrid_layer_pressures(p0, p1, k_glob, ctx.nlev, ctx.reversed);
                let qk = q_row.map(|qr| qr[lj]);
                if refs.step_col::<MODE, NEED_GPGEO>(
                    lj, ctx, k_glob, ak, bk, ps_j, p_top, p_bot, is_top, t_row[lj], qk,
                ) {
                    tile_done += 1;
                    active_cols -= 1;
                }
            }
        }
        Ok(tile_done)
    }
}

impl TropopauseTileRefs<'_> {
    #[inline(always)]
    fn record_output(&mut self, lj: usize, lvl: i32, p: f64, t: f64, phi: f64) {
        self.out_level[lj] = lvl;
        self.out_p[lj] = p;
        self.out_t[lj] = t;
        if let Some(ref mut oz) = self.out_z {
            oz[lj] = phi;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_wmo_new_cand(
        &mut self,
        lj: usize,
        ctx: &TropopauseStepCtx,
        k_glob: usize,
        z_k: f64,
        tk: f64,
        ln_pf: f64,
        has_below: bool,
    ) -> bool {
        let gamma_wmo = ctx.config.wmo_lapse_rate;
        let p_min = ctx.config.wmo_p_min_pa;
        let p_max = ctx.config.wmo_p_max_pa;
        let check_depth = ctx.config.wmo_check_depth_m;

        let h = self.hist[lj];
        let confirmed_opt = {
            let wmo = &mut self.wmo[lj];
            let z1 = wmo.z1;
            wmo.queue.advance_with(
                |cand| test_wmo_cand_at_level(cand, z_k, tk, z1, h.t1, gamma_wmo, check_depth),
                |cand| (cand.flags & WMO_CAND_CONFIRMED) != 0,
            )
        };
        if let Some(conf) = confirmed_opt {
            let wmo = &mut self.wmo[lj];
            wmo.confirmed = 1;
            wmo.queue.clear();
            self.done[lj] = 1;
            self.record_output(
                lj,
                conf.k_cand as i32 + 2,
                conf.p_cand,
                conf.t_c,
                conf.z_c * ctx.rg,
            );
            return true;
        }

        let wmo = &mut self.wmo[lj];
        let dz = z_k - wmo.z1;
        if !(dz > 0.0) || !tk.is_finite() || !h.t1.is_finite() {
            wmo.prev_gamma = f64::NAN;
            return false;
        }
        let gamma = -(tk - h.t1) / dz;
        let z_mid = 0.5 * (z_k + wmo.z1);
        let lnp_mid = 0.5 * (ln_pf + wmo.ln_p1);

        let mut immediate_out = None;
        if (p_min..=p_max).contains(&h.p1) && gamma <= gamma_wmo {
            let (z_cand, p_cand, t_cand) = eval_wmo_crossing_candidate(
                gamma,
                z_mid,
                lnp_mid,
                wmo.prev_gamma,
                wmo.prev_z_mid,
                wmo.prev_lnp_mid,
                gamma_wmo,
                z_k,
                wmo.z1,
                wmo.z2,
                tk,
                h.t1,
                h.t2,
                h.p1,
                dz,
                has_below,
            );
            if (p_min..=p_max).contains(&p_cand) {
                let mut cand = WmoCandidate {
                    z_c: z_cand,
                    t_c: t_cand,
                    p_cand,
                    k_cand: k_glob as u32,
                    flags: 0,
                };
                let step = match test_wmo_cand_at_level(
                    &mut cand,
                    wmo.z1,
                    h.t1,
                    wmo.z2,
                    h.t2,
                    gamma_wmo,
                    check_depth,
                ) {
                    CandStep::Pending => test_wmo_cand_at_level(
                        &mut cand,
                        z_k,
                        tk,
                        wmo.z1,
                        h.t1,
                        gamma_wmo,
                        check_depth,
                    ),
                    other => other,
                };
                match step {
                    CandStep::Confirmed if wmo.queue.is_empty() => {
                        wmo.confirmed = 1;
                        wmo.queue.clear();
                        immediate_out = Some((k_glob as i32 + 2, p_cand, t_cand, z_cand * ctx.rg));
                    }
                    CandStep::Confirmed | CandStep::Pending => {
                        wmo.queue.push(cand);
                    }
                    CandStep::Failed => {}
                }
            }
        }
        if let Some((lvl, p, t, phi)) = immediate_out {
            self.done[lj] = 1;
            self.record_output(lj, lvl, p, t, phi);
            return true;
        }

        let wmo = &mut self.wmo[lj];
        wmo.prev_gamma = gamma;
        wmo.prev_z_mid = z_mid;
        wmo.prev_lnp_mid = lnp_mid;
        false
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_wmo4_step(
        &mut self,
        lj: usize,
        ctx: &TropopauseStepCtx,
        k_glob: usize,
        pf: f64,
        tk: f64,
        phi_f: f64,
    ) -> bool {
        let h_cur = self.hist[lj];
        let pk_up = pf.powf(ctx.rkappa);
        let dt_dz_thresh = -ctx.config.wmo_lapse_rate;

        let (zpmk, zpm, ztm, zdtdz, confirmed_opt) = {
            let wmo4 = &mut self.wmo4[lj];
            let (zpmk, zpm, ztm, zdtdz) = eval_troplev_wmo_layer(
                pk_up,
                wmo4.p1_pow,
                tk,
                h_cur.t1,
                ctx.rkappa,
                ctx.inv_rkappa,
                ctx.rg,
                ctx.rd,
            );
            let conf = wmo4.queue.advance_with(
                |cand| test_wmo4_cand_at_level(cand, zpm, zdtdz, dt_dz_thresh),
                |cand| cand.confirmed,
            );
            (zpmk, zpm, ztm, zdtdz, conf)
        };
        if let Some(conf) = confirmed_opt {
            let wmo4 = &mut self.wmo4[lj];
            wmo4.confirmed = 1;
            wmo4.queue.clear();
            self.done[lj] = 1;
            self.record_output(lj, conf.jlev as i32, conf.p_out, conf.t_out, conf.phi_out);
            return true;
        }

        let mut immediate_out = None;
        let wmo4 = &mut self.wmo4[lj];
        if zdtdz > dt_dz_thresh && zpm <= ctx.config.troplev_p_max_pa {
            let zptph = if wmo4.zdtdz0 < dt_dz_thresh {
                let zag = (zdtdz - wmo4.zdtdz0) / (zpmk - wmo4.zpmk0);
                let zbg = wmo4.zdtdz0 - zag * wmo4.zpmk0;
                (((dt_dz_thresh - zbg) / zag).ln() / ctx.rkappa).exp()
            } else {
                zpm
            };

            if (ctx.config.troplev_p_min_pa..=ctx.config.troplev_p_max_pa).contains(&zptph) {
                let zp2km = zptph - ctx.config.wmo_check_depth_m * ctx.rg * zpm / (ctx.rd * ztm);
                let mut cand = Wmo4Candidate {
                    jlev: (k_glob + 2) as u32,
                    p_out: h_cur.p1,
                    t_out: h_cur.t1,
                    phi_out: wmo4.phi1,
                    zptph,
                    zp2km,
                    zasum: 0.0,
                    icount: 0,
                    confirmed: false,
                };
                match test_wmo4_cand_at_level(&mut cand, zpm, zdtdz, dt_dz_thresh) {
                    CandStep::Confirmed if wmo4.queue.is_empty() => {
                        wmo4.confirmed = 1;
                        wmo4.queue.clear();
                        immediate_out =
                            Some((cand.jlev as i32, cand.p_out, cand.t_out, cand.phi_out));
                    }
                    CandStep::Confirmed | CandStep::Pending => {
                        wmo4.queue.push(cand);
                    }
                    CandStep::Failed => {}
                }
            }
        }
        if let Some((lvl, p, t, phi)) = immediate_out {
            self.done[lj] = 1;
            self.record_output(lj, lvl, p, t, phi);
            return true;
        }

        let wmo4 = &mut self.wmo4[lj];
        wmo4.zpm0 = zpm;
        wmo4.zpmk0 = zpmk;
        wmo4.zdtdz0 = zdtdz;
        wmo4.p1_pow = pk_up;
        wmo4.phi1 = phi_f;
        false
    }

    #[inline(always)]
    fn shift_history<const MODE: u8>(
        &mut self,
        lj: usize,
        pf: f64,
        tk: f64,
        phi_f: f64,
        qk_opt: Option<f64>,
        z_k: f64,
        ln_pf: f64,
    ) {
        let h = &mut self.hist[lj];
        h.p2 = h.p1;
        h.t2 = h.t1;
        h.phi2 = h.phi1;
        h.p1 = pf;
        h.t1 = tk;
        h.phi1 = phi_f;
        if MODE == 1 {
            let qk = qk_opt.unwrap_or(0.0);
            let qh = &mut self.q_hist[lj];
            qh[1] = qh[0];
            qh[0] = qk;
        }
        if MODE == 2 {
            let wmo = &mut self.wmo[lj];
            wmo.z2 = wmo.z1;
            wmo.z1 = z_k;
            wmo.ln_p1 = ln_pf;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_col<const MODE: u8, const NEED_GPGEO: bool>(
        &mut self,
        lj: usize,
        ctx: &TropopauseStepCtx,
        k_glob: usize,
        ak: &[f64],
        bk: &[f64],
        ps_j: f64,
        p_top: f64,
        p_bot: f64,
        is_top: bool,
        tk: f64,
        qk_opt: Option<f64>,
    ) -> bool {
        let nlev = ctx.nlev;
        let k_canon = if ctx.reversed {
            nlev - 1 - k_glob
        } else {
            k_glob
        };
        let pf = 0.5 * (p_top + p_bot);
        if tk.is_finite() {
            self.hist[lj].valid |= 1;
        }
        if qk_opt.is_some_and(|q| q.is_finite()) {
            self.hist[lj].valid |= 2;
        }
        if MODE == 3 && qk_opt.unwrap_or(0.0) > ctx.config.troplev_q_lower {
            self.q_lower_mask[lj].set(k_canon);
        }
        let (phi_f, z_k) = if NEED_GPGEO {
            let (lnpr, alph) =
                eval_gphpre_layer_fast(p_top, p_bot, is_top, ctx.has_zero_top, ctx.top_pressure);
            let r_val = match qk_opt {
                Some(q) => gprcp_point_with(q, ctx.thermo).0,
                None => ctx.thermo.rd(),
            };
            let rt = r_val * tk;
            let phi_half = &mut self.phi_half[lj];
            let phi_b = *phi_half;
            let phi_full = phi_b + alph * rt;
            *phi_half = phi_b + lnpr * rt;
            (phi_full, phi_full * ctx.inv_rg)
        } else {
            (0.0, 0.0)
        };

        if k_canon == nlev - 1 {
            self.hist[lj].p1 = pf;
            self.hist[lj].t1 = tk;
            self.hist[lj].phi1 = phi_f;
            if MODE == 1 {
                self.q_hist[lj][0] = qk_opt.unwrap_or(0.0);
            }
            if MODE == 2 {
                let wmo = &mut self.wmo[lj];
                wmo.z1 = z_k;
                wmo.ln_p1 = fast_ln_f64(pf);
            }
            if MODE == 4 {
                let wmo4 = &mut self.wmo4[lj];
                wmo4.p1_pow = pf.powf(ctx.rkappa);
                wmo4.phi1 = phi_f;
            }
            return false;
        }

        if k_canon == nlev - 2 {
            let ln_pf = if MODE == 2 {
                let ln_p = fast_ln_f64(pf);
                if self.eval_wmo_new_cand(lj, ctx, k_canon, z_k, tk, ln_p, false) {
                    return true;
                }
                ln_p
            } else {
                0.0
            };
            if MODE == 4 {
                let pk_up = pf.powf(ctx.rkappa);
                let h_cur = self.hist[lj];
                let p1_pow = self.wmo4[lj].p1_pow;
                let (zpmk, zpm, _, zdtdz) = eval_troplev_wmo_layer(
                    pk_up,
                    p1_pow,
                    tk,
                    h_cur.t1,
                    ctx.rkappa,
                    ctx.inv_rkappa,
                    ctx.rg,
                    ctx.rd,
                );
                let wmo4 = &mut self.wmo4[lj];
                wmo4.zpm0 = zpm;
                wmo4.zpmk0 = zpmk;
                wmo4.zdtdz0 = zdtdz;
                wmo4.p1_pow = pk_up;
                wmo4.phi1 = phi_f;
            }
            self.shift_history::<MODE>(lj, pf, tk, phi_f, qk_opt, z_k, ln_pf);
            return false;
        }

        // k_canon <= nlev - 3
        let mut ln_pf = 0.0;
        if MODE == 2 {
            ln_pf = fast_ln_f64(pf);
            if self.eval_wmo_new_cand(lj, ctx, k_canon, z_k, tk, ln_pf, true) {
                return true;
            }
        } else if MODE == 4 && self.eval_wmo4_step(lj, ctx, k_canon, pf, tk, phi_f) {
            return true;
        }

        // Exact bottom-up OpenIFS TROPLEV (`MODE == 0`/`1`/`3` primary; `MODE == 2`/`4` fallback)
        if k_canon == nlev - 3 {
            self.record_output(lj, (nlev - 2) as i32, pf, tk, phi_f);
        }
        let h_cur = self.hist[lj];
        if k_canon < nlev - 3 && h_cur.p1 > ctx.config.troplev_p_max_pa {
            self.record_output(lj, (k_canon + 1) as i32, pf, tk, phi_f);
        }
        if (ctx.config.troplev_p_min_pa..=ctx.config.troplev_p_max_pa).contains(&pf) {
            if MODE == 1 {
                let qk = qk_opt.unwrap_or(0.0);
                let q2 = self.q_hist[lj][1];
                if qk > ctx.config.troplev_q_min && q2 > ctx.config.troplev_q_lower {
                    self.record_output(lj, (k_canon + 1) as i32, pf, tk, phi_f);
                }
            } else if MODE == 3 {
                let qk = qk_opt.unwrap_or(0.0);
                if qk > ctx.config.troplev_q_min
                    && eval_troplev_stability_hit(
                        pf,
                        h_cur.p1,
                        h_cur.p2,
                        tk,
                        h_cur.t1,
                        h_cur.t2,
                        ctx.stab_coeff,
                        ctx.rkappa,
                    )
                {
                    let pk0 = pf.powf(ctx.rkappa);
                    let pk1 = h_cur.p1.powf(ctx.rkappa);
                    let za = (h_cur.t1 - tk) / (pk1 - pk0);
                    let zb = tk - za * pk0;
                    let zpmk = 0.5 * (pk1 + pk0);
                    let ztm = zpmk * za + zb;
                    let mut zpm = zpmk.powf(ctx.inv_rkappa);
                    let zp600m =
                        zpm + ctx.config.troplev_layer_depth_m * ctx.rg * zpm / (ctx.rd * ztm);

                    let ilevm2 = nlev - 2;
                    let mut jjlev = k_canon + 1;
                    let mut p_prev_pow = pk1;
                    while jjlev <= ilevm2 && zpm <= zp600m {
                        let idx_next_canon = jjlev + 1;
                        let idx_raw = if ctx.reversed {
                            nlev - 1 - idx_next_canon
                        } else {
                            idx_next_canon
                        };
                        let p_t = ak[idx_raw] + bk[idx_raw] * ps_j;
                        let p_b = ak[idx_raw + 1] + bk[idx_raw + 1] * ps_j;
                        let p_next_pow = (0.5 * (p_t + p_b)).powf(ctx.rkappa);
                        zpm = (0.5 * (p_next_pow + p_prev_pow)).powf(ctx.inv_rkappa);
                        p_prev_pow = p_next_pow;
                        jjlev += 1;
                    }
                    if self.q_lower_mask[lj].get(jjlev - 1) {
                        self.record_output(lj, (k_canon + 1) as i32, pf, tk, phi_f);
                    }
                }
            } else {
                let p1 = h_cur.p1;
                let p2 = h_cur.p2;
                let t1 = h_cur.t1;
                let t2 = h_cur.t2;
                if !(pf.is_finite()
                    & p1.is_finite()
                    & p2.is_finite()
                    & tk.is_finite()
                    & t1.is_finite()
                    & t2.is_finite())
                {
                    let (nan_lvl, nan_p, nan_t, nan_phi) = if !pf.is_finite() || !tk.is_finite() {
                        ((k_canon + 1) as i32, pf, tk, phi_f)
                    } else if !p1.is_finite() || !t1.is_finite() {
                        ((k_canon + 2) as i32, p1, t1, h_cur.phi1)
                    } else {
                        ((k_canon + 3) as i32, p2, t2, h_cur.phi2)
                    };
                    self.record_output(lj, nan_lvl, nan_p, nan_t, nan_phi);
                } else if eval_troplev_stability_hit(
                    pf,
                    p1,
                    p2,
                    tk,
                    t1,
                    t2,
                    ctx.stab_coeff,
                    ctx.rkappa,
                ) {
                    self.record_output(lj, (k_canon + 1) as i32, pf, tk, phi_f);
                }
            }
        } else if (MODE == 0 || MODE == 2 || MODE == 4) && !pf.is_finite() {
            self.record_output(lj, (k_canon + 1) as i32, pf, tk, phi_f);
        } else if k_canon == 0 && pf > ctx.config.troplev_p_max_pa {
            self.record_output(lj, 1, pf, tk, phi_f);
        }

        let req_mask = if MODE == 1 || MODE == 3 { 3 } else { 1 };
        let has_req = (self.hist[lj].valid & req_mask) == req_mask;
        let can_exit = has_req
            && if MODE == 2 {
                let wmo_empty = self.wmo[lj].queue.is_empty();
                pf < ctx.config.wmo_p_min_pa && pf < ctx.config.troplev_p_min_pa && wmo_empty
            } else if MODE == 4 {
                let wmo4_st = &self.wmo4[lj];
                pf < ctx.config.troplev_p_min_pa
                    && h_cur.p1 < ctx.config.troplev_p_min_pa
                    && wmo4_st.zpm0 < ctx.config.troplev_p_min_pa
                    && wmo4_st.queue.is_empty()
            } else {
                pf < ctx.config.troplev_p_min_pa
            };
        if can_exit {
            self.done[lj] = 1;
            return true;
        }

        self.shift_history::<MODE>(lj, pf, tk, phi_f, qk_opt, z_k, ln_pf);
        false
    }
}

impl StreamingTropopauseAccumulator {
    fn finalize_tropo_outputs(
        &self,
        level_index: &mut [i32],
        pressure: &mut [f64],
        temperature: &mut [f64],
        mut geopotential: Option<&mut [f64]>,
    ) {
        self.resolve_pending_wmo_into(
            level_index,
            pressure,
            temperature,
            geopotential.as_deref_mut(),
        );
        let req_mask = if self.mode == 1 || self.mode == 3 {
            3
        } else {
            1
        };
        for (j, h) in self.hist.iter().enumerate() {
            if (h.valid & req_mask) != req_mask {
                level_index[j] = -1;
                pressure[j] = f64::NAN;
                temperature[j] = f64::NAN;
                if let Some(ref mut gz) = geopotential {
                    gz[j] = f64::NAN;
                }
            }
        }
        if self.reversed {
            let nlev_plus_1 = self.nlev as i32 + 1;
            for lvl in level_index.iter_mut() {
                if *lvl >= 1 {
                    *lvl = nlev_plus_1 - *lvl;
                }
            }
        }
    }
}

impl StreamingAccumulator for StreamingTropopauseAccumulator {
    type Output = TropopauseResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = (self.hist.len() * std::mem::size_of::<TropColHist>()) as u64
            + (self.q_hist.len() * std::mem::size_of::<[f64; 2]>()) as u64
            + (self.q_lower_mask.len() * std::mem::size_of::<QLowerMask>()) as u64
            + (self.phi_half.len() * std::mem::size_of::<f64>()) as u64
            + (self.wmo.len() * std::mem::size_of::<WmoColState>()) as u64
            + (self.wmo4.len() * std::mem::size_of::<Wmo4ColState>()) as u64
            + (self.out_p.len() * std::mem::size_of::<f64>()) as u64
            + (self.out_t.len() * std::mem::size_of::<f64>()) as u64
            + (self.out_z.len() * std::mem::size_of::<f64>()) as u64
            + (self.out_level.len() * std::mem::size_of::<i32>()) as u64
            + self.seam.memory_bytes();
        let active_fields = 1 + usize::from(self.mode == 1 || self.mode == 3);
        let per_level_input_bytes = (self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64)
            .saturating_mul(active_fields as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * (8 * active_fields as u64);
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
        self.seam.reset();
        if self.has_invalid_ps {
            mark_invalid_ps_columns(&mut self.seam, &self.ps);
        }
        reset_vec_with(&mut self.hist, self.ncol, TropColHist::default());
        if self.mode == 1 {
            reset_vec_with(&mut self.q_hist, self.ncol, [f64::NAN; 2]);
        }
        if self.mode == 3 {
            reset_vec_with(&mut self.q_lower_mask, self.ncol, QLowerMask::default());
        }
        if self.need_gpgeo {
            if let Some(ref orog) = self.orog_init {
                if self.phi_half.len() == self.ncol {
                    self.phi_half.copy_from_slice(orog);
                } else {
                    self.phi_half = orog.clone();
                }
            } else {
                reset_vec_with(&mut self.phi_half, self.ncol, 0.0);
            }
        }
        if self.mode == 2 {
            reset_vec_with(&mut self.wmo, self.ncol, WmoColState::default());
        }
        if self.mode == 4 {
            reset_vec_with(&mut self.wmo4, self.ncol, Wmo4ColState::default());
        }
        reset_vec_with(&mut self.out_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.out_t, self.ncol, f64::NAN);
        if self.want_geop {
            reset_vec_with(&mut self.out_z, self.ncol, f64::NAN);
        }
        reset_vec_with(&mut self.out_level, self.ncol, -1_i32);
        self.has_q.reset();
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingTropopauseAccumulator::finalize", true)?;
        let mut level_index = self.out_level.clone();
        let mut pressure = self.out_p.clone();
        let mut temperature = self.out_t.clone();
        let mut geopotential = self.want_geop.then(|| self.out_z.clone());
        self.finalize_tropo_outputs(
            &mut level_index,
            &mut pressure,
            &mut temperature,
            geopotential.as_deref_mut(),
        );
        Ok(TropopauseResult {
            level_index,
            pressure,
            temperature,
            geopotential,
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        self.seam
            .ensure_finalizable("StreamingTropopauseAccumulator::finalize", true)?;
        let mut level_index = take_or_clone_vec(&mut self.out_level, consume);
        let mut pressure = take_or_clone_vec(&mut self.out_p, consume);
        let mut temperature = take_or_clone_vec(&mut self.out_t, consume);
        let mut geopotential = self
            .want_geop
            .then(|| take_or_clone_vec(&mut self.out_z, consume));
        self.finalize_tropo_outputs(
            &mut level_index,
            &mut pressure,
            &mut temperature,
            geopotential.as_deref_mut(),
        );
        if consume {
            drop(std::mem::take(&mut self.hist));
            drop(std::mem::take(&mut self.q_hist));
            drop(std::mem::take(&mut self.q_lower_mask));
            drop(std::mem::take(&mut self.phi_half));
            drop(std::mem::take(&mut self.wmo));
            drop(std::mem::take(&mut self.wmo4));
            self.consumed = true;
        }
        Ok(TropopauseResult {
            level_index,
            pressure,
            temperature,
            geopotential,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::{diagnose_srh_hybrid_with_options, fpcica_hybrid, StormMotionMode};
    use crate::weather::{
        diagnose_cloud_base_hybrid, diagnose_freezing_level_hybrid,
        diagnose_precipitation_type_hybrid_with_thresholds, diagnose_wind_gust_with_options,
        PtypeThresholds,
    };
    use crate::{StridedLayout, SurfaceLayout};

    #[test]
    fn streaming_wind_gust_uses_scalar_shear_not_vector_shear() {
        let p_half = [60_000.0_f64, 80_000.0, 90_000.0, 100_000.0, 102_000.0];
        let ak = p_half;
        let bk = [0.0_f64; 5];
        let ps = [101_000.0_f64; 2];
        let u10 = [8.0_f64, 8.0];
        let v10 = [6.0_f64, 6.0];
        // Full pressures: k=0 -> 700, k=1 -> 850, k=2 -> 950, k=3 -> 1010 hPa.
        // Column 0 turns 90 deg at constant speed 10 m/s -> scalar shear = 0.0 (vector diff = 14.14 m/s).
        // Column 1 accelerates from 8 m/s at 950 hPa to 15 m/s at 850 hPa -> scalar shear = 7.0 m/s.
        let nlev = 4_usize;
        let ncol = 2_usize;
        let mut u = vec![0.0_f64; ncol * nlev];
        let mut v = vec![0.0_f64; ncol * nlev];
        // col 0
        u[1] = 0.0;
        v[1] = 10.0; // 850 hPa
        u[2] = 10.0;
        v[2] = 0.0; // 950 hPa
                    // col 1
        u[nlev + 1] = 0.0;
        v[nlev + 1] = 15.0; // 850 hPa
        u[nlev + 2] = 8.0;
        v[nlev + 2] = 0.0; // 950 hPa

        let mut acc =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.3, 8).unwrap();
        let done_1 = acc
            .update_chunk(
                2,
                4,
                &u_slice_cols(&u, ncol, nlev, 2, 4),
                &u_slice_cols(&v, ncol, nlev, 2, 4),
                ncol,
                1,
            )
            .unwrap();
        assert!(!done_1);
        let done_2 = acc
            .update_chunk(
                0,
                2,
                &u_slice_cols(&u, ncol, nlev, 0, 2),
                &u_slice_cols(&v, ncol, nlev, 0, 2),
                ncol,
                1,
            )
            .unwrap();
        assert!(done_2);
        let stream_out = acc.finalize().unwrap();

        let mono_out = diagnose_wind_gust_with_options(
            &u10,
            Some(&v10),
            None,
            None,
            None,
            None,
            None,
            Some(&[0.0, 0.0]),
            Some(&[10.0, 15.0]),
            Some(&[10.0, 8.0]),
            Some(&[0.0, 0.0]),
            None,
            7.71,
            0.3,
            1000.0,
            0.03,
            0.0,
            0.0,
            None,
            0.4,
        )
        .unwrap();

        let mut acc_zero =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.0, 8).unwrap();
        acc_zero.update_chunk(0, 4, &u, &v, ncol, 1).unwrap();
        let zero_conv = acc_zero.finalize().unwrap();

        assert!((stream_out[0] - zero_conv[0]).abs() < 1.0e-12);
        assert!((stream_out[0] - mono_out[0]).abs() < 1.0e-12);
        assert!((stream_out[1] - mono_out[1]).abs() < 1.0e-12);
        assert!((stream_out[1] - (zero_conv[1] + 0.3 * 7.0)).abs() < 1.0e-12);
    }

    #[test]
    fn streaming_wind_gust_matches_monolithic_with_surface_turbulence_and_precip() {
        let ak = [0.0_f64; 6];
        let bk = [0.50_f64, 0.80, 0.90, 0.92, 0.98, 1.00];
        // cols 0..4 (ps = 1000 hPa) have p_full = [650, 850, 910, 950, 990] hPa.
        // col 4 (ps = 900 hPa) has max p_full = 891 hPa < 950 hPa; col 5 (ps = 780 hPa) < 850 hPa.
        let ps = [
            100_000.0, 100_000.0, 100_000.0, 100_000.0, 90_000.0, 78_000.0,
        ];
        let ncol = ps.len();
        let nlev = ak.len() - 1;
        let u10 = [5.0, 10.0, 12.0, 8.0, 7.0, 14.0];
        let v10 = [-3.0, 4.0, -5.0, 2.0, 1.0, -2.0];
        let u_star = [0.45, 0.72, 0.35, 0.55, 0.60, 0.80];
        let roughness = [0.02, 0.15, 0.05, 0.01, 0.03, 0.20];
        let obukhov = [-20.0, 80.0, -5.0, 1.0e6, -15.0, 30.0];
        let conv_precip = [0.0, 2.0e-3, 5.0e-4, 1.5e-3, 2.0e-3, 2.0e-3];

        // Exact 850 hPa at k=1 and exact 950 hPa at k=3 for cols 0..4.
        let mut u = vec![0.0_f64; ncol * nlev];
        let mut v = vec![0.0_f64; ncol * nlev];
        let mut u850_ref = vec![f64::NAN; ncol];
        let mut v850_ref = vec![f64::NAN; ncol];
        let mut u950_ref = vec![f64::NAN; ncol];
        let mut v950_ref = vec![f64::NAN; ncol];
        for j in 0..ncol {
            for k in 0..nlev {
                u[j * nlev + k] = 6.0 + 3.0 * (nlev - 1 - k) as f64 + 0.5 * j as f64;
                v[j * nlev + k] = -2.0 + 2.5 * (nlev - 1 - k) as f64 - 0.3 * j as f64;
            }
            if j < 4 {
                u850_ref[j] = u[j * nlev + 1];
                v850_ref[j] = v[j * nlev + 1];
                u950_ref[j] = u[j * nlev + 3];
                v950_ref[j] = v[j * nlev + 3];
            }
        }

        let mono = diagnose_wind_gust_with_options(
            &u10,
            Some(&v10),
            Some(&u_star),
            Some(&roughness),
            Some(&obukhov),
            None,
            None,
            Some(&u850_ref),
            Some(&v850_ref),
            Some(&u950_ref),
            Some(&v950_ref),
            Some(&conv_precip),
            7.2,
            0.3,
            900.0,
            0.03,
            1.0e-4,
            1.0e-3,
            None,
            0.4,
        )
        .unwrap();

        let opts = WindGustOptions {
            u_star: Some(&u_star),
            roughness_length: Some(&roughness),
            obukhov_length: Some(&obukhov),
            convective_precip: Some(&conv_precip),
            c_ugn: 7.2,
            c_conv: 0.3,
            pbl_height: 900.0,
            conv_precip_threshold: 1.0e-4,
            conv_precip_scale: 1.0e-3,
            ..Default::default()
        };
        // Column-major `(ncol, cl)` streaming.
        let mut acc = StreamingWindGustAccumulator::new_hybrid_with_options(
            &ak, &bk, &ps, &u10, &v10, opts, 8,
        )
        .unwrap();
        for (ks, ke) in [(3, 5), (1, 3), (0, 1)] {
            let uc = u_slice_cols(&u, ncol, nlev, ks, ke);
            let vc = u_slice_cols(&v, ncol, nlev, ks, ke);
            if acc.update_chunk(ks, ke, &uc, &vc, ncol, 1).unwrap() {
                break;
            }
        }
        let stream = acc.finalize_with_consume(true).unwrap();
        for j in 0..ncol {
            assert!(
                (stream[j] - mono[j]).abs() <= 1.0e-12,
                "col {j}: stream={} != mono={}",
                stream[j],
                mono[j]
            );
        }
        // Lifecycle reuse after consuming finalize: reset() + re-stream must match identically.
        acc.reset();
        for (ks, ke) in [(3, 5), (1, 3), (0, 1)] {
            let uc = u_slice_cols(&u, ncol, nlev, ks, ke);
            let vc = u_slice_cols(&v, ncol, nlev, ks, ke);
            if acc.update_chunk(ks, ke, &uc, &vc, ncol, 1).unwrap() {
                break;
            }
        }
        let reused = acc.finalize().unwrap();
        for j in 0..ncol {
            assert!(
                (reused[j] - mono[j]).abs() <= 1.0e-12,
                "reused col {j}: reused={} != mono={}",
                reused[j],
                mono[j]
            );
        }

        // Level-major `(1, cl, ncol)` strided streaming + thermal t2m / t_skin proxy.
        let t2m = [288.0; 6];
        let t_skin = [294.0, 286.0, 290.0, 288.0, 292.0, 280.0];
        let mono_t = diagnose_wind_gust_with_options(
            &u10,
            Some(&v10),
            None,
            Some(&roughness),
            None,
            Some(&t2m),
            Some(&t_skin),
            Some(&u850_ref),
            Some(&v850_ref),
            Some(&u950_ref),
            Some(&v950_ref),
            Some(&conv_precip),
            7.71,
            0.3,
            1000.0,
            0.03,
            0.0,
            0.0,
            None,
            0.4,
        )
        .unwrap();
        let mut acc_t = StreamingWindGustAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            &u10,
            &v10,
            WindGustOptions {
                roughness_length: Some(&roughness),
                t2m: Some(&t2m),
                t_skin: Some(&t_skin),
                convective_precip: Some(&conv_precip),
                c_conv: 0.3,
                ..Default::default()
            },
            8,
        )
        .unwrap();
        for (ks, ke) in [(3, 5), (1, 3), (0, 1)] {
            let uc = u_slice_level_major(&u, ncol, nlev, ks, ke);
            let vc = u_slice_level_major(&v, ncol, nlev, ks, ke);
            if acc_t.update_chunk(ks, ke, &uc, &vc, 1, ncol).unwrap() {
                break;
            }
        }
        let stream_t = acc_t.finalize().unwrap();
        for j in 0..ncol {
            assert!(
                (stream_t[j] - mono_t[j]).abs() <= 1.0e-12,
                "thermal col {j}: stream={} != mono={}",
                stream_t[j],
                mono_t[j]
            );
        }
    }

    fn u_slice_cols(arr: &[f64], ncol: usize, nlev: usize, ks: usize, ke: usize) -> Vec<f64> {
        let cl = ke - ks;
        let mut out = Vec::with_capacity(ncol * cl);
        for j in 0..ncol {
            out.extend_from_slice(&arr[j * nlev + ks..j * nlev + ke]);
        }
        out
    }

    fn u_slice_level_major<T: Copy>(
        arr: &[T],
        ncol: usize,
        nlev: usize,
        ks: usize,
        ke: usize,
    ) -> Vec<T> {
        let cl = ke - ks;
        let mut out = Vec::with_capacity(cl * ncol);
        for lk in 0..cl {
            for j in 0..ncol {
                out.push(arr[j * nlev + ks + lk]);
            }
        }
        out
    }

    #[test]
    fn streaming_ptype_matches_monolithic_all_regimes_dry_and_wet_bulb() {
        let ak = [0.0_f64; 7];
        let bk = [0.50, 0.70, 0.85, 0.92, 0.97, 0.99, 1.00];
        let nlev = 6_usize;
        let ncol = 8_usize;
        let ps = [100_000.0_f64; 8];
        let t_cols: [[f64; 6]; 8] = [
            // 0: dry column (warm profile masked to 0 by precip=0)
            [260.0, 270.0, 276.0, 278.0, 280.0, 282.0],
            // 1: rain
            [260.0, 270.0, 276.0, 278.0, 280.0, 282.0],
            // 3: freezing rain (warm nose aloft, shallow subfreezing surface layer)
            [260.0, 276.0, 276.0, 275.0, 272.15, 270.15],
            // 5: snow (all subfreezing)
            [255.0, 260.0, 265.0, 268.0, 270.0, 271.0],
            // 6: wet snow (shallow barely-above-freezing surface layer)
            [255.0, 262.0, 268.0, 271.15, 273.35, 273.65],
            // 7: rain/snow mixture (sleet: modest surface melting + cold aloft)
            [255.0, 262.0, 268.0, 271.15, 274.15, 275.35],
            // 8: ice pellets (warm nose aloft + deep cold surface refreezing layer)
            [255.0, 275.5, 275.5, 260.0, 260.0, 260.0],
            // NaN precip column -> also dry 0.0 (never NaN)
            [260.0, 270.0, 276.0, 278.0, 280.0, 282.0],
        ];
        let t_flat: Vec<f64> = t_cols.iter().flat_map(|c| c.iter().copied()).collect();
        let q_flat = vec![2.5e-3_f64; ncol * nlev];
        let precip = [
            0.0,
            1.0e-3,
            1.0e-3,
            1.0e-3,
            1.0e-3,
            1.0e-3,
            1.0e-3,
            f64::NAN,
        ];
        let t_sfc = [283.0, 283.0, 270.15, 271.0, 273.65, 275.35, 260.0, 283.0];
        let mut thresholds = PtypeThresholds::default();
        thresholds.pa_weak_nose_frzr = 5.6;

        for use_wet_bulb in [false, true] {
            let mono = diagnose_precipitation_type_hybrid_with_thresholds(
                StridedLayout::Full3D(&t_flat),
                use_wet_bulb.then_some(StridedLayout::Full3D(&q_flat)),
                &ak,
                &bk,
                SurfaceLayout::Full2D(&ps),
                Some(SurfaceLayout::Full2D(&t_sfc)),
                Some(SurfaceLayout::Full2D(&precip)),
                ncol,
                nlev,
                1,
                use_wet_bulb,
                1.0e-5,
                None,
                &thresholds,
            )
            .unwrap();

            if !use_wet_bulb {
                let mut sorted = mono.clone();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(sorted, vec![0, 1, 3, 5, 6, 7, 8]);
            }

            // Column-major `(ncol, cl)` with 2-level chunks + consume + reset reuse.
            let mut acc_cm = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak,
                &bk,
                &ps,
                PtypeOptions {
                    top_pressure_pa: 0.0,
                    constants: None,
                    thresholds: Some(thresholds),
                    t_sfc: Some(&t_sfc),
                    use_wet_bulb,
                    precip_threshold: 1.0e-5,
                },
                8,
            )
            .unwrap();
            for (ks, ke) in [(4, 6), (2, 4), (0, 2)] {
                let tc = u_slice_cols(&t_flat, ncol, nlev, ks, ke);
                let qc = u_slice_cols(&q_flat, ncol, nlev, ks, ke);
                if acc_cm
                    .update_chunk_with_humidity(
                        ks,
                        ke,
                        &tc,
                        use_wet_bulb.then_some(qc.as_slice()),
                        Some(&precip),
                        ncol,
                        1,
                    )
                    .unwrap()
                {
                    break;
                }
            }
            let out_cm = acc_cm.finalize_with_consume(true).unwrap();
            for j in 0..ncol {
                assert!(out_cm[j].is_finite(), "col {j} must be finite");
                assert_eq!(
                    out_cm[j],
                    f64::from(mono[j]),
                    "cm wb={use_wet_bulb} col {j}"
                );
            }

            // Lifecycle reuse after consuming finalize: reset() + 1-level level-major chunks.
            acc_cm.reset();
            for ks in (0..nlev).rev() {
                let tc = u_slice_level_major(&t_flat, ncol, nlev, ks, ks + 1);
                let qc = u_slice_level_major(&q_flat, ncol, nlev, ks, ks + 1);
                if acc_cm
                    .update_chunk_with_humidity(
                        ks,
                        ks + 1,
                        &tc,
                        use_wet_bulb.then_some(qc.as_slice()),
                        Some(&precip),
                        1,
                        ncol,
                    )
                    .unwrap()
                {
                    break;
                }
            }
            let out_lm = acc_cm.finalize().unwrap();
            for j in 0..ncol {
                assert_eq!(
                    out_lm[j],
                    f64::from(mono[j]),
                    "lm wb={use_wet_bulb} col {j}"
                );
            }
        }
    }

    #[test]
    fn streaming_tropopause_matches_monolithic_all_modes_and_inversions() {
        use crate::diagnostics::{diagnose_tropopause_hybrid_with_config, TropopauseConfig};

        let nlev = 30usize;
        let ncol = 6usize;
        let ps = vec![
            101_325.0, 99_500.0, 97_000.0, 100_000.0, 95_000.0, 102_000.0,
        ];
        let orog = vec![0.0, 2500.0, 5000.0, 1200.0, 4000.0, 100.0];
        let mut ak = Vec::with_capacity(nlev + 1);
        let mut bk = Vec::with_capacity(nlev + 1);
        // Log-like sigma/hybrid grid spanning ~10 hPa to surface (~700-1500 m per layer in UTLS)
        for j in 0..=nlev {
            let eta = j as f64 / nlev as f64;
            let p_ref = 1000.0 * (101_325.0_f64 / 1000.0).powf(eta);
            let b = eta.powf(2.0);
            ak.push(p_ref * (1.0 - b));
            bk.push(b);
        }
        ak[0] = 0.0;
        bk[0] = 0.0;

        let mut t_flat = vec![0.0_f64; ncol * nlev];
        let mut q_flat = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                let pf = 0.5 * (ak[k] + bk[k] * ps[j] + ak[k + 1] + bk[k + 1] * ps[j]);
                let p_hpa = pf / 100.0;
                let (tk, qk) = match j {
                    // Col 0: Tropical high tropopause (~95 hPa)
                    0 => {
                        let t = if p_hpa >= 95.0 {
                            200.0 + 95.0 * (p_hpa / 1000.0).ln().exp() * 0.0 + (p_hpa - 95.0) * 0.10
                        } else {
                            200.0 + (95.0 - p_hpa) * 0.25
                        };
                        (t, if p_hpa > 200.0 { 4e-3 } else { 2e-6 })
                    }
                    // Col 1: Mid-latitude with shallow tropospheric inversion (~420-380 hPa, <2km) that FAILS 2km check, true trop at ~220 hPa
                    1 => {
                        let t = if p_hpa > 430.0 {
                            245.0 + (p_hpa - 430.0) * 0.07
                        } else if p_hpa > 370.0 {
                            245.0 + (430.0 - p_hpa) * 0.01 // shallow stable layer (~1 km)
                        } else if p_hpa > 220.0 {
                            245.6 - (370.0 - p_hpa) * 0.14 // steep lapse resumes above (~8 K/km)
                        } else {
                            224.6 + (220.0 - p_hpa) * 0.08
                        };
                        (t, if p_hpa > 300.0 { 1e-3 } else { 1.5e-6 })
                    }
                    // Col 2: Polar low tropopause (~340 hPa)
                    2 => {
                        let t = if p_hpa > 340.0 {
                            222.0 + (p_hpa - 340.0) * 0.06
                        } else {
                            222.0 + (340.0 - p_hpa) * 0.02
                        };
                        (t, if p_hpa > 400.0 { 5e-4 } else { 1e-6 })
                    }
                    // Col 3: Steep adiabatic everywhere (NO WMO crossing -> falls back to TROPLEV)
                    3 => (190.0 + 110.0 * (p_hpa / 1000.0).powf(0.286), 3e-6),
                    // Col 4: Top-of-column isothermal cap near 55 hPa (passes checked_any cleanly)
                    4 => {
                        let t = if p_hpa > 60.0 {
                            205.0 + (p_hpa - 60.0) * 0.09
                        } else {
                            205.0
                        };
                        (t, 2.5e-6)
                    }
                    // Col 5: Multiple shallow inversions in 350-250 hPa before permanent tropopause at ~160 hPa
                    _ => {
                        let t = if p_hpa > 160.0 {
                            let base = 212.0 + (p_hpa - 160.0) * 0.095;
                            if (290.0..=320.0).contains(&p_hpa) {
                                base + 1.2
                            } else {
                                base
                            }
                        } else {
                            212.0 + (160.0 - p_hpa) * 0.05
                        };
                        (t, if p_hpa > 180.0 { 8e-4 } else { 1e-6 })
                    }
                };
                t_flat[j * nlev + k] = tk;
                q_flat[j * nlev + k] = qk;
            }
        }

        let tc = ThermodynamicConstants::default();
        let cfg = TropopauseConfig::default();

        for mode in [0_u8, 1_u8, 2_u8, 3_u8, 4_u8] {
            for with_orog in [false, true] {
                let orog_opt = with_orog.then_some(orog.as_slice());
                let mono = diagnose_tropopause_hybrid_with_config(
                    &t_flat,
                    Some(&q_flat),
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps,
                    orog_opt,
                    mode,
                    Some(&tc),
                    &cfg,
                )
                .unwrap();

                for cl in [1usize, 3, 7, nlev] {
                    // Column-major `(ncol, cl)`
                    let mut acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                        &ak,
                        &bk,
                        &ps,
                        TropopauseOptions {
                            mode,
                            config: Some(cfg),
                            orography_geopotential: orog_opt,
                            constants: Some(&tc),
                        },
                        8,
                    )
                    .unwrap();

                    let mut fed_chunks = 0usize;
                    let total_chunks = nlev.div_ceil(cl);
                    let mut ke = nlev;
                    while ke > 0 {
                        let ks = ke.saturating_sub(cl);
                        let tc_c = u_slice_cols(&t_flat, ncol, nlev, ks, ke);
                        let qc_c = u_slice_cols(&q_flat, ncol, nlev, ks, ke);
                        fed_chunks += 1;
                        if acc
                            .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), ncol, 1)
                            .unwrap()
                        {
                            break;
                        }
                        ke = ks;
                    }
                    if cl == 1 && mode != 2 {
                        assert!(
                            fed_chunks < total_chunks,
                            "expected early exit for mode={mode}"
                        );
                    }

                    let got = acc.finalize_with_consume(true).unwrap();
                    assert_eq!(
                        got.level_index, mono.level_index,
                        "mode={mode} cl={cl} orog={with_orog}"
                    );
                    for j in 0..ncol {
                        assert!(
                            (got.pressure[j] - mono.pressure[j]).abs() <= 1e-10,
                            "p diff col {j} mode={mode} cl={cl} orog={with_orog}: got={} ref={}",
                            got.pressure[j],
                            mono.pressure[j]
                        );
                        assert!(
                            (got.temperature[j] - mono.temperature[j]).abs() <= 1e-10,
                            "t diff col {j} mode={mode}"
                        );
                    }
                    if let (Some(gz), Some(mz)) = (&got.geopotential, &mono.geopotential) {
                        for j in 0..ncol {
                            assert!(
                                (gz[j] - mz[j]).abs() <= 1e-7,
                                "z diff col {j} mode={mode}: got={} ref={}",
                                gz[j],
                                mz[j]
                            );
                        }
                    } else {
                        assert!(got.geopotential.is_none() && mono.geopotential.is_none());
                    }

                    // Reuse after consuming finalize via reset() with strided level-major layout + f32
                    if cl == 3 && !with_orog {
                        acc.reset();
                        let t32: Vec<f32> = t_flat.iter().map(|&v| v as f32).collect();
                        let q32: Vec<f32> = q_flat.iter().map(|&v| v as f32).collect();
                        let mono32 = diagnose_tropopause_hybrid_with_config(
                            &t32,
                            Some(&q32),
                            ncol,
                            nlev,
                            &ak,
                            &bk,
                            &ps,
                            None,
                            mode,
                            Some(&tc),
                            &cfg,
                        )
                        .unwrap();
                        let mut ke2 = nlev;
                        while ke2 > 0 {
                            let ks2 = ke2.saturating_sub(cl);
                            let tc_lm = u_slice_level_major(&t32, ncol, nlev, ks2, ke2);
                            let qc_lm = u_slice_level_major(&q32, ncol, nlev, ks2, ke2);
                            if acc
                                .update_chunk_with_humidity(ks2, ke2, &tc_lm, Some(&qc_lm), 1, ncol)
                                .unwrap()
                            {
                                break;
                            }
                            ke2 = ks2;
                        }
                        let got32 = acc.finalize().unwrap();
                        assert_eq!(
                            got32.level_index, mono32.level_index,
                            "f32 reset mode={mode}"
                        );
                        for j in 0..ncol {
                            let ref_p = f64::from(mono32.pressure[j]);
                            assert!(
                                (got32.pressure[j] - ref_p).abs() <= ref_p.abs() * 1e-6 + 1e-4,
                                "f32 p diff col {j} mode={mode}: got={} ref={ref_p}",
                                got32.pressure[j],
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn streaming_tropopause_three_levels_matches_monolithic_all_modes() {
        use crate::diagnostics::{diagnose_tropopause_hybrid_with_config, TropopauseConfig};

        let nlev = 3usize;
        let ncol = 3usize;
        let ps = [101_325.0_f64, 98_500.0, 95_000.0];
        let orog = [0.0_f64, 1500.0, 3200.0];
        let tc = ThermodynamicConstants::default();
        let cfg = TropopauseConfig::default();

        // Case 1: zero-top 3-level hybrid grid with top full-level inside [p_min, p_max]
        // Case 2: high-pressure 3-level hybrid grid with all full-level pressures > troplev_p_max_pa
        let grids: [([f64; 4], [f64; 4], &str); 2] = [
            (
                [0.0, 30_000.0, 20_000.0, 0.0],
                [0.0, 0.10, 0.50, 1.0],
                "standard_nlev3",
            ),
            (
                [50_000.0, 62_000.0, 74_000.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                "high_pressure_nlev3",
            ),
        ];

        let t_flat = vec![
            210.0, 245.0, 285.0, // col 0: standard tropospheric lapse
            225.0, 222.0, 275.0, // col 1: upper inversion
            200.0, 255.0, 290.0, // col 2: steep lapse
        ];
        let q_flat = vec![
            5e-5, 1.5e-3, 6e-3, // col 0: moist lower layer
            1e-6, 2e-5, 5e-4, // col 1: dry upper layer
            8e-5, 2.0e-3, 9e-3, // col 2: moist column
        ];
        let mut t_rev = vec![0.0_f64; ncol * nlev];
        let mut q_rev = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                t_rev[j * nlev + (nlev - 1 - k)] = t_flat[j * nlev + k];
                q_rev[j * nlev + (nlev - 1 - k)] = q_flat[j * nlev + k];
            }
        }

        for (ak, bk, label) in grids {
            let ak_rev: Vec<f64> = ak.iter().copied().rev().collect();
            let bk_rev: Vec<f64> = bk.iter().copied().rev().collect();

            for mode in 0_u8..=4_u8 {
                for with_orog in [false, true] {
                    let orog_opt = with_orog.then_some(orog.as_slice());
                    let mono = diagnose_tropopause_hybrid_with_config(
                        &t_flat,
                        Some(&q_flat),
                        ncol,
                        nlev,
                        &ak,
                        &bk,
                        &ps,
                        orog_opt,
                        mode,
                        Some(&tc),
                        &cfg,
                    )
                    .unwrap();

                    for cl in [1usize, 2, 3] {
                        // Ascending hybrid order (bottom-up chunks)
                        let mut acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                            &ak,
                            &bk,
                            &ps,
                            TropopauseOptions {
                                mode,
                                config: Some(cfg),
                                orography_geopotential: orog_opt,
                                constants: Some(&tc),
                            },
                            8,
                        )
                        .unwrap();

                        let mut ke = nlev;
                        while ke > 0 {
                            let ks = ke.saturating_sub(cl);
                            let tc_c = u_slice_cols(&t_flat, ncol, nlev, ks, ke);
                            let qc_c = u_slice_cols(&q_flat, ncol, nlev, ks, ke);
                            if acc
                                .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), ncol, 1)
                                .unwrap()
                            {
                                break;
                            }
                            ke = ks;
                        }

                        let got = acc.finalize_with_consume(true).unwrap();
                        assert_eq!(
                            got.level_index, mono.level_index,
                            "{label} asc mode={mode} cl={cl} orog={with_orog}"
                        );
                        assert_close_nan(
                            &got.pressure,
                            &mono.pressure,
                            &format!("{label} asc p mode={mode} cl={cl} orog={with_orog}"),
                        );
                        assert_close_nan(
                            &got.temperature,
                            &mono.temperature,
                            &format!("{label} asc t mode={mode} cl={cl} orog={with_orog}"),
                        );
                        if let (Some(gz), Some(mz)) = (&got.geopotential, &mono.geopotential) {
                            assert_close_nan(
                                gz,
                                mz,
                                &format!("{label} asc z mode={mode} cl={cl} orog={with_orog}"),
                            );
                        } else {
                            assert!(got.geopotential.is_none() && mono.geopotential.is_none());
                        }

                        // Reversed hybrid order (top-down raw chunks correspond to canonical bottom-up)
                        let mut acc_rev = StreamingTropopauseAccumulator::new_hybrid_with_options(
                            &ak_rev,
                            &bk_rev,
                            &ps,
                            TropopauseOptions {
                                mode,
                                config: Some(cfg),
                                orography_geopotential: orog_opt,
                                constants: Some(&tc),
                            },
                            8,
                        )
                        .unwrap();

                        let mut ks = 0usize;
                        while ks < nlev {
                            let ke = (ks + cl).min(nlev);
                            let tc_c = u_slice_cols(&t_rev, ncol, nlev, ks, ke);
                            let qc_c = u_slice_cols(&q_rev, ncol, nlev, ks, ke);
                            if acc_rev
                                .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), ncol, 1)
                                .unwrap()
                            {
                                break;
                            }
                            ks = ke;
                        }

                        let got_rev = acc_rev.finalize_with_consume(true).unwrap();
                        let expected_rev_lvl: Vec<i32> = mono
                            .level_index
                            .iter()
                            .map(|&l| if l >= 1 { nlev as i32 + 1 - l } else { l })
                            .collect();
                        assert_eq!(
                            got_rev.level_index, expected_rev_lvl,
                            "{label} rev mode={mode} cl={cl} orog={with_orog}"
                        );
                        assert_close_nan(
                            &got_rev.pressure,
                            &mono.pressure,
                            &format!("{label} rev p mode={mode} cl={cl} orog={with_orog}"),
                        );
                        assert_close_nan(
                            &got_rev.temperature,
                            &mono.temperature,
                            &format!("{label} rev t mode={mode} cl={cl} orog={with_orog}"),
                        );
                        if let (Some(gz), Some(mz)) = (&got_rev.geopotential, &mono.geopotential) {
                            assert_close_nan(
                                gz,
                                mz,
                                &format!("{label} rev z mode={mode} cl={cl} orog={with_orog}"),
                            );
                        } else {
                            assert!(got_rev.geopotential.is_none() && mono.geopotential.is_none());
                        }
                    }
                }
            }
        }
    }

    fn assert_close_nan(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{label}[{idx}]: expected NaN, got {a}");
            } else {
                let tol = 1e-12 + 1e-11 * e.abs();
                assert!(
                    (a - e).abs() <= tol,
                    "{label}[{idx}]: got={a}, ref={e}, diff={}",
                    (a - e).abs()
                );
            }
        }
    }

    fn u_slice_strided(
        arr: &[f64],
        n_outer: usize,
        n_inner: usize,
        nlev: usize,
        ks: usize,
        ke: usize,
    ) -> Vec<f64> {
        let cl = ke - ks;
        let mut out = Vec::with_capacity(n_outer * cl * n_inner);
        for o in 0..n_outer {
            for lk in 0..cl {
                for i in 0..n_inner {
                    let j = o * n_inner + i;
                    out.push(arr[j * nlev + ks + lk]);
                }
            }
        }
        out
    }

    fn reverse_columns(arr: &[f64], ncol: usize, nlev: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(arr.len());
        for j in 0..ncol {
            for k in (0..nlev).rev() {
                out.push(arr[j * nlev + k]);
            }
        }
        out
    }

    #[test]
    fn reversed_hybrid_weather_accumulators_match_monolithic_and_ascending() {
        let nlev = 12_usize;
        let n_outer = 2_usize;
        let n_inner = 3_usize;
        let ncol = n_outer * n_inner;

        let mut ak_top = Vec::with_capacity(nlev + 1);
        let mut bk_top = Vec::with_capacity(nlev + 1);
        for k in 0..=nlev {
            let eta = k as f64 / nlev as f64;
            let bk = ((eta - 0.15) / 0.85).max(0.0).powf(1.4);
            let ak = if k == 0 {
                0.0
            } else {
                500.0 * (1.0 - bk) + 85_000.0 * (eta - bk)
            };
            ak_top.push(ak);
            bk_top.push(bk);
        }
        ak_top[nlev] = 0.0;
        bk_top[nlev] = 1.0;

        let ak_rev: Vec<f64> = ak_top.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk_top.iter().copied().rev().collect();

        let ps = [
            101_325.0, 100_200.0, 99_500.0, 100_800.0, 98_500.0, 101_000.0,
        ];
        let zs = [0.0, 150.0, 400.0, 50.0, 300.0, 10.0];
        let tc = ThermodynamicConstants::default();
        let orog: Vec<f64> = zs.iter().map(|&z| z * tc.g).collect();
        let storm_u = [4.0, 5.0, 3.5, 4.5, 5.5, 3.0];
        let storm_v = [2.0, 1.5, 2.5, 1.0, 2.0, 3.0];

        let mut t_top = vec![0.0_f64; ncol * nlev];
        let mut q_top = vec![0.0_f64; ncol * nlev];
        let mut cc_top = vec![0.0_f64; ncol * nlev];
        let mut u_top = vec![0.0_f64; ncol * nlev];
        let mut v_top = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                let eta = (k as f64 + 0.5) / nlev as f64;
                let idx = j * nlev + k;
                // Columns 0..4 warm & moist at surface for CAPE/CIN and freezing crossing;
                // column 5 cold everywhere for subfreezing surface handling.
                let base_t = if j == 5 {
                    268.0
                } else {
                    298.0 - 2.0 * (j as f64)
                };
                t_top[idx] = 212.0 + (base_t - 212.0) * eta.powf(0.95);
                q_top[idx] = if j == 5 {
                    1.5e-3 * eta
                } else {
                    0.017 * eta.powf(2.4) + 1.0e-5
                };
                cc_top[idx] = if k == nlev - 3 {
                    0.35
                } else if k == nlev - 5 {
                    0.85
                } else {
                    0.02
                };
                u_top[idx] = 3.0 + 18.0 * (1.0 - eta) + 0.4 * j as f64;
                v_top[idx] = -4.0 + 14.0 * eta.sin() + 0.3 * j as f64;
            }
        }

        let t_rev = reverse_columns(&t_top, ncol, nlev);
        let q_rev = reverse_columns(&q_top, ncol, nlev);
        let cc_rev = reverse_columns(&cc_top, ncol, nlev);
        let u_rev = reverse_columns(&u_top, ncol, nlev);
        let v_rev = reverse_columns(&v_top, ncol, nlev);

        // 1. StreamingFreezingLevelAccumulator (all crossing/subfreezing modes)
        for &(cm, sm) in &[
            (FreezingCrossingMode::Highest, SubfreezingMode::Nan),
            (FreezingCrossingMode::Lowest, SubfreezingMode::Surface),
            (FreezingCrossingMode::SurfaceZero, SubfreezingMode::Surface),
        ] {
            let mono = diagnose_freezing_level_hybrid(
                StridedLayout::Full3D(&t_top),
                Some(StridedLayout::Full3D(&q_top)),
                &ak_top,
                &bk_top,
                SurfaceLayout::Full2D(&ps),
                Some(SurfaceLayout::Full2D(&zs)),
                ncol,
                nlev,
                1,
                273.15,
                cm,
                sm,
            )
            .unwrap();

            for &cl in &[nlev, 2, 1] {
                for &strided in &[false, true] {
                    let (no, ni) = if strided {
                        (n_outer, n_inner)
                    } else {
                        (ncol, 1)
                    };
                    let mut acc = StreamingFreezingLevelAccumulator::new_hybrid(
                        &ak_rev,
                        &bk_rev,
                        &ps,
                        Some(&zs),
                        273.15,
                        cm,
                        sm,
                        tc,
                        8,
                    )
                    .unwrap();
                    let mut ks = 0usize;
                    while ks < nlev {
                        let ke = (ks + cl).min(nlev);
                        let tc_c = if strided {
                            u_slice_strided(&t_rev, n_outer, n_inner, nlev, ks, ke)
                        } else {
                            u_slice_cols(&t_rev, ncol, nlev, ks, ke)
                        };
                        let qc_c = if strided {
                            u_slice_strided(&q_rev, n_outer, n_inner, nlev, ks, ke)
                        } else {
                            u_slice_cols(&q_rev, ncol, nlev, ks, ke)
                        };
                        if acc
                            .update_chunk(ks, ke, &tc_c, Some(&qc_c), no, ni)
                            .unwrap()
                        {
                            break;
                        }
                        ks = ke;
                    }
                    let got = acc.finalize_with_consume(true).unwrap();
                    assert_close_nan(&got.height, &mono.height, "fz.height");
                    assert_close_nan(
                        &got.height_above_orography,
                        &mono.height_above_orography,
                        "fz.height_agl",
                    );
                    assert_close_nan(&got.pressure, &mono.pressure, "fz.pressure");
                }
            }
        }

        // 2. StreamingCloudBaseAccumulator
        let mono_cb = diagnose_cloud_base_hybrid(
            StridedLayout::Full3D(&cc_top),
            &ak_top,
            &bk_top,
            SurfaceLayout::Full2D(&ps),
            Some(StridedLayout::Full3D(&t_top)),
            Some(StridedLayout::Full3D(&q_top)),
            Some(SurfaceLayout::Full2D(&zs)),
            ncol,
            nlev,
            1,
            0.2,
            0.5,
            false,
            false,
        )
        .unwrap();
        for &cl in &[nlev, 2, 1] {
            let mut acc_cb = StreamingCloudBaseAccumulator::new_hybrid(
                &ak_rev,
                &bk_rev,
                &ps,
                Some(&zs),
                0.2,
                0.5,
                tc,
                8,
            )
            .unwrap();
            let mut ks = 0usize;
            while ks < nlev {
                let ke = (ks + cl).min(nlev);
                let ccc = u_slice_strided(&cc_rev, n_outer, n_inner, nlev, ks, ke);
                let tc_c = u_slice_strided(&t_rev, n_outer, n_inner, nlev, ks, ke);
                let qc_c = u_slice_strided(&q_rev, n_outer, n_inner, nlev, ks, ke);
                if acc_cb
                    .update_chunk(ks, ke, &ccc, &tc_c, Some(&qc_c), n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
                ks = ke;
            }
            let got_cb = acc_cb.finalize().unwrap();
            assert_close_nan(&got_cb.cloud_base, &mono_cb.cloud_base, "cb.base");
            assert_close_nan(&got_cb.ceiling, &mono_cb.ceiling, "cb.ceiling");
            assert_close_nan(
                &got_cb.cloud_base_above_orography,
                &mono_cb.cloud_base_above_orography,
                "cb.base_agl",
            );
            assert_close_nan(
                &got_cb.ceiling_above_orography,
                &mono_cb.ceiling_above_orography,
                "cb.ceiling_agl",
            );
            assert_close_nan(
                got_cb.cloud_base_pressure.as_deref().unwrap(),
                mono_cb.cloud_base_pressure.as_deref().unwrap(),
                "cb.base_p",
            );
            assert_close_nan(
                got_cb.ceiling_pressure.as_deref().unwrap(),
                mono_cb.ceiling_pressure.as_deref().unwrap(),
                "cb.ceiling_p",
            );
        }

        // 3. StreamingSrhAccumulator
        let mono_srh = diagnose_srh_hybrid_with_options(
            &u_top,
            &v_top,
            &t_top,
            Some(&q_top),
            ncol,
            nlev,
            &ak_top,
            &bk_top,
            &ps,
            &orog,
            3000.0,
            StormMotionMode::Explicit,
            Some(&storm_u),
            Some(&storm_v),
            Some(&tc),
            7.5,
        )
        .unwrap();
        for &cl in &[nlev, 2, 1] {
            let mut acc_srh = StreamingSrhAccumulator::new_hybrid(
                &ak_rev,
                &bk_rev,
                &ps,
                Some(&orog),
                3000.0,
                &storm_u,
                &storm_v,
                tc,
                8,
            )
            .unwrap();
            let mut ks = 0usize;
            while ks < nlev {
                let ke = (ks + cl).min(nlev);
                let uc = u_slice_cols(&u_rev, ncol, nlev, ks, ke);
                let vc = u_slice_cols(&v_rev, ncol, nlev, ks, ke);
                let tc_c = u_slice_cols(&t_rev, ncol, nlev, ks, ke);
                let qc_c = u_slice_cols(&q_rev, ncol, nlev, ks, ke);
                if acc_srh
                    .update_chunk(ks, ke, &uc, &vc, &tc_c, Some(&qc_c), ncol, 1)
                    .unwrap()
                {
                    break;
                }
                ks = ke;
            }
            let got_srh = acc_srh.finalize().unwrap();
            assert_close_nan(&got_srh.srh, &mono_srh.srh, "srh.srh");
            // Also verify reset() + strided reversed reuse
            acc_srh.reset();
            let mut ks2 = 0usize;
            while ks2 < nlev {
                let ke2 = (ks2 + cl).min(nlev);
                let uc = u_slice_strided(&u_rev, n_outer, n_inner, nlev, ks2, ke2);
                let vc = u_slice_strided(&v_rev, n_outer, n_inner, nlev, ks2, ke2);
                let tc_c = u_slice_strided(&t_rev, n_outer, n_inner, nlev, ks2, ke2);
                let qc_c = u_slice_strided(&q_rev, n_outer, n_inner, nlev, ks2, ke2);
                if acc_srh
                    .update_chunk(ks2, ke2, &uc, &vc, &tc_c, Some(&qc_c), n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
                ks2 = ke2;
            }
            let reused_srh = acc_srh.finalize().unwrap();
            assert_close_nan(&reused_srh.srh, &mono_srh.srh, "srh.reused");
        }

        // 4. StreamingCapeCinAccumulator (including out-of-order range rejection)
        let cape_cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };
        let mono_cape = fpcica_hybrid(
            &t_top, &q_top, ncol, nlev, &ak_top, &bk_top, &ps, None, &cape_cfg,
        )
        .unwrap();
        assert!(mono_cape.cape[0] > 0.0, "expected positive CAPE on col 0");

        let mut bad_acc = StreamingCapeCinAccumulator::new_hybrid(
            &ak_rev,
            &bk_rev,
            &ps,
            Some(&orog),
            cape_cfg,
            0.0,
            tc,
            8,
        )
        .unwrap();
        let bad_t = u_slice_cols(&t_rev, ncol, nlev, nlev - 2, nlev);
        let bad_q = u_slice_cols(&q_rev, ncol, nlev, nlev - 2, nlev);
        assert!(bad_acc
            .update_chunk(nlev - 2, nlev, &bad_t, &bad_q, ncol, 1)
            .is_err());

        for &cl in &[nlev, 2, 1] {
            let mut acc_cape = StreamingCapeCinAccumulator::new_hybrid(
                &ak_rev,
                &bk_rev,
                &ps,
                Some(&orog),
                cape_cfg,
                0.0,
                tc,
                8,
            )
            .unwrap();
            let mut ks = 0usize;
            while ks < nlev {
                let ke = (ks + cl).min(nlev);
                let tc_c = u_slice_strided(&t_rev, n_outer, n_inner, nlev, ks, ke);
                let qc_c = u_slice_strided(&q_rev, n_outer, n_inner, nlev, ks, ke);
                if acc_cape
                    .update_chunk(ks, ke, &tc_c, &qc_c, n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
                ks = ke;
            }
            let got_cape = acc_cape.finalize().unwrap();
            assert_close_nan(&got_cape.cape, &mono_cape.cape, "cape.cape");
            assert_close_nan(&got_cape.cin, &mono_cape.cin, "cape.cin");
            assert_close_nan(
                &got_cape.lcl_pressure,
                &mono_cape.lcl_pressure,
                "cape.lcl_p",
            );
            assert_close_nan(
                &got_cape.lfc_pressure,
                &mono_cape.lfc_pressure,
                "cape.lfc_p",
            );
            assert_close_nan(&got_cape.el_pressure, &mono_cape.el_pressure, "cape.el_p");
            let exp_rev = |lvls: &[i32]| -> Vec<i32> {
                lvls.iter()
                    .map(|&l| if l >= 1 { nlev as i32 + 1 - l } else { -1 })
                    .collect()
            };
            assert_eq!(
                got_cape.lcl_level,
                exp_rev(&mono_cape.lcl_level),
                "cape.lcl_level"
            );
            assert_eq!(
                got_cape.lfc_level,
                exp_rev(&mono_cape.lfc_level),
                "cape.lfc_level"
            );
            assert_eq!(
                got_cape.el_level,
                exp_rev(&mono_cape.el_level),
                "cape.el_level"
            );
        }
    }

    #[test]
    fn test_streaming_weather_guards_and_nonfinite_parity() {
        let tc = ThermodynamicConstants::default();
        // #339: Empty ncol == 0 and shallow nlev < 2 (nlev < 3 for tropopause) rejected at construction.
        let ak_1 = [0.0, 0.0];
        let bk_1 = [0.0, 1.0];
        let ak_2 = [0.0, 50_000.0, 0.0];
        let bk_2 = [0.0, 0.5, 1.0];
        let ak_3 = [0.0, 20_000.0, 50_000.0, 0.0];
        let bk_3 = [0.0, 0.1, 0.5, 1.0];

        assert!(StreamingFreezingLevelAccumulator::new_hybrid(
            &ak_3,
            &bk_3,
            &[],
            None,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
            tc,
            8,
        )
        .is_err());
        assert!(StreamingFreezingLevelAccumulator::new_hybrid(
            &ak_1,
            &bk_1,
            &[100_000.0],
            None,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
            tc,
            8,
        )
        .is_err());
        assert!(StreamingCloudBaseAccumulator::new_hybrid(
            &ak_3,
            &bk_3,
            &[],
            None,
            0.2,
            0.5,
            tc,
            8,
        )
        .is_err());
        assert!(StreamingCloudBaseAccumulator::new_hybrid(
            &ak_1,
            &bk_1,
            &[100_000.0],
            None,
            0.2,
            0.5,
            tc,
            8,
        )
        .is_err());
        assert!(
            StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak_3,
                &bk_3,
                &[],
                PtypeOptions::default(),
                8,
            )
            .is_err()
        );
        assert!(
            StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak_1,
                &bk_1,
                &[100_000.0],
                PtypeOptions::default(),
                8,
            )
            .is_err()
        );
        assert!(StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak_3,
            &bk_3,
            &[],
            TropopauseOptions::default(),
            8,
        )
        .is_err());
        assert!(StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak_2,
            &bk_2,
            &[100_000.0],
            TropopauseOptions::default(),
            8,
        )
        .is_err());
        assert!(StreamingSrhAccumulator::new_hybrid(
            &ak_3,
            &bk_3,
            &[],
            None,
            3000.0,
            &[],
            &[],
            tc,
            8,
        )
        .is_err());
        assert!(StreamingSrhAccumulator::new_hybrid(
            &ak_1,
            &bk_1,
            &[100_000.0],
            None,
            3000.0,
            &[0.0],
            &[0.0],
            tc,
            8,
        )
        .is_err());

        // SRH must ignore T=NaN strictly above top_height_m (matching fpsrh_col_with_tc).
        let t_aloft_nan = [f64::NAN, 265.0, 276.0, 285.0, f64::NAN, 262.0, 275.0, 282.0];
        let q_clean = [1e-3; 8];
        let ak_tall = [0.0, 10_000.0, 30_000.0, 20_000.0, 0.0];
        let bk_tall = [0.0, 0.0, 0.25, 0.70, 1.0];
        let ps_s = [100_000.0, 98_000.0];
        let orog_s = [0.0, 0.0];
        let u_s = [25.0, 20.0, 12.0, 4.0, 28.0, 22.0, 14.0, 6.0];
        let v_s = [12.0, 10.0, 5.0, 1.0, 15.0, 11.0, 6.0, 2.0];
        let su_s = [8.0, 10.0];
        let sv_s = [4.0, 5.0];
        let mono_aloft_srh = crate::diagnose_srh_hybrid(
            &u_s,
            &v_s,
            &t_aloft_nan,
            Some(&q_clean),
            2,
            4,
            &ak_tall,
            &bk_tall,
            &ps_s,
            &orog_s,
            3000.0,
            StormMotionMode::Explicit,
            Some(&su_s),
            Some(&sv_s),
        )
        .unwrap();
        assert!(mono_aloft_srh.srh.iter().all(|x| x.is_finite()));
        let mut acc_aloft_srh = StreamingSrhAccumulator::new_hybrid(
            &ak_tall,
            &bk_tall,
            &ps_s,
            Some(&orog_s),
            3000.0,
            &su_s,
            &sv_s,
            tc,
            8,
        )
        .unwrap();
        for (ks, ke) in [(2, 4), (0, 2)] {
            let uc = u_slice_cols(&u_s, 2, 4, ks, ke);
            let vc = u_slice_cols(&v_s, 2, 4, ks, ke);
            let tc_c = u_slice_cols(&t_aloft_nan, 2, 4, ks, ke);
            let qc_c = u_slice_cols(&q_clean, 2, 4, ks, ke);
            if acc_aloft_srh
                .update_chunk(ks, ke, &uc, &vc, &tc_c, Some(&qc_c), 2, 1)
                .unwrap()
            {
                break;
            }
        }
        let got_aloft_srh = acc_aloft_srh.finalize().unwrap();
        assert_close_nan(&got_aloft_srh.srh, &mono_aloft_srh.srh, "srh_aloft_nan");

        // Supersaturated cold-T wet-bulb ptype parity: Tw >= t_melt while T < t_melt must not force 5.
        let t_sup = [271.5, 272.2, 272.4, 272.4];
        let q_sup = [0.008, 0.010, 0.012, 0.012];
        let ps_sup = [100_000.0];
        let pr_sup = [1.0e-3];
        let ts_sup = [272.0];
        let mono_sup = diagnose_precipitation_type_hybrid_with_thresholds(
            StridedLayout::Full3D(&t_sup),
            Some(StridedLayout::Full3D(&q_sup)),
            &ak_tall,
            &bk_tall,
            SurfaceLayout::Full2D(&ps_sup),
            Some(SurfaceLayout::Full2D(&ts_sup)),
            Some(SurfaceLayout::Full2D(&pr_sup)),
            1,
            4,
            1,
            true,
            1.0e-5,
            None,
            &PtypeThresholds::default(),
        )
        .unwrap();
        let mut acc_sup = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
            &ak_tall,
            &bk_tall,
            &ps_sup,
            PtypeOptions {
                t_sfc: Some(&ts_sup),
                use_wet_bulb: true,
                precip_threshold: 1.0e-5,
                ..PtypeOptions::default()
            },
            8,
        )
        .unwrap();
        for (ks, ke) in [(2, 4), (0, 2)] {
            let tc_c = u_slice_cols(&t_sup, 1, 4, ks, ke);
            let qc_c = u_slice_cols(&q_sup, 1, 4, ks, ke);
            if acc_sup
                .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), Some(&pr_sup), 1, 1)
                .unwrap()
            {
                break;
            }
        }
        let got_sup = acc_sup.finalize().unwrap();
        assert_eq!(mono_sup[0], got_sup[0] as i32);

        // #334 & #336: SRH q=NaN / negative q, Freezing q<0, CloudBase non-finite T fallback parity.
        let ak = [0.0, 20_000.0, 40_000.0, 20_000.0, 0.0];
        let bk = [0.0, 0.0, 0.25, 0.65, 1.0];
        let nlev = 4;
        let ncol = 2;
        let ps = [100_000.0, 98_000.0];
        let orog = [0.0, 150.0 * fullpos_core::constants::RG];
        let storm_u = [8.0, 10.0];
        let storm_v = [4.0, 5.0];
        let u = [
            25.0, 20.0, 12.0, 4.0, // col 0
            28.0, 22.0, 14.0, 6.0, // col 1
        ];
        let v = [
            12.0, 10.0, 5.0, 1.0, // col 0
            15.0, 11.0, 6.0, 2.0, // col 1
        ];
        let t = [
            250.0,
            265.0,
            276.0,
            285.0, // col 0 (has freezing & cloud base crossing)
            248.0,
            f64::NAN,
            275.0,
            282.0, // col 1 (interior non-finite T)
        ];
        let q = [
            1e-3,
            -2e-3,
            6e-3,
            f64::NAN, // col 0: negative and NaN q
            1e-3,
            3e-3,
            -1e-3,
            8e-3, // col 1
        ];
        let cc = [0.1, 0.3, 0.4, 0.1, 0.1, 0.6, 0.1, 0.0];

        let mono_srh = crate::diagnose_srh_hybrid(
            &u,
            &v,
            &t,
            Some(&q),
            ncol,
            nlev,
            &ak,
            &bk,
            &ps,
            &orog,
            3000.0,
            StormMotionMode::Explicit,
            Some(&storm_u),
            Some(&storm_v),
        )
        .unwrap();
        let mut acc_srh = StreamingSrhAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            3000.0,
            &storm_u,
            &storm_v,
            tc,
            8,
        )
        .unwrap();
        for (ks, ke) in [(2, 4), (0, 2)] {
            let uc = u_slice_cols(&u, ncol, nlev, ks, ke);
            let vc = u_slice_cols(&v, ncol, nlev, ks, ke);
            let tc_c = u_slice_cols(&t, ncol, nlev, ks, ke);
            let qc_c = u_slice_cols(&q, ncol, nlev, ks, ke);
            if acc_srh
                .update_chunk(ks, ke, &uc, &vc, &tc_c, Some(&qc_c), ncol, 1)
                .unwrap()
            {
                break;
            }
        }
        let got_srh = acc_srh.finalize().unwrap();
        assert_close_nan(&got_srh.srh, &mono_srh.srh, "srh_nan_q_parity");

        // Freezing level & Cloud base parity with non-finite t and negative/NaN q
        let zs = [0.0, 150.0];
        let mono_cb = diagnose_cloud_base_hybrid(
            StridedLayout::Full3D(&cc),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(StridedLayout::Full3D(&t)),
            Some(StridedLayout::Full3D(&q)),
            Some(SurfaceLayout::Full2D(&zs)),
            ncol,
            nlev,
            1,
            0.2,
            0.5,
            false,
            false,
        )
        .unwrap();
        let mut acc_cb =
            StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, Some(&zs), 0.2, 0.5, tc, 8)
                .unwrap();
        for (ks, ke) in [(2, 4), (0, 2)] {
            let ccc = u_slice_cols(&cc, ncol, nlev, ks, ke);
            let tc_c = u_slice_cols(&t, ncol, nlev, ks, ke);
            let qc_c = u_slice_cols(&q, ncol, nlev, ks, ke);
            if acc_cb
                .update_chunk(ks, ke, &ccc, &tc_c, Some(&qc_c), ncol, 1)
                .unwrap()
            {
                break;
            }
        }
        let got_cb = acc_cb.finalize().unwrap();
        assert_close_nan(&got_cb.cloud_base, &mono_cb.cloud_base, "cb.base_h");
        assert_close_nan(&got_cb.ceiling, &mono_cb.ceiling, "cb.ceil_h");

        let mut acc_fl = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&zs),
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
            tc,
            8,
        )
        .unwrap();
        let t_fin = [250.0, 265.0, 276.0, 285.0, 248.0, 260.0, 275.0, 282.0];
        let mono_fl = diagnose_freezing_level_hybrid(
            StridedLayout::Full3D(&t_fin),
            Some(StridedLayout::Full3D(&q)),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(SurfaceLayout::Full2D(&zs)),
            ncol,
            nlev,
            1,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        for (ks, ke) in [(2, 4), (0, 2)] {
            let tc_c = u_slice_cols(&t_fin, ncol, nlev, ks, ke);
            let qc_c = u_slice_cols(&q, ncol, nlev, ks, ke);
            if acc_fl
                .update_chunk(ks, ke, &tc_c, Some(&qc_c), ncol, 1)
                .unwrap()
            {
                break;
            }
        }
        let got_fl = acc_fl.finalize().unwrap();
        assert_close_nan(&got_fl.height, &mono_fl.height, "fl.height");
    }

    #[test]
    fn test_streaming_wind_gust_custom_shear_levels_matches_monolithic() {
        let ak = [0.0_f64, 20_000.0, 40_000.0, 20_000.0, 0.0];
        let bk = [0.0_f64, 0.2, 0.45, 0.75, 1.0];
        let ps = [100_000.0_f64, 100_000.0];
        let u10 = [5.0_f64, 6.0];
        let v10 = [2.0_f64, 1.0];
        let cp = [0.002_f64, 0.002];
        // Pressures: ~10k, ~35k, ~70k, ~92.5k, ~99k Pa (actually mid-half pressures)
        let u = [22.0_f64, 25.0, 18.0, 19.0, 12.0, 14.0, 7.0, 8.0];
        let v = [4.0_f64, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 1.0];
        let cfg_def = WindGustConfig::default();
        let cfg_cus = WindGustConfig {
            shear_low_pressure_pa: 92_000.0,
            shear_high_pressure_pa: 80_000.0,
            ..cfg_def
        };
        let tc = ThermodynamicConstants::default();
        let run = |cfg: WindGustConfig| {
            let mut acc = StreamingWindGustAccumulator::new_hybrid_with_options(
                &ak,
                &bk,
                &ps,
                &u10,
                &v10,
                WindGustOptions {
                    convective_precip: Some(&cp),
                    config: Some(cfg),
                    constants: Some(&tc),
                    ..WindGustOptions::default()
                },
                8,
            )
            .unwrap();
            for (ks, ke) in [(2, 4), (0, 2)] {
                let uc = u_slice_cols(&u, 2, 4, ks, ke);
                let vc = u_slice_cols(&v, 2, 4, ks, ke);
                if acc.update_chunk(ks, ke, &uc, &vc, 2, 1).unwrap() {
                    break;
                }
            }
            acc.finalize().unwrap()
        };
        let out_def = run(cfg_def);
        let out_cus = run(cfg_cus);
        assert!((out_def[0] - out_cus[0]).abs() > 1e-3);
        assert!((out_def[1] - out_cus[1]).abs() > 1e-3);
    }

    #[test]
    fn reversed_hybrid_gust_ptype_tropopause_match_ascending_and_reject_non_monotonic() {
        let tc = ThermodynamicConstants::default();
        let nlev = 6_usize;
        let ncol = 4_usize;
        let n_outer = 2_usize;
        let n_inner = 2_usize;

        let ak_asc = [0.0_f64, 5_000.0, 15_000.0, 30_000.0, 20_000.0, 8_000.0, 0.0];
        let bk_asc = [0.0_f64, 0.0, 0.05, 0.2, 0.5, 0.8, 1.0];
        let ak_rev: Vec<f64> = ak_asc.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk_asc.iter().copied().rev().collect();
        let ps = [101_000.0_f64, 98_500.0, 95_000.0, 100_200.0];

        let u_asc = vec![
            // col 0..4, nlev=6 (flat layout: ncol x nlev)
            28.0, 22.0, 16.0, 11.0, 7.0, 4.0, // col 0
            25.0, 20.0, 15.0, 10.0, 6.0, 3.5, // col 1
            30.0, 24.0, 18.0, 12.0, 8.0, 5.0, // col 2
            26.0, 19.0, 14.0, 9.0, 5.5, 3.0, // col 3
        ];
        let v_asc = vec![
            6.0, 5.0, 4.0, 3.0, 2.0, 1.0, // col 0
            5.0, 4.5, 3.5, 2.5, 1.5, 0.8, // col 1
            7.0, 5.5, 4.5, 3.2, 2.2, 1.2, // col 2
            4.0, 3.5, 3.0, 2.0, 1.2, 0.5, // col 3
        ];
        let t_asc = vec![
            215.0, 212.0, 225.0, 250.0, 275.0, 286.0, // col 0 (rain)
            218.0, 214.0, 222.0, 245.0, 268.0, 271.0, // col 1 (snow)
            216.0, 213.0, 228.0, 258.0, 276.0, 270.0, // col 2 (freezing rain / ice pellets)
            220.0, 216.0, 232.0, 255.0, 274.0, 280.0, // col 3 (warm)
        ];
        let q_asc = vec![
            1e-5, 2e-5, 1e-4, 1.5e-3, 6e-3, 1.0e-2, // col 0
            1e-5, 2e-5, 8e-5, 1.0e-3, 2.5e-3, 3.0e-3, // col 1
            1e-5, 2e-5, 1e-4, 2.0e-3, 4.5e-3, 3.5e-3, // col 2
            1e-5, 2e-5, 1.2e-4, 1.8e-3, 5.0e-3, 8.0e-3, // col 3
        ];

        let reverse_cols = |src: &[f64]| -> Vec<f64> {
            let mut dst = vec![0.0_f64; src.len()];
            for j in 0..ncol {
                for k in 0..nlev {
                    dst[j * nlev + (nlev - 1 - k)] = src[j * nlev + k];
                }
            }
            dst
        };
        let to_strided = |src: &[f64], ks: usize, ke: usize| -> Vec<f64> {
            let cl = ke - ks;
            let mut out = vec![0.0_f64; n_outer * cl * n_inner];
            for o in 0..n_outer {
                for lk in 0..cl {
                    for i in 0..n_inner {
                        let j = o * n_inner + i;
                        out[(o * cl + lk) * n_inner + i] = src[j * nlev + ks + lk];
                    }
                }
            }
            out
        };

        let u_rev = reverse_cols(&u_asc);
        let v_rev = reverse_cols(&v_asc);
        let t_rev = reverse_cols(&t_asc);
        let q_rev = reverse_cols(&q_asc);

        // 1. StreamingWindGustAccumulator: flat & strided, multi-chunk & reset
        let u10 = [4.0, 3.5, 5.0, 3.0];
        let v10 = [1.0, 0.8, 1.2, 0.5];
        let cp = [0.001, 0.0, 0.003, 0.0005];
        let gust_opts = WindGustOptions {
            convective_precip: Some(&cp),
            constants: Some(&tc),
            ..WindGustOptions::default()
        };
        let mut gust_asc = StreamingWindGustAccumulator::new_hybrid_with_options(
            &ak_asc, &bk_asc, &ps, &u10, &v10, gust_opts, 8,
        )
        .unwrap();
        for (ks, ke) in [(3, 6), (0, 3)] {
            let uc = u_slice_cols(&u_asc, ncol, nlev, ks, ke);
            let vc = u_slice_cols(&v_asc, ncol, nlev, ks, ke);
            if gust_asc.update_chunk(ks, ke, &uc, &vc, ncol, 1).unwrap() {
                break;
            }
        }
        let ref_gust = gust_asc.finalize().unwrap();

        let mut gust_rev = StreamingWindGustAccumulator::new_hybrid_with_options(
            &ak_rev, &bk_rev, &ps, &u10, &v10, gust_opts, 8,
        )
        .unwrap();
        for (ks, ke) in [(0, 2), (2, 4), (4, 6)] {
            let uc = u_slice_cols(&u_rev, ncol, nlev, ks, ke);
            let vc = u_slice_cols(&v_rev, ncol, nlev, ks, ke);
            if gust_rev.update_chunk(ks, ke, &uc, &vc, ncol, 1).unwrap() {
                break;
            }
        }
        assert_close_nan(&gust_rev.finalize().unwrap(), &ref_gust, "rev_gust_flat");

        gust_rev.reset();
        for (ks, ke) in [(0, 3), (3, 6)] {
            let uc = to_strided(&u_rev, ks, ke);
            let vc = to_strided(&v_rev, ks, ke);
            if gust_rev
                .update_chunk(ks, ke, &uc, &vc, n_outer, n_inner)
                .unwrap()
            {
                break;
            }
        }
        assert_close_nan(
            &gust_rev.finalize().unwrap(),
            &ref_gust,
            "rev_gust_strided_reset",
        );

        // 2. StreamingPrecipitationTypeAccumulator: dry & wet-bulb, flat & strided, reset
        for use_wb in [false, true] {
            let ptype_opts = PtypeOptions {
                use_wet_bulb: use_wb,
                constants: Some(&tc),
                ..PtypeOptions::default()
            };
            let mut pt_asc = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak_asc, &bk_asc, &ps, ptype_opts, 8,
            )
            .unwrap();
            for (ks, ke) in [(3, 6), (0, 3)] {
                let tc_c = u_slice_cols(&t_asc, ncol, nlev, ks, ke);
                let qc_c = u_slice_cols(&q_asc, ncol, nlev, ks, ke);
                if pt_asc
                    .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), None, ncol, 1)
                    .unwrap()
                {
                    break;
                }
            }
            let ref_pt = pt_asc.finalize().unwrap();

            let mut pt_rev = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak_rev, &bk_rev, &ps, ptype_opts, 8,
            )
            .unwrap();
            for (ks, ke) in [(0, 2), (2, 4), (4, 6)] {
                let tc_c = u_slice_cols(&t_rev, ncol, nlev, ks, ke);
                let qc_c = u_slice_cols(&q_rev, ncol, nlev, ks, ke);
                if pt_rev
                    .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), None, ncol, 1)
                    .unwrap()
                {
                    break;
                }
            }
            assert_eq!(
                pt_rev.finalize().unwrap(),
                ref_pt,
                "rev_ptype_flat wb={use_wb}"
            );

            pt_rev.reset();
            for (ks, ke) in [(0, 3), (3, 6)] {
                let tc_c = to_strided(&t_rev, ks, ke);
                let qc_c = to_strided(&q_rev, ks, ke);
                if pt_rev
                    .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), None, n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            assert_eq!(
                pt_rev.finalize().unwrap(),
                ref_pt,
                "rev_ptype_strided_reset wb={use_wb}"
            );
        }

        // 3. StreamingTropopauseAccumulator: all modes 0..=4, zero-top & non-zero-top, strided & reset
        let orog = [0.0_f64, 500.0, 1200.0, 250.0];
        let ak_nz_asc = [
            100.0_f64, 5_000.0, 15_000.0, 30_000.0, 20_000.0, 8_000.0, 0.0,
        ];
        let ak_nz_rev: Vec<f64> = ak_nz_asc.iter().copied().rev().collect();
        for (label, a_asc, a_rev) in [
            ("zero_top", ak_asc.as_slice(), ak_rev.as_slice()),
            ("nonzero_top", ak_nz_asc.as_slice(), ak_nz_rev.as_slice()),
        ] {
            for mode in 0..=4_u8 {
                let opts = TropopauseOptions {
                    mode,
                    config: Some(TropopauseConfig::default()),
                    orography_geopotential: Some(&orog),
                    constants: Some(&tc),
                };
                let mut tr_asc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                    a_asc, &bk_asc, &ps, opts, 8,
                )
                .unwrap();
                for (ks, ke) in [(3, 6), (0, 3)] {
                    let tc_c = u_slice_cols(&t_asc, ncol, nlev, ks, ke);
                    let qc_c = u_slice_cols(&q_asc, ncol, nlev, ks, ke);
                    tr_asc
                        .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), ncol, 1)
                        .unwrap();
                }
                let ref_tr = tr_asc.finalize().unwrap();

                let mut tr_rev = StreamingTropopauseAccumulator::new_hybrid_with_options(
                    a_rev, &bk_rev, &ps, opts, 8,
                )
                .unwrap();
                for (ks, ke) in [(0, 2), (2, 4), (4, 6)] {
                    let tc_c = u_slice_cols(&t_rev, ncol, nlev, ks, ke);
                    let qc_c = u_slice_cols(&q_rev, ncol, nlev, ks, ke);
                    tr_rev
                        .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), ncol, 1)
                        .unwrap();
                }
                let got_tr = tr_rev.finalize().unwrap();
                let expected_lvl: Vec<i32> = ref_tr
                    .level_index
                    .iter()
                    .map(|&l| if l >= 1 { nlev as i32 + 1 - l } else { l })
                    .collect();
                assert_close_nan(
                    &got_tr.pressure,
                    &ref_tr.pressure,
                    &format!("tropo_{label}_m{mode}_p"),
                );
                assert_close_nan(
                    &got_tr.temperature,
                    &ref_tr.temperature,
                    &format!("tropo_{label}_m{mode}_t"),
                );
                assert_close_nan(
                    got_tr.geopotential.as_ref().unwrap(),
                    ref_tr.geopotential.as_ref().unwrap(),
                    &format!("tropo_{label}_m{mode}_z"),
                );
                assert_eq!(
                    got_tr.level_index, expected_lvl,
                    "tropo_{label}_m{mode}_lvl"
                );

                tr_rev.reset();
                for (ks, ke) in [(0, 3), (3, 6)] {
                    let tc_c = to_strided(&t_rev, ks, ke);
                    let qc_c = to_strided(&q_rev, ks, ke);
                    tr_rev
                        .update_chunk_with_humidity(ks, ke, &tc_c, Some(&qc_c), n_outer, n_inner)
                        .unwrap();
                }
                let got_str = tr_rev.finalize().unwrap();
                assert_close_nan(
                    &got_str.pressure,
                    &ref_tr.pressure,
                    &format!("tropo_str_{label}_m{mode}_p"),
                );
                assert_eq!(
                    got_str.level_index, expected_lvl,
                    "tropo_str_{label}_m{mode}_lvl"
                );
            }
        }

        // 4. Non-monotonic hybrid profiles must still be rejected
        let ak_bad = [
            0.0_f64, 30_000.0, 10_000.0, 25_000.0, 15_000.0, 5_000.0, 0.0,
        ];
        let bk_bad = [0.0_f64, 0.1, 0.05, 0.4, 0.6, 0.8, 1.0];
        assert!(StreamingWindGustAccumulator::new_hybrid_with_options(
            &ak_bad, &bk_bad, &ps, &u10, &v10, gust_opts, 8
        )
        .is_err());
        assert!(
            StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak_bad,
                &bk_bad,
                &ps,
                PtypeOptions::default(),
                8
            )
            .is_err()
        );
        assert!(StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak_bad,
            &bk_bad,
            &ps,
            TropopauseOptions::default(),
            8
        )
        .is_err());
    }

    #[test]
    fn weather_hybrid_invalid_ps_nan_masking_matches_streaming_all_modes() {
        use crate::{diagnose_srh_hybrid, diagnose_tropopause_hybrid};

        let nlev = 6;
        let ncol = 2;
        let ak = [0.0_f64, 5_000.0, 12_000.0, 18_000.0, 15_000.0, 8_000.0, 0.0];
        let bk = [0.0_f64, 0.0, 0.05, 0.2, 0.5, 0.8, 1.0];
        let t = [
            212.0_f64, 215.0, 224.0, 250.0, 275.0, 298.0, 214.0, 218.0, 228.0, 254.0, 279.0, 301.0,
        ];
        let q = [
            2e-6_f64, 5e-6, 4e-5, 1.5e-3, 6e-3, 1.5e-2, 2e-6, 6e-6, 5e-5, 1.8e-3, 7e-3, 1.6e-2,
        ];
        let u = [
            28.0_f64, 24.0, 18.0, 12.0, 7.0, 3.0, 25.0, 20.0, 15.0, 10.0, 6.0, 2.0,
        ];
        let v = [
            -8.0_f64, -5.0, -1.0, 3.0, 6.0, 8.0, -6.0, -3.0, 0.0, 4.0, 7.0, 9.0,
        ];
        let orog = [100.0_f64, 250.0];
        let storm_u = [10.0_f64, 12.0];
        let storm_v = [2.0_f64, 3.0];
        let tc = ThermodynamicConstants::default();
        let cape_cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };

        let ps_cases: [(&str, [f64; 2]); 4] = [
            ("nan", [101_325.0, f64::NAN]),
            ("zero", [101_325.0, 0.0]),
            ("neg", [101_325.0, -500.0]),
            ("all_nan", [f64::NAN, f64::NAN]),
        ];

        for (label, ps) in ps_cases {
            // 1. SRH (Explicit storm motion)
            let srh_mono = diagnose_srh_hybrid(
                &u,
                &v,
                &t,
                Some(&q),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                &orog,
                3000.0,
                StormMotionMode::Explicit,
                Some(&storm_u),
                Some(&storm_v),
            )
            .unwrap();
            let mut srh_acc = StreamingSrhAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&orog),
                3000.0,
                &storm_u,
                &storm_v,
                tc,
                8,
            )
            .unwrap();
            for (ks, ke) in [(3, 6), (0, 3)] {
                srh_acc
                    .update_chunk(
                        ks,
                        ke,
                        &u_slice_cols(&u, ncol, nlev, ks, ke),
                        &u_slice_cols(&v, ncol, nlev, ks, ke),
                        &u_slice_cols(&t, ncol, nlev, ks, ke),
                        Some(&u_slice_cols(&q, ncol, nlev, ks, ke)),
                        ncol,
                        1,
                    )
                    .unwrap();
            }
            let srh_stream = srh_acc.finalize().unwrap();
            assert_close_nan(&srh_mono.srh, &srh_stream.srh, &format!("srh_{label}"));
            assert_close_nan(
                &srh_mono.storm_u,
                &srh_stream.storm_u,
                &format!("srh_su_{label}"),
            );
            assert_close_nan(
                &srh_mono.storm_v,
                &srh_stream.storm_v,
                &format!("srh_sv_{label}"),
            );

            // Computed storm motion mode (BunkersRight) also masks invalid ps cleanly
            let srh_bunkers = diagnose_srh_hybrid(
                &u,
                &v,
                &t,
                Some(&q),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                &orog,
                3000.0,
                StormMotionMode::BunkersRight,
                None,
                None,
            )
            .unwrap();
            for (j, &p_s) in ps.iter().enumerate() {
                let invalid = !p_s.is_finite() || p_s <= 0.0;
                assert_eq!(srh_mono.srh[j].is_nan(), invalid);
                assert_eq!(srh_bunkers.srh[j].is_nan(), invalid);
                assert_eq!(srh_bunkers.storm_u[j].is_nan(), invalid);
                assert_eq!(srh_bunkers.storm_v[j].is_nan(), invalid);
            }

            // 2. CAPE/CIN
            let cape_mono =
                fpcica_hybrid(&t, &q, ncol, nlev, &ak, &bk, &ps, None, &cape_cfg).unwrap();
            let mut cape_acc =
                StreamingCapeCinAccumulator::new_hybrid(&ak, &bk, &ps, None, cape_cfg, 0.0, tc, 8)
                    .unwrap();
            for (ks, ke) in [(3, 6), (0, 3)] {
                cape_acc
                    .update_chunk(
                        ks,
                        ke,
                        &u_slice_cols(&t, ncol, nlev, ks, ke),
                        &u_slice_cols(&q, ncol, nlev, ks, ke),
                        ncol,
                        1,
                    )
                    .unwrap();
            }
            let cape_stream = cape_acc.finalize().unwrap();
            assert_close_nan(&cape_mono.cape, &cape_stream.cape, &format!("cape_{label}"));
            assert_close_nan(&cape_mono.cin, &cape_stream.cin, &format!("cin_{label}"));
            assert_eq!(cape_mono.lcl_level, cape_stream.lcl_level);
            assert_eq!(cape_mono.lfc_level, cape_stream.lfc_level);
            assert_eq!(cape_mono.el_level, cape_stream.el_level);
            assert_close_nan(
                &cape_mono.lcl_pressure,
                &cape_stream.lcl_pressure,
                &format!("lcl_p_{label}"),
            );
            assert_close_nan(
                &cape_mono.lfc_pressure,
                &cape_stream.lfc_pressure,
                &format!("lfc_p_{label}"),
            );
            assert_close_nan(
                &cape_mono.el_pressure,
                &cape_stream.el_pressure,
                &format!("el_p_{label}"),
            );
            for (j, &p_s) in ps.iter().enumerate() {
                let invalid = !p_s.is_finite() || p_s <= 0.0;
                assert_eq!(cape_mono.cape[j].is_nan(), invalid);
                assert_eq!(cape_mono.cin[j].is_nan(), invalid);
                if invalid {
                    assert_eq!(cape_mono.lcl_level[j], -1);
                }
            }

            // 3. Tropopause (all supported modes 0..=4)
            for mode in 0..=4_u8 {
                let q_opt = (mode == 1 || mode == 3).then_some(q.as_slice());
                let tr_mono = diagnose_tropopause_hybrid(
                    &t,
                    q_opt,
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps,
                    Some(&orog),
                    mode,
                )
                .unwrap();
                let mut tr_acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                    &ak,
                    &bk,
                    &ps,
                    TropopauseOptions {
                        mode,
                        config: None,
                        orography_geopotential: Some(&orog),
                        constants: Some(&tc),
                    },
                    8,
                )
                .unwrap();
                for (ks, ke) in [(3, 6), (0, 3)] {
                    let q_c = q_opt.map(|qs| u_slice_cols(qs, ncol, nlev, ks, ke));
                    tr_acc
                        .update_chunk_with_humidity(
                            ks,
                            ke,
                            &u_slice_cols(&t, ncol, nlev, ks, ke),
                            q_c.as_deref(),
                            ncol,
                            1,
                        )
                        .unwrap();
                }
                let tr_stream = tr_acc.finalize().unwrap();
                assert_eq!(
                    tr_mono.level_index, tr_stream.level_index,
                    "tropo_lvl_{label}_m{mode}"
                );
                assert_close_nan(
                    &tr_mono.pressure,
                    &tr_stream.pressure,
                    &format!("tropo_p_{label}_m{mode}"),
                );
                assert_close_nan(
                    &tr_mono.temperature,
                    &tr_stream.temperature,
                    &format!("tropo_t_{label}_m{mode}"),
                );
                assert_close_nan(
                    tr_mono.geopotential.as_ref().unwrap(),
                    tr_stream.geopotential.as_ref().unwrap(),
                    &format!("tropo_z_{label}_m{mode}"),
                );
                for (j, &p_s) in ps.iter().enumerate() {
                    if !p_s.is_finite() || p_s <= 0.0 {
                        assert_eq!(tr_mono.level_index[j], -1);
                        assert!(tr_mono.pressure[j].is_nan());
                        assert!(tr_mono.temperature[j].is_nan());
                        assert!(tr_mono.geopotential.as_ref().unwrap()[j].is_nan());
                    }
                }
            }
        }

        // Structural errors (non-monotonic ak/bk) must still be rejected even when all ps are NaN
        let ak_bad = [
            0.0_f64, 30_000.0, 10_000.0, 25_000.0, 15_000.0, 5_000.0, 0.0,
        ];
        let bk_bad = [0.0_f64, 0.1, 0.05, 0.4, 0.6, 0.8, 1.0];
        let ps_all_nan = [f64::NAN, f64::NAN];
        assert!(diagnose_srh_hybrid(
            &u,
            &v,
            &t,
            None,
            ncol,
            nlev,
            &ak_bad,
            &bk_bad,
            &ps_all_nan,
            &orog,
            3000.0,
            StormMotionMode::Explicit,
            Some(&storm_u),
            Some(&storm_v),
        )
        .is_err());
        assert!(fpcica_hybrid(
            &t,
            &q,
            ncol,
            nlev,
            &ak_bad,
            &bk_bad,
            &ps_all_nan,
            None,
            &cape_cfg
        )
        .is_err());
        assert!(diagnose_tropopause_hybrid(
            &t,
            None,
            ncol,
            nlev,
            &ak_bad,
            &bk_bad,
            &ps_all_nan,
            None,
            2,
        )
        .is_err());
    }

    #[test]
    fn test_cape_and_ptype_validate_top_pressure_pa() {
        let tc = ThermodynamicConstants::default();
        let ak = [0.0, 20_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.1, 0.5, 1.0];
        let ps = [101_325.0];
        let cape_cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };

        for bad_top in [f64::NAN, -1.0, -0.001, f64::INFINITY, f64::NEG_INFINITY] {
            let err_cape = StreamingCapeCinAccumulator::new_hybrid(
                &ak, &bk, &ps, None, cape_cfg, bad_top, tc, 8,
            )
            .expect_err("StreamingCapeCinAccumulator must reject invalid top_pressure_pa");
            assert!(
                matches!(&err_cape, FullposError::InvalidArgument(msg) if msg.contains("top_pressure_pa")),
                "unexpected CAPE error: {err_cape:?}"
            );

            let err_ptype = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak,
                &bk,
                &ps,
                PtypeOptions {
                    top_pressure_pa: bad_top,
                    ..PtypeOptions::default()
                },
                8,
            )
            .expect_err(
                "StreamingPrecipitationTypeAccumulator must reject invalid top_pressure_pa",
            );
            assert!(
                matches!(&err_ptype, FullposError::InvalidArgument(msg) if msg.contains("top_pressure_pa")),
                "unexpected ptype error: {err_ptype:?}"
            );
        }

        for good_top in [0.0, 10_000.0, 50_000.0] {
            assert!(StreamingCapeCinAccumulator::new_hybrid(
                &ak, &bk, &ps, None, cape_cfg, good_top, tc, 8
            )
            .is_ok());
            assert!(
                StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                    &ak,
                    &bk,
                    &ps,
                    PtypeOptions {
                        top_pressure_pa: good_top,
                        ..PtypeOptions::default()
                    },
                    8,
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn streaming_weather_all_seven_finalize_completeness_contract() {
        let nlev = 6usize;
        let ncol = 1usize;
        let ak = [0.0_f64, 10_000.0, 20_000.0, 15_000.0, 8_000.0, 2_000.0, 0.0];
        let bk = [0.0_f64, 0.05, 0.15, 0.35, 0.60, 0.85, 1.0];
        let ps = [101_325.0_f64];
        let orog = [0.0_f64];
        let t = [210.0_f64, 215.0, 240.0, 265.0, 276.0, 288.0];
        let q = [1e-5_f64, 1e-4, 1e-3, 4e-3, 8e-3, 1.2e-2];
        let cc = [0.0_f64, 0.0, 0.0, 0.1, 0.8, 0.0];
        let u = [35.0_f64, 30.0, 22.0, 16.0, 12.0, 8.0];
        let v = [0.0_f64, 2.0, 4.0, 6.0, 5.0, 3.0];
        let tc = ThermodynamicConstants::default();

        // 1. StreamingFreezingLevelAccumulator: 0-chunk (incl. invalid ps pre-marked done), partial, early-exit, post-consume
        for bad_ps in [-100.0_f64, f64::NAN] {
            let mut fl_bad = StreamingFreezingLevelAccumulator::new_hybrid(
                &ak,
                &bk,
                &[bad_ps],
                Some(&orog),
                273.15,
                FreezingCrossingMode::Lowest,
                SubfreezingMode::Surface,
                tc,
                8,
            )
            .unwrap();
            assert!(fl_bad.seam.is_all_done());
            assert!(matches!(
                fl_bad.finalize(),
                Err(FullposError::InvalidArgument(_))
            ));
            assert!(matches!(
                fl_bad.finalize_with_consume(true),
                Err(FullposError::InvalidArgument(_))
            ));
            // Feeding one partial chunk triggers valid early exit on pre-marked done columns
            let done_bad = fl_bad
                .update_chunk(5, 6, &t[5..6], Some(&q[5..6]), ncol, 1)
                .unwrap();
            assert!(done_bad);
            assert!(fl_bad.finalize().unwrap().height[0].is_nan());
        }
        let ref_fl = {
            let mut full = StreamingFreezingLevelAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&orog),
                273.15,
                FreezingCrossingMode::Lowest,
                SubfreezingMode::Surface,
                tc,
                8,
            )
            .unwrap();
            full.update_chunk(0, nlev, &t, Some(&q), ncol, 1).unwrap();
            full.finalize().unwrap()
        };
        let mut fl = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Surface,
            tc,
            8,
        )
        .unwrap();
        let err0 = fl.finalize().unwrap_err();
        assert!(matches!(err0, FullposError::InvalidArgument(_)));
        assert!(err0
            .to_string()
            .contains("StreamingFreezingLevelAccumulator"));
        assert!(matches!(
            fl.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let done_p = fl
            .update_chunk(5, 6, &t[5..6], Some(&q[5..6]), ncol, 1)
            .unwrap();
        assert!(!done_p);
        assert!(matches!(
            fl.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            fl.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let done_full = fl
            .update_chunk(0, 5, &t[0..5], Some(&q[0..5]), ncol, 1)
            .unwrap();
        assert!(done_full);
        let out_fl = fl.finalize().unwrap();
        assert!((out_fl.height[0] - ref_fl.height[0]).abs() <= 1e-10);
        let out_fl_c = fl.finalize_with_consume(true).unwrap();
        assert!((out_fl_c.height[0] - ref_fl.height[0]).abs() <= 1e-10);
        assert!(matches!(
            fl.finalize(),
            Err(FullposError::NumericalError(_))
        ));
        assert!(matches!(
            fl.finalize_with_consume(true),
            Err(FullposError::NumericalError(_))
        ));

        // 2. StreamingCloudBaseAccumulator (vertical)
        let ref_cb = {
            let mut full = StreamingCloudBaseAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&orog),
                0.05,
                0.5,
                tc,
                8,
            )
            .unwrap();
            full.update_chunk(0, nlev, &cc, &t, Some(&q), ncol, 1)
                .unwrap();
            full.finalize().unwrap()
        };
        let mut cb =
            StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), 0.05, 0.5, tc, 8)
                .unwrap();
        assert!(matches!(
            cb.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cb.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let cb_p = cb
            .update_chunk(5, 6, &cc[5..6], &t[5..6], Some(&q[5..6]), ncol, 1)
            .unwrap();
        assert!(!cb_p);
        assert!(matches!(
            cb.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cb.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let cb_e = cb
            .update_chunk(4, 5, &cc[4..5], &t[4..5], Some(&q[4..5]), ncol, 1)
            .unwrap();
        assert!(cb_e);
        let out_cb = cb.finalize_with_consume(true).unwrap();
        assert!((out_cb.cloud_base[0] - ref_cb.cloud_base[0]).abs() <= 1e-10);
        assert!(matches!(
            cb.finalize(),
            Err(FullposError::NumericalError(_))
        ));

        // 3. StreamingSrhAccumulator (incl. invalid ps pre-marked done with 0 chunks)
        let storm_u = [10.0_f64];
        let storm_v = [2.0_f64];
        let srh_bad = StreamingSrhAccumulator::new_hybrid(
            &ak,
            &bk,
            &[-100.0],
            Some(&orog),
            3000.0,
            &storm_u,
            &storm_v,
            tc,
            8,
        )
        .unwrap();
        assert!(srh_bad.seam.is_all_done());
        assert!(matches!(
            srh_bad.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        let ref_srh = crate::diagnose_srh_hybrid(
            &u,
            &v,
            &t,
            Some(&q),
            ncol,
            nlev,
            &ak,
            &bk,
            &ps,
            &orog,
            3000.0,
            StormMotionMode::Explicit,
            Some(&storm_u),
            Some(&storm_v),
        )
        .unwrap();
        let mut srh = StreamingSrhAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            3000.0,
            &storm_u,
            &storm_v,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            srh.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            srh.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let srh_p = srh
            .update_chunk(5, 6, &u[5..6], &v[5..6], &t[5..6], Some(&q[5..6]), ncol, 1)
            .unwrap();
        assert!(!srh_p);
        assert!(matches!(
            srh.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            srh.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let srh_e = srh
            .update_chunk(2, 5, &u[2..5], &v[2..5], &t[2..5], Some(&q[2..5]), ncol, 1)
            .unwrap();
        assert!(srh_e);
        let out_srh = srh.finalize_with_consume(true).unwrap();
        assert!((out_srh.srh[0] - ref_srh.srh[0]).abs() <= 1e-10);
        assert!(matches!(
            srh.finalize(),
            Err(FullposError::NumericalError(_))
        ));

        // 4. StreamingWindGustAccumulator
        let u10 = [8.0_f64];
        let v10 = [3.0_f64];
        let ref_gust = {
            let mut full =
                StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.6, 8)
                    .unwrap();
            full.update_chunk(0, nlev, &u, &v, ncol, 1).unwrap();
            full.finalize().unwrap()
        };
        let mut gust =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.6, 8).unwrap();
        assert!(matches!(
            gust.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            gust.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let g_p = gust
            .update_chunk(5, 6, &u[5..6], &v[5..6], ncol, 1)
            .unwrap();
        assert!(!g_p);
        assert!(matches!(
            gust.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            gust.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let g_e = gust
            .update_chunk(3, 5, &u[3..5], &v[3..5], ncol, 1)
            .unwrap();
        assert!(g_e);
        let out_gust = gust.finalize_with_consume(true).unwrap();
        assert!((out_gust[0] - ref_gust[0]).abs() <= 1e-10);
        assert!(matches!(
            gust.finalize(),
            Err(FullposError::NumericalError(_))
        ));

        // 5. StreamingPrecipitationTypeAccumulator
        let t_pt = [250.0_f64, 260.0, 268.0, 275.0, 274.0, 271.5];
        let ref_ptype = {
            let mut full =
                StreamingPrecipitationTypeAccumulator::new_hybrid(&ak, &bk, &ps, 60_000.0, tc, 8)
                    .unwrap();
            full.update_chunk(0, nlev, &t_pt, None, ncol, 1).unwrap();
            full.finalize().unwrap()
        };
        let mut ptype =
            StreamingPrecipitationTypeAccumulator::new_hybrid(&ak, &bk, &ps, 60_000.0, tc, 8)
                .unwrap();
        assert!(matches!(
            ptype.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            ptype.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let pt_p = ptype
            .update_chunk(5, 6, &t_pt[5..6], None, ncol, 1)
            .unwrap();
        assert!(!pt_p);
        assert!(matches!(
            ptype.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            ptype.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let pt_e = ptype
            .update_chunk(2, 5, &t_pt[2..5], None, ncol, 1)
            .unwrap();
        assert!(pt_e);
        let out_ptype = ptype.finalize_with_consume(true).unwrap();
        assert_eq!(out_ptype, ref_ptype);
        assert!(matches!(
            ptype.finalize(),
            Err(FullposError::NumericalError(_))
        ));

        // 6. StreamingCapeCinAccumulator
        let cape_cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };
        let ref_cape = fpcica_hybrid(&t, &q, ncol, nlev, &ak, &bk, &ps, None, &cape_cfg).unwrap();
        let mut cape =
            StreamingCapeCinAccumulator::new_hybrid(&ak, &bk, &ps, None, cape_cfg, 0.0, tc, 8)
                .unwrap();
        assert!(matches!(
            cape.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cape.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let c_p = cape
            .update_chunk(5, 6, &t[5..6], &q[5..6], ncol, 1)
            .unwrap();
        assert!(!c_p);
        assert!(matches!(
            cape.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cape.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        cape.update_chunk(0, 5, &t[0..5], &q[0..5], ncol, 1)
            .unwrap();
        let out_cape = cape.finalize_with_consume(true).unwrap();
        assert!((out_cape.cape[0] - ref_cape.cape[0]).abs() <= 1e-10);
        assert!(matches!(
            cape.finalize(),
            Err(FullposError::NumericalError(_))
        ));

        // 7. StreamingTropopauseAccumulator
        let ref_trop =
            crate::diagnose_tropopause_hybrid(&t, None, ncol, nlev, &ak, &bk, &ps, Some(&orog), 2)
                .unwrap();
        let mut trop = StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            TropopauseOptions {
                mode: 2,
                config: None,
                orography_geopotential: Some(&orog),
                constants: Some(&tc),
            },
            8,
        )
        .unwrap();
        assert!(matches!(
            trop.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            trop.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        let tr_p = trop
            .update_chunk_with_humidity(5, 6, &t[5..6], None, ncol, 1)
            .unwrap();
        assert!(!tr_p);
        assert!(matches!(
            trop.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            trop.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        trop.update_chunk_with_humidity(0, 5, &t[0..5], None, ncol, 1)
            .unwrap();
        let out_trop = trop.finalize_with_consume(true).unwrap();
        assert_eq!(out_trop.level_index, ref_trop.level_index);
        assert!(matches!(
            trop.finalize(),
            Err(FullposError::NumericalError(_))
        ));
    }

    #[test]
    fn streaming_weather_accumulators_enforce_q_chunk_presence() {
        let ak = [0.0, 2000.0, 1000.0, 500.0, 0.0];
        let bk = [0.0, 0.2, 0.5, 0.8, 1.0];
        let ps = [100_000.0, 101_000.0];
        let ncol = ps.len();
        let tc = ThermodynamicConstants::default();
        let t_lo = vec![285.0_f64; ncol * 2];
        let t_hi = vec![255.0_f64; ncol * 2];
        let q_lo = vec![0.008_f64; ncol * 2];
        let q_hi = vec![0.002_f64; ncol * 2];
        let cc_c = vec![0.1_f64; ncol * 2];
        let u_c = vec![8.0_f64; ncol * 2];
        let v_c = vec![4.0_f64; ncol * 2];
        let storm_u = [5.0, 5.0];
        let storm_v = [2.0, 2.0];
        let orog = [0.0, 100.0];
        let pr = [1.0e-4, 2.0e-4];

        // 1. StreamingFreezingLevelAccumulator
        let mut fz = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            None,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Surface,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            fz.update_chunk(2, 4, &t_lo[..1], Some(&q_lo), ncol, 1),
            Err(FullposError::DimensionMismatch { .. })
        ));
        fz.update_chunk(2, 4, &t_lo, None, ncol, 1).unwrap();
        assert!(matches!(
            fz.update_chunk(0, 2, &t_hi, Some(&q_hi), ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        fz.update_chunk(0, 2, &t_hi, None, ncol, 1).unwrap();
        fz.reset();
        fz.update_chunk(2, 4, &t_lo, Some(&q_lo), ncol, 1).unwrap();
        assert!(matches!(
            fz.update_chunk(0, 2, &t_hi, None, ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        fz.update_chunk(0, 2, &t_hi, Some(&q_hi), ncol, 1).unwrap();

        // 2. StreamingCloudBaseAccumulator
        let mut cb =
            StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, None, 0.2, 0.5, tc, 8)
                .unwrap();
        assert!(matches!(
            cb.update_chunk(2, 4, &cc_c[..1], &t_lo, Some(&q_lo), ncol, 1),
            Err(FullposError::DimensionMismatch { .. })
        ));
        cb.update_chunk(2, 4, &cc_c, &t_lo, None, ncol, 1).unwrap();
        assert!(matches!(
            cb.update_chunk(0, 2, &cc_c, &t_hi, Some(&q_hi), ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        cb.update_chunk(0, 2, &cc_c, &t_hi, None, ncol, 1).unwrap();
        cb.reset();
        cb.update_chunk(2, 4, &cc_c, &t_lo, Some(&q_lo), ncol, 1)
            .unwrap();
        assert!(matches!(
            cb.update_chunk(0, 2, &cc_c, &t_hi, None, ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        cb.update_chunk(0, 2, &cc_c, &t_hi, Some(&q_hi), ncol, 1)
            .unwrap();

        // 3. StreamingSrhAccumulator
        let mut srh = StreamingSrhAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            3000.0,
            &storm_u,
            &storm_v,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            srh.update_chunk(2, 4, &u_c[..1], &v_c, &t_lo, Some(&q_lo), ncol, 1),
            Err(FullposError::DimensionMismatch { .. })
        ));
        srh.update_chunk(2, 4, &u_c, &v_c, &t_lo, None, ncol, 1)
            .unwrap();
        assert!(matches!(
            srh.update_chunk(0, 2, &u_c, &v_c, &t_hi, Some(&q_hi), ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        srh.update_chunk(0, 2, &u_c, &v_c, &t_hi, None, ncol, 1)
            .unwrap();
        srh.reset();
        srh.update_chunk(2, 4, &u_c, &v_c, &t_lo, Some(&q_lo), ncol, 1)
            .unwrap();
        assert!(matches!(
            srh.update_chunk(0, 2, &u_c, &v_c, &t_hi, None, ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        srh.update_chunk(0, 2, &u_c, &v_c, &t_hi, Some(&q_hi), ncol, 1)
            .unwrap();

        // 4. StreamingPrecipitationTypeAccumulator (wet-bulb; 2D precip_rate stays unlocked)
        let mut pt = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            PtypeOptions {
                use_wet_bulb: true,
                top_pressure_pa: 10_000.0,
                constants: Some(&tc),
                ..PtypeOptions::default()
            },
            8,
        )
        .unwrap();
        assert!(matches!(
            pt.update_chunk_with_humidity(2, 4, &t_lo[..1], Some(&q_lo), Some(&pr), ncol, 1),
            Err(FullposError::DimensionMismatch { .. })
        ));
        pt.update_chunk_with_humidity(2, 4, &t_lo, None, Some(&pr), ncol, 1)
            .unwrap();
        assert!(matches!(
            pt.update_chunk_with_humidity(0, 2, &t_hi, Some(&q_hi), None, ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        // Passing precip_rate=Some on chunk 1 and None on chunk 2 remains valid.
        pt.update_chunk_with_humidity(0, 2, &t_hi, None, None, ncol, 1)
            .unwrap();
        pt.reset();
        pt.update_chunk_with_humidity(2, 4, &t_lo, Some(&q_lo), Some(&pr), ncol, 1)
            .unwrap();
        assert!(matches!(
            pt.update_chunk_with_humidity(0, 2, &t_hi, None, None, ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        pt.update_chunk_with_humidity(0, 2, &t_hi, Some(&q_hi), None, ncol, 1)
            .unwrap();

        // 5. StreamingTropopauseAccumulator
        let mut trop = StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            TropopauseOptions {
                mode: 2,
                config: None,
                orography_geopotential: Some(&orog),
                constants: Some(&tc),
            },
            8,
        )
        .unwrap();
        assert!(matches!(
            trop.update_chunk_with_humidity(2, 4, &t_lo[..1], Some(&q_lo), ncol, 1),
            Err(FullposError::DimensionMismatch { .. })
        ));
        trop.update_chunk_with_humidity(2, 4, &t_lo, None, ncol, 1)
            .unwrap();
        assert!(matches!(
            trop.update_chunk_with_humidity(0, 2, &t_hi, Some(&q_hi), ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        trop.update_chunk_with_humidity(0, 2, &t_hi, None, ncol, 1)
            .unwrap();
        trop.reset();
        trop.update_chunk_with_humidity(2, 4, &t_lo, Some(&q_lo), ncol, 1)
            .unwrap();
        assert!(matches!(
            trop.update_chunk_with_humidity(0, 2, &t_hi, None, ncol, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        trop.update_chunk_with_humidity(0, 2, &t_hi, Some(&q_hi), ncol, 1)
            .unwrap();
    }
}

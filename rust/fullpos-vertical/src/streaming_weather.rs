//! Bottom-up severe-weather and PBL streaming diagnostics with early exit:
//! - [`StreamingFreezingLevelAccumulator`] (`diagnose_freezing_level`)
//! - [`StreamingCloudBaseAccumulator`] (`diagnose_cloud_base`)
//! - [`StreamingSrhAccumulator`] (`diagnose_srh`)
//! - [`StreamingWindGustAccumulator`] (`diagnose_wind_gust`)
//! - [`StreamingPrecipitationTypeAccumulator`] (`diagnose_precipitation_type`)
//! - [`StreamingCapeCinAccumulator`] (`diagnose_cape_cin`)
//! - [`StreamingTropopauseAccumulator`] (`diagnose_tropopause`)

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::diagnostics::{
    fast_foew_f64_with_tc, fortran_step, fpcincape_step_point_undiluted, CapeBounds, CapeCinResult,
    CapeConfig, CapeParcelState, SrhResult, StormMotionMode, TropopauseResult,
};
use crate::fast_math::{fast_exp_f64, fast_ln_f64, foqs_with_tc};
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, reset_vec_with, take_or_clone_vec, ChunkSeamState,
    HydrostaticStreamState, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
};
use crate::weather::{
    classify_ptype_cold_branch, classify_ptype_warm_branch, split_melting_refreezing_energy,
    wet_bulb_temperature_with_tc, CloudBaseResult, FreezingCrossingMode, FreezingLevelResult,
    PtypeThresholds, SubfreezingMode,
};

/// Type-erased read-only input slice (`f32` or `f64`) so Rayon tile kernels compile once
/// instead of duplicating LLVM codegen across `T = f32 / f64`.
#[derive(Clone, Copy)]
enum WeatherSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> WeatherSlice<'a> {
    #[inline]
    fn from_slice<T: FullposFloat>(slice: &'a [T]) -> Self {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            // SAFETY: `TypeId::of::<T>() == TypeId::of::<f32>()` guarantees `T` is `f32`.
            let s =
                unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f32, slice.len()) };
            Self::F32(s)
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            // SAFETY: `TypeId::of::<T>() == TypeId::of::<f64>()` guarantees `T` is `f64`.
            let s =
                unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f64, slice.len()) };
            Self::F64(s)
        } else {
            unreachable!("FullposFloat is only implemented for f32 and f64")
        }
    }

    #[inline(always)]
    fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline(always)]
    fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[idx]),
            Self::F64(s) => s[idx],
        }
    }
}

enum RowScratch {
    Empty,
    Stack([f64; 256]),
    Heap(Vec<f64>),
}

impl RowScratch {
    #[inline]
    fn for_slice(src: WeatherSlice<'_>, len: usize) -> Self {
        match src {
            WeatherSlice::F64(_) => Self::Empty,
            WeatherSlice::F32(_) if len <= 256 => Self::Stack([0.0; 256]),
            WeatherSlice::F32(_) => Self::Heap(vec![0.0; len]),
        }
    }

    #[inline]
    fn for_opt_slice(src: Option<WeatherSlice<'_>>, len: usize) -> Self {
        match src {
            Some(s) => Self::for_slice(s, len),
            None => Self::Empty,
        }
    }
}

#[inline]
fn read_tile_row_f64<'a>(
    src: WeatherSlice<'a>,
    off: usize,
    len: usize,
    scratch: &'a mut RowScratch,
) -> &'a [f64] {
    match src {
        WeatherSlice::F64(s) => &s[off..off + len],
        WeatherSlice::F32(s) => {
            let dst = match scratch {
                RowScratch::Stack(arr) => &mut arr[..len],
                RowScratch::Heap(v) => &mut v[..len],
                RowScratch::Empty => unreachable!("RowScratch::Empty used for f32"),
            };
            for (d, &v) in dst.iter_mut().zip(&s[off..off + len]) {
                *d = f64::from(v);
            }
            dst
        }
    }
}

#[inline(never)]
fn weather_gphpre_layer(
    p0: f64,
    p1: f64,
    is_top: bool,
    has_zero_top: bool,
    top_pressure: f64,
) -> (f64, f64) {
    eval_gphpre_layer_fast(p0, p1, is_top, has_zero_top, top_pressure)
}

/// Generate a disjoint horizontal tile struct + 1D / strided parallel dispatcher for a
/// streaming weather accumulator. Every tile owns non-overlapping `&mut [...]` slices of width
/// `stream_tile_cols()`, preventing locks and false sharing across Rayon workers.
macro_rules! define_weather_tile {
    ($tile_name:ident, { $( $field:ident : $ty:ty ),+ $(,)? }) => {
        struct $tile_name<'a> {
            $( $field: &'a mut [$ty], )+
        }

        impl<'a> $tile_name<'a> {
            #[inline(never)]
            fn collect_1d(self, tile_w: usize, cap: usize) -> Vec<Self> {
                let mut out = Vec::with_capacity(cap);
                $( let mut $field = self.$field.chunks_mut(tile_w); )+
                while let ( $( Some($field), )+ ) = ( $( $field.next(), )+ ) {
                    out.push(Self { $( $field, )+ });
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
                for o in 0..n_outer {
                    $( let mut $field = $field.next().expect("row slice").chunks_mut(tile_w); )+
                    let mut t_idx = 0usize;
                    while let ( $( Some($field), )+ ) = ( $( $field.next(), )+ ) {
                        out.push((o, t_idx * tile_w, Self { $( $field, )+ }));
                        t_idx += 1;
                    }
                }
                out
            }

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
                        self.collect_1d(tile_w, ncol.div_ceil(tile_w))
                            .into_par_iter()
                            .enumerate()
                            .map(|(t_idx, tile)| run_1d(t_idx * tile_w, tile))
                            .sum()
                    }
                } else if !parallel && n_outer == 1 && n_inner <= tile_w {
                    run_strided(0, 0, self)
                } else {
                    let tiles = self.collect_strided(n_outer, n_inner, tile_w);
                    if parallel {
                        tiles
                            .into_par_iter()
                            .map(|(o, col_start, tile)| run_strided(o, col_start, tile))
                            .sum()
                    } else {
                        tiles
                            .into_iter()
                            .map(|(o, col_start, tile)| run_strided(o, col_start, tile))
                            .sum()
                    }
                }
            }
        }
    };
}

// ============================================================================
// 1. StreamingFreezingLevelAccumulator (FPZ0 with early exit)
// ============================================================================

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
        let hydro = HydrostaticStreamState::new_hybrid(ak, bk, ps, Some(&phis), constants)?;
        let nlev = hydro.nlev();
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?
            .with_half_seam();
        seam.fill_nan();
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
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(t_chunk),
            q_chunk.map(WeatherSlice::from_slice),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: WeatherSlice<'_>,
        q_chunk: Option<WeatherSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let exp = self.ncol * chunk_levels;
        if n_outer * n_inner != self.ncol
            || t_chunk.len() != exp
            || q_chunk.is_some_and(|q| q.len() != exp)
        {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {exp}"),
                actual: t_chunk.len().to_string(),
            });
        }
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
            ..
        } = self;

        let hparts = hydro.update_parts_mut();
        let constants = hparts.constants;
        let top_pressure = constants.effective_top_pressure();
        let inv_g = 1.0 / constants.g;
        let ak = hparts.ak;
        let bk = hparts.bk;
        let ps = hparts.ps;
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
                    if can_early_exit && tile.done[lj] != 0 {
                        continue;
                    }
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let zs_j = z_sfc[j];
                    let off = j * chunk_levels;
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = k_start + lk;
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let t_k = t_chunk.get_f64(off + lk);
                        let q_k = q_chunk.map_or(0.0, |q| q.get_f64(off + lk).max(0.0));
                        if tile.step_col(lj, &ctx, k_glob, (p0, p1), (ps_j, zs_j), (t_k, q_k)) {
                            tile_done += 1;
                            break;
                        }
                    }
                }
                tile_done
            },
            &|o, col_start, mut tile| {
                let tile_cols = tile.done.len();
                let mut active_cols = if can_early_exit {
                    tile.done.iter().filter(|&&d| d == 0).count()
                } else {
                    tile_cols
                };
                if active_cols == 0 {
                    return 0;
                }
                let global_col_start = o * n_inner + col_start;
                let ps_row = &ps[global_col_start..global_col_start + tile_cols];
                let zs_row = &z_sfc[global_col_start..global_col_start + tile_cols];
                let mut t_scratch = RowScratch::for_slice(t_chunk, tile_cols);
                let mut q_scratch = RowScratch::for_opt_slice(q_chunk, tile_cols);
                let mut tile_done = 0usize;
                for lk in (0..chunk_levels).rev() {
                    if can_early_exit && active_cols == 0 {
                        break;
                    }
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let t_row = read_tile_row_f64(t_chunk, row_off, tile_cols, &mut t_scratch);
                    let q_row =
                        q_chunk.map(|q| read_tile_row_f64(q, row_off, tile_cols, &mut q_scratch));
                    for lj in 0..tile_cols {
                        if can_early_exit && tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let p0 = a0 + b0 * ps_j;
                        let p1 = a1 + b1 * ps_j;
                        let t_k = t_row[lj];
                        let q_k = q_row.map_or(0.0, |q| q[lj].max(0.0));
                        if tile.step_col(lj, &ctx, k_glob, (p0, p1), (ps_j, zs_row[lj]), (t_k, q_k))
                        {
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
        Ok(seam.is_all_done())
    }

    fn apply_subfreezing_surface(&self, h: &mut [f64], h_agl: &mut [f64], p: &mut [f64]) {
        if self.subfreezing_mode != SubfreezingMode::Surface || self.ncol == 0 {
            return;
        }
        let ps = self.hydro.ps();
        let apply_tile = |col_start: usize, h_t: &mut [f64], ha_t: &mut [f64], p_t: &mut [f64]| {
            for lj in 0..h_t.len() {
                let j = col_start + lj;
                if self.found[j] == 0
                    && self.t_bot[j].is_finite()
                    && self.t_bot[j] < self.target_temp
                {
                    h_t[lj] = self.z_sfc[j];
                    ha_t[lj] = 0.0;
                    p_t[lj] = ps[j];
                }
            }
        };
        let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);
        if should_parallelize(self.ncol) {
            h.par_chunks_mut(tile_w)
                .zip(h_agl.par_chunks_mut(tile_w))
                .zip(p.par_chunks_mut(tile_w))
                .enumerate()
                .for_each(|(t_idx, ((ht, hat), pt))| {
                    apply_tile(t_idx * tile_w, ht, hat, pt);
                });
        } else {
            apply_tile(0, h, h_agl, p);
        }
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
    done: u8,
});

struct FreezingStepCtx {
    nlev: usize,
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
        let pf_k = 0.5 * (p0 + p1);
        let (lnpr, alph) =
            weather_gphpre_layer(p0, p1, k_glob == 0, ctx.has_zero_top, ctx.top_pressure);
        let r_moist = if ctx.has_q {
            ctx.constants.rd + (ctx.constants.rv - ctx.constants.rd) * q_k
        } else {
            ctx.constants.rd
        };
        let rt = r_moist * t_k;
        let z_k = (self.phi_half[lj] + alph * rt) * ctx.inv_g;
        self.phi_half[lj] += rt * lnpr;

        if k_glob == ctx.nlev - 1 {
            self.t_bot[lj] = t_k;
            if ctx.crossing_mode == FreezingCrossingMode::SurfaceZero
                && t_k.is_finite()
                && t_k <= ctx.target_temp
            {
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
                let dt = lo_t - t_k;
                let w = if dt.abs() <= 1.0e-12 {
                    0.5
                } else {
                    ((ctx.target_temp - t_k) / dt).clamp(0.0, 1.0)
                };
                let ln_p0 = fast_ln_f64(pf_k);
                let ln_p1 = fast_ln_f64(self.prev_p[lj]);
                let p_iso = fast_exp_f64(ln_p0 + w * (ln_p1 - ln_p0));
                let z_iso = z_k + w * (self.prev_z[lj] - z_k);
                let is_up_cooling = lo_t >= ctx.target_temp && t_k <= ctx.target_temp;
                let accept = match ctx.crossing_mode {
                    FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero => {
                        self.found[lj] == 0
                    }
                    FreezingCrossingMode::Highest => {
                        if is_up_cooling {
                            self.found_up[lj] = 1;
                            true
                        } else {
                            self.found_up[lj] == 0
                        }
                    }
                };
                if accept {
                    self.out_h[lj] = z_iso;
                    self.out_h_agl[lj] = z_iso - zs_j;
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
            + self.found.len() as u64
            + self.hydro.memory_bytes()
            + self.seam.memory_bytes();
        let per_level_input_bytes = (self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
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
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let mut h = self.out_h.clone();
        let mut h_agl = self.out_h_agl.clone();
        let mut p = self.out_p.clone();
        self.apply_subfreezing_surface(&mut h, &mut h_agl, &mut p);
        Ok(FreezingLevelResult {
            height: h,
            height_above_orography: h_agl,
            pressure: p,
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        let mut h = std::mem::take(&mut self.out_h);
        let mut h_agl = std::mem::take(&mut self.out_h_agl);
        let mut p = std::mem::take(&mut self.out_p);
        self.apply_subfreezing_surface(&mut h, &mut h_agl, &mut p);
        drop(std::mem::take(&mut self.t_bot));
        drop(std::mem::take(&mut self.found));
        drop(std::mem::take(&mut self.found_up));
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
        let ncol = ps.len();
        let zs = match z_sfc {
            Some(z) => z.to_vec(),
            None => vec![0.0; ncol],
        };
        let phis: Vec<f64> = zs.iter().map(|&z| z * constants.g).collect();
        let hydro = HydrostaticStreamState::new_hybrid(ak, bk, ps, Some(&phis), constants)?;
        let nlev = hydro.nlev();
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
        seam.fill_nan();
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
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(cc_chunk),
            WeatherSlice::from_slice(t_chunk),
            q_chunk.map(WeatherSlice::from_slice),
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        cc_chunk: WeatherSlice<'_>,
        t_chunk: WeatherSlice<'_>,
        q_chunk: Option<WeatherSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let exp = self.ncol * chunk_levels;
        if n_outer * n_inner != self.ncol
            || cc_chunk.len() != exp
            || t_chunk.len() != exp
            || q_chunk.is_some_and(|q| q.len() != exp)
        {
            return Err(FullposError::DimensionMismatch {
                expected: format!("chunk len {exp}"),
                actual: format!("cc={}, t={}", cc_chunk.len(), t_chunk.len()),
            });
        }
        let ncol = self.ncol;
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
        let has_zero_top = hparts.has_zero_top;
        let sm = seam.split_mut();
        let ctx = CloudBaseStepCtx {
            base_threshold,
            ceiling_threshold,
            has_q: q_chunk.is_some(),
            has_zero_top,
            top_pressure,
            inv_g,
            constants,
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
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = k_start + lk;
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let cc = cc_chunk.get_f64(off + lk);
                        let t_k = t_chunk.get_f64(off + lk);
                        let q_k = q_chunk.map_or(0.0, |q| q.get_f64(off + lk).max(0.0));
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
                let mut cc_scratch = RowScratch::for_slice(cc_chunk, tile_cols);
                let mut t_scratch = RowScratch::for_slice(t_chunk, tile_cols);
                let mut q_scratch = RowScratch::for_opt_slice(q_chunk, tile_cols);
                let mut tile_done = 0usize;
                for lk in (0..chunk_levels).rev() {
                    if active_cols == 0 {
                        break;
                    }
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let cc_row = read_tile_row_f64(cc_chunk, row_off, tile_cols, &mut cc_scratch);
                    let t_row = read_tile_row_f64(t_chunk, row_off, tile_cols, &mut t_scratch);
                    let q_row =
                        q_chunk.map(|q| read_tile_row_f64(q, row_off, tile_cols, &mut q_scratch));
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let p0 = a0 + b0 * ps_j;
                        let p1 = a1 + b1 * ps_j;
                        let cc = cc_row[lj];
                        let t_k = t_row[lj];
                        let q_k = q_row.map_or(0.0, |q| q[lj].max(0.0));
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
        Ok(seam.is_all_done())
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
    base_threshold: f64,
    ceiling_threshold: f64,
    has_q: bool,
    has_zero_top: bool,
    top_pressure: f64,
    inv_g: f64,
    constants: ThermodynamicConstants,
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
        let (cc, t_k, q_k) = cctq;
        let pf_k = 0.5 * (p0 + p1);
        let (lnpr, alph) =
            weather_gphpre_layer(p0, p1, k_glob == 0, ctx.has_zero_top, ctx.top_pressure);
        let r_moist = if ctx.has_q {
            ctx.constants.rd + (ctx.constants.rv - ctx.constants.rd) * q_k
        } else {
            ctx.constants.rd
        };
        let rt = r_moist * t_k;
        let z_k = (self.phi_half[lj] + alph * rt) * ctx.inv_g;
        self.phi_half[lj] += rt * lnpr;

        if cc.is_finite() {
            if self.found_base[lj] == 0 && cc >= ctx.base_threshold {
                self.cloud_base[lj] = z_k;
                self.cloud_base_agl[lj] = (z_k - zs_j).max(0.0);
                self.cloud_base_p[lj] = pf_k;
                self.found_base[lj] = 1;
            }
            if self.found_ceil[lj] == 0 && cc > ctx.ceiling_threshold {
                self.ceiling[lj] = z_k;
                self.ceiling_agl[lj] = (z_k - zs_j).max(0.0);
                self.ceiling_p[lj] = pf_k;
                self.found_ceil[lj] = 1;
            }
            if self.found_base[lj] != 0 && self.found_ceil[lj] != 0 {
                self.done[lj] = 1;
                return true;
            }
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
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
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
        reset_vec_with(&mut self.cloud_base, self.ncol, f64::NAN);
        reset_vec_with(&mut self.ceiling, self.ncol, f64::NAN);
        reset_vec_with(&mut self.cloud_base_agl, self.ncol, f64::NAN);
        reset_vec_with(&mut self.ceiling_agl, self.ncol, f64::NAN);
        reset_vec_with(&mut self.cloud_base_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.ceiling_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.found_base, self.ncol, 0);
        reset_vec_with(&mut self.found_ceil, self.ncol, 0);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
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
        let ncol = ps.len();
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
        let hydro = HydrostaticStreamState::new_hybrid(ak, bk, ps, Some(&orog_v), constants)?;
        let nlev = hydro.nlev();
        let seam = ChunkSeamState::new(ncol, nlev, 1, 2, StreamDirection::BottomUp, true)?
            .with_half_seam();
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
            srh: vec![0.0; ncol],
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
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(u_chunk),
            WeatherSlice::from_slice(v_chunk),
            WeatherSlice::from_slice(t_chunk),
            q_chunk.map(WeatherSlice::from_slice),
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: WeatherSlice<'_>,
        v_chunk: WeatherSlice<'_>,
        t_chunk: WeatherSlice<'_>,
        q_chunk: Option<WeatherSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let exp = self.ncol * chunk_levels;
        if n_outer * n_inner != self.ncol
            || u_chunk.len() != exp
            || v_chunk.len() != exp
            || t_chunk.len() != exp
            || q_chunk.is_some_and(|q| q.len() != exp)
        {
            return Err(FullposError::DimensionMismatch {
                expected: format!("chunk len {exp}"),
                actual: format!("u={}", u_chunk.len()),
            });
        }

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
        let has_zero_top = hparts.has_zero_top;

        let sm = seam.split_mut();
        let (prev_u, prev_v) = sm.field_seams.split_at_mut(ncol);
        let prev_v = &mut prev_v[..ncol];
        let prev_phi = &mut sm.half_seam[..ncol];
        let ctx = SrhStepCtx {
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
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = k_start + lk;
                        let can_pair = k_glob < nlev - 1 && (has_prev || lk < chunk_levels - 1);
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let uk = u_chunk.get_f64(off + lk);
                        let vk = v_chunk.get_f64(off + lk);
                        let tk = t_chunk.get_f64(off + lk);
                        let qk = q_chunk.map_or(0.0, |q| q.get_f64(off + lk).max(0.0));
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
                let mut u_scratch = RowScratch::for_slice(u_chunk, tile_cols);
                let mut v_scratch = RowScratch::for_slice(v_chunk, tile_cols);
                let mut t_scratch = RowScratch::for_slice(t_chunk, tile_cols);
                let mut q_scratch = RowScratch::for_opt_slice(q_chunk, tile_cols);
                let mut tile_done = 0usize;
                for lk in (0..chunk_levels).rev() {
                    if active_cols == 0 {
                        break;
                    }
                    let k_glob = k_start + lk;
                    let can_pair = k_glob < nlev - 1 && (has_prev || lk < chunk_levels - 1);
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let u_row = read_tile_row_f64(u_chunk, row_off, tile_cols, &mut u_scratch);
                    let v_row = read_tile_row_f64(v_chunk, row_off, tile_cols, &mut v_scratch);
                    let t_row = read_tile_row_f64(t_chunk, row_off, tile_cols, &mut t_scratch);
                    let q_row =
                        q_chunk.map(|q| read_tile_row_f64(q, row_off, tile_cols, &mut q_scratch));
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
                        let qk = q_row.map_or(0.0, |q| q[lj].max(0.0));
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
        Ok(seam.is_all_done())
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
        let (lnpr, alph) =
            weather_gphpre_layer(p0, p1, k_glob == 0, ctx.has_zero_top, ctx.top_pressure);
        let r_moist = if ctx.has_q {
            ctx.constants.rd + (ctx.constants.rv - ctx.constants.rd) * q_k_safe(qk)
        } else {
            ctx.constants.rd
        };
        let rt = r_moist * tk;
        let phi_f = self.phi_half[lj] + alph * rt;
        self.phi_half[lj] += rt * lnpr;

        if can_pair {
            // Exact match to `fpsrh_col_with_tc`: `mask = 1 if prev_phi <= z_thresh else 0`
            if self.prev_phi[lj] <= z_thresh {
                let dz = (phi_f - self.prev_phi[lj]) / ctx.rg;
                if dz.abs() > 0.0 {
                    let dudz = (uk - self.prev_u[lj]) / dz;
                    let dvdz = (vk - self.prev_v[lj]) / dz;
                    self.srh[lj] +=
                        ((self.prev_v[lj] - cv) * dudz - (self.prev_u[lj] - cu) * dvdz) * dz;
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
fn q_k_safe(q: f64) -> f64 {
    if q.is_finite() {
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
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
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
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let _ = self.mode;
        Ok(SrhResult {
            srh: self.srh.clone(),
            storm_u: self.storm_u.clone(),
            storm_v: self.storm_v.clone(),
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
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
    /// Aerodynamic surface roughness length `z0` [m].
    pub roughness_length: Option<&'a [f64]>,
    /// Obukhov length `L` [m].
    pub obukhov_length: Option<&'a [f64]>,
    /// 2 m air temperature [K] (must be paired with `t_skin` if supplied).
    pub t2m: Option<&'a [f64]>,
    /// Skin / surface temperature [K] (must be paired with `t2m` if supplied).
    pub t_skin: Option<&'a [f64]>,
    /// Convective precipitation [kg m-2 / m] gating the 850–950 hPa downdraft boost.
    pub convective_precip: Option<&'a [f64]>,
    /// Universal turbulent gust factor `C_ugn` (OpenIFS default `7.71`).
    pub c_ugn: f64,
    /// Convective downdraft wind-shear factor `C_conv` (OpenIFS CY49R1 default `0.3`).
    pub c_conv: f64,
    /// PBL depth scale `z_i` [m] (default `1000.0`).
    pub pbl_height: f64,
    /// Fallback roughness length `z0` [m] when `roughness_length` is omitted (default `0.03`).
    pub default_roughness: f64,
    /// Minimum convective precipitation threshold gating downdraft boost (default `0.0`).
    pub conv_precip_threshold: f64,
    /// Linear ramp scale above `conv_precip_threshold` (default `0.0`, step gate).
    pub conv_precip_scale: f64,
    /// Optional custom [`ThermodynamicConstants`].
    pub constants: Option<&'a ThermodynamicConstants>,
    /// von Karman constant `kappa` (default `0.4`).
    pub von_karman: f64,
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
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    von_karman: f64,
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
        if options.t2m.is_some() != options.t_skin.is_some() {
            return Err(FullposError::InvalidArgument(
                "t2m and t_skin must be provided together for thermal stability proxy".to_string(),
            ));
        }
        if !options.von_karman.is_finite() || options.von_karman <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "von_karman must be positive and finite, got {}",
                options.von_karman
            )));
        }
        if !options.c_ugn.is_finite()
            || options.c_ugn < 0.0
            || !options.c_conv.is_finite()
            || options.c_conv < 0.0
        {
            return Err(FullposError::InvalidArgument(
                "gust coefficients c_ugn and c_conv must be finite and non-negative".to_string(),
            ));
        }
        if !options.pbl_height.is_finite() || options.pbl_height <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "pbl_height must be positive and finite, got {}",
                options.pbl_height
            )));
        }
        if !options.default_roughness.is_finite() || options.default_roughness <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "default_roughness must be positive and finite, got {}",
                options.default_roughness
            )));
        }
        let thermo = resolve_custom_thermo(options.constants)?;
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 2, StreamDirection::BottomUp, true)?;
        seam.fill_nan();
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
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
            c_ugn: options.c_ugn,
            c_conv: options.c_conv,
            pbl_height: options.pbl_height,
            default_roughness: options.default_roughness,
            conv_precip_threshold: options.conv_precip_threshold,
            conv_precip_scale: options.conv_precip_scale,
            von_karman: options.von_karman,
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
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(u_chunk),
            WeatherSlice::from_slice(v_chunk),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: WeatherSlice<'_>,
        v_chunk: WeatherSlice<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol
            || u_chunk.len() != self.ncol * chunk_levels
            || v_chunk.len() != self.ncol * chunk_levels
        {
            return Err(FullposError::DimensionMismatch {
                expected: format!("chunk len {}", self.ncol * chunk_levels),
                actual: u_chunk.len().to_string(),
            });
        }
        let ncol = self.ncol;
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
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = k_start + lk;
                        let pf = 0.5
                            * (ak[k_glob]
                                + bk[k_glob] * ps_j
                                + ak[k_glob + 1]
                                + bk[k_glob + 1] * ps_j);
                        let uk = u_chunk.get_f64(off + lk);
                        let vk = v_chunk.get_f64(off + lk);
                        if tile.step_col(lj, pf, uk, vk) {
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
                let mut u_scratch = RowScratch::for_slice(u_chunk, tile_cols);
                let mut v_scratch = RowScratch::for_slice(v_chunk, tile_cols);
                let mut tile_done = 0usize;
                for lk in (0..chunk_levels).rev() {
                    if active_cols == 0 {
                        break;
                    }
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let u_row = read_tile_row_f64(u_chunk, row_off, tile_cols, &mut u_scratch);
                    let v_row = read_tile_row_f64(v_chunk, row_off, tile_cols, &mut v_scratch);
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let pf = 0.5 * (a0 + b0 * ps_j + a1 + b1 * ps_j);
                        if tile.step_col(lj, pf, u_row[lj], v_row[lj]) {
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
    fn step_col(&mut self, lj: usize, pf: f64, uk: f64, vk: f64) -> bool {
        if self.prev_p[lj].is_finite() {
            let dp = pf - self.prev_p[lj];
            if self.got_950[lj] == 0 && self.prev_p[lj] >= 95_000.0 && pf <= 95_000.0 {
                let w = if dp.abs() > 0.0 {
                    (95_000.0 - self.prev_p[lj]) / dp
                } else {
                    0.0
                };
                self.u950[lj] = self.prev_u[lj] + w * (uk - self.prev_u[lj]);
                self.v950[lj] = self.prev_v[lj] + w * (vk - self.prev_v[lj]);
                self.got_950[lj] = 1;
            }
            if self.got_850[lj] == 0 && self.prev_p[lj] >= 85_000.0 && pf <= 85_000.0 {
                let w = if dp.abs() > 0.0 {
                    (85_000.0 - self.prev_p[lj]) / dp
                } else {
                    0.0
                };
                self.u850[lj] = self.prev_u[lj] + w * (uk - self.prev_u[lj]);
                self.v850[lj] = self.prev_v[lj] + w * (vk - self.prev_v[lj]);
                self.got_850[lj] = 1;
                self.done[lj] = 1;
                return true;
            }
        }
        if pf < 85_000.0 && self.got_850[lj] == 0 {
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
        crate::weather::diagnose_wind_gust_f64_with_thermo(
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
            self.c_ugn,
            self.c_conv,
            self.pbl_height,
            self.default_roughness,
            self.conv_precip_threshold,
            self.conv_precip_scale,
            self.von_karman,
            self.thermo,
        )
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
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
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
        self.compute_gust()
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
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

const PTYPE_FLAG_INIT: u8 = 1 << 0;
const PTYPE_FLAG_WARM_BRANCH: u8 = 1 << 1;
const PTYPE_FLAG_IN_COLD: u8 = 1 << 2;
const PTYPE_FLAG_ENTERED_WARM: u8 = 1 << 3;
const PTYPE_FLAG_SUBFREEZING_ALOFT: u8 = 1 << 4;
const PTYPE_FLAG_RESOLVED: u8 = 1 << 5;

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
            top_pressure_pa: 30_000.0,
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
        if !options.top_pressure_pa.is_finite() || options.top_pressure_pa < 0.0 {
            return Err(FullposError::InvalidArgument(
                "top_pressure_pa must be non-negative and finite".to_string(),
            ));
        }
        if !options.precip_threshold.is_finite() {
            return Err(FullposError::InvalidArgument(
                "precip_threshold must be finite".to_string(),
            ));
        }
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev == 0 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(
                "invalid ak/bk for StreamingPrecipitationTypeAccumulator".to_string(),
            ));
        }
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
        let seam = ChunkSeamState::new(ncol, nlev, 0, 0, StreamDirection::BottomUp, true)?;
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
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
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(t_chunk),
            q_chunk.map(WeatherSlice::from_slice),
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
        t_chunk: WeatherSlice<'_>,
        q_chunk: Option<WeatherSlice<'_>>,
        precip_rate: Option<&[f64]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol
            || t_chunk.len() != self.ncol * chunk_levels
            || q_chunk.is_some_and(|qc| qc.len() != self.ncol * chunk_levels)
            || precip_rate.is_some_and(|pr| pr.len() != self.ncol)
        {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
                actual: t_chunk.len().to_string(),
            });
        }
        let ncol = self.ncol;
        let nlev = self.nlev;
        let top_pressure_pa = self.top_pressure_pa;
        let precip_threshold = self.precip_threshold;
        let active_wb = self.use_wet_bulb && q_chunk.is_some();
        let ctx = PrecipTypeStepCtx {
            nlev,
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
        Ok(seam.is_all_done())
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
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        ts_slice: Option<&[f64]>,
        precip_rate: Option<&[f64]>,
        precip_threshold: f64,
        t_chunk: WeatherSlice<'_>,
        q_chunk: Option<WeatherSlice<'_>>,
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
            for lk in (0..chunk_levels).rev() {
                let k_glob = k_start + lk;
                let pb = if k_glob + 1 == nlev {
                    ps_j
                } else {
                    ak[k_glob + 1] + bk[k_glob + 1] * ps_j
                };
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
        nlev: usize,
        n_inner: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        ts_slice: Option<&[f64]>,
        precip_rate: Option<&[f64]>,
        precip_threshold: f64,
        t_chunk: WeatherSlice<'_>,
        q_chunk: Option<WeatherSlice<'_>>,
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
        let mut t_scratch = RowScratch::for_slice(t_chunk, tile_cols);
        let mut q_scratch = if USE_WET_BULB {
            RowScratch::for_opt_slice(q_chunk, tile_cols)
        } else {
            RowScratch::Empty
        };
        for lk in (0..chunk_levels).rev() {
            if active_cols == 0 {
                break;
            }
            let k_glob = k_start + lk;
            let a0 = ak[k_glob];
            let b0 = bk[k_glob];
            let is_bottom = k_glob + 1 == nlev;
            let a1 = if is_bottom { 0.0 } else { ak[k_glob + 1] };
            let b1 = if is_bottom { 1.0 } else { bk[k_glob + 1] };
            let row_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = read_tile_row_f64(t_chunk, row_off, tile_cols, &mut t_scratch);
            let q_row = if USE_WET_BULB {
                q_chunk.map(|qc| read_tile_row_f64(qc, row_off, tile_cols, &mut q_scratch))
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
        let te_k = if USE_WET_BULB {
            if let Some(qv) = qk {
                wet_bulb_temperature_with_tc(tk, qv, pf, ctx.thermo)
            } else {
                tk
            }
        } else {
            tk
        };
        if !te_k.is_finite() {
            return self.resolve_dry_or_invalid(lj);
        }

        let t_melt = ctx.thresholds.t_melt;
        if k_glob == ctx.nlev - 1 || (self.flags[lj] & PTYPE_FLAG_INIT) == 0 {
            let tg = t_sfc_j.filter(|v| v.is_finite()).unwrap_or(te_k);
            self.flags[lj] |= PTYPE_FLAG_INIT;
            self.t_ground[lj] = tg;
            self.prev_p[lj] = pf;
            self.prev_te[lj] = te_k;
            self.pa_accum[lj] = 0.0;
            self.na_sfc_cold[lj] = 0.0;
            self.t_warm_max[lj] = f64::NEG_INFINITY;
            if te_k < t_melt || tg < t_melt {
                if te_k < t_melt {
                    self.flags[lj] |= PTYPE_FLAG_IN_COLD;
                }
            } else {
                self.flags[lj] |= PTYPE_FLAG_WARM_BRANCH;
                if tg - t_melt > ctx.thresholds.t_sfc_rain_offset {
                    self.ptype[lj] = 1.0;
                    self.flags[lj] |= PTYPE_FLAG_RESOLVED;
                    self.done[lj] = 1;
                    return true;
                }
            }
        } else {
            let p_prev = self.prev_p[lj];
            let te_prev = self.prev_te[lj];
            let dlnp = fast_ln_f64(p_prev / pf).max(0.0);
            let (pa, na) =
                split_melting_refreezing_energy(te_k, te_prev, dlnp, t_melt, ctx.thermo.rd());
            if (self.flags[lj] & PTYPE_FLAG_WARM_BRANCH) == 0 {
                let entered_warm = (self.flags[lj] & PTYPE_FLAG_ENTERED_WARM) != 0;
                let in_cold = (self.flags[lj] & PTYPE_FLAG_IN_COLD) != 0;
                if !entered_warm {
                    if in_cold {
                        self.na_sfc_cold[lj] += na;
                        if te_k >= t_melt {
                            self.flags[lj] |= PTYPE_FLAG_ENTERED_WARM;
                            self.pa_accum[lj] += pa;
                            self.t_warm_max[lj] = self.t_warm_max[lj].max(te_k);
                        }
                    } else {
                        self.pa_accum[lj] += pa;
                        self.t_warm_max[lj] = self.t_warm_max[lj].max(te_prev).max(te_k);
                        if te_k < t_melt {
                            self.flags[lj] |= PTYPE_FLAG_IN_COLD | PTYPE_FLAG_ENTERED_WARM;
                        }
                    }
                } else if te_k >= t_melt || te_prev >= t_melt {
                    self.pa_accum[lj] += pa;
                    self.t_warm_max[lj] = self.t_warm_max[lj].max(te_prev).max(te_k);
                    if te_k < t_melt {
                        self.done[lj] = 1;
                        return true;
                    }
                } else {
                    self.done[lj] = 1;
                    return true;
                }
            } else {
                self.pa_accum[lj] += pa;
                if self.pa_accum[lj] >= ctx.thresholds.pa_complete_melt {
                    self.ptype[lj] = 1.0;
                    self.flags[lj] |= PTYPE_FLAG_RESOLVED;
                    self.done[lj] = 1;
                    return true;
                }
                if te_k < t_melt {
                    self.flags[lj] |= PTYPE_FLAG_SUBFREEZING_ALOFT;
                    self.done[lj] = 1;
                    return true;
                }
            }
            self.prev_p[lj] = pf;
            self.prev_te[lj] = te_k;
        }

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
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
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
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let mut out = self.ptype.clone();
        self.finalize_ptype_in_place(&mut out);
        Ok(out)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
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
                if (fl & PTYPE_FLAG_INIT) == 0 {
                    *dst = 0.0;
                } else if (fl & PTYPE_FLAG_WARM_BRANCH) == 0 {
                    *dst = classify_ptype_cold_branch(
                        self.pa_accum[j],
                        self.na_sfc_cold[j],
                        self.t_warm_max[j],
                        self.t_ground[j],
                        &thresholds,
                    ) as f64;
                } else {
                    *dst = classify_ptype_warm_branch(
                        self.pa_accum[j],
                        self.t_ground[j],
                        (fl & PTYPE_FLAG_SUBFREEZING_ALOFT) != 0,
                        &thresholds,
                    ) as f64;
                }
            }
        };
        let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);
        if should_parallelize(self.ncol) {
            out.par_chunks_mut(tile_w)
                .enumerate()
                .for_each(|(t_idx, out_t)| apply_tile(t_idx * tile_w, out_t));
        } else {
            apply_tile(0, out);
        }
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
        let bounds = CapeBounds::from_runtime_config();
        bounds.validate()?;
        let hydro = HydrostaticStreamState::new_hybrid(ak, bk, ps, orog, constants)?;
        let ncol = hydro.ncol();
        let nlev = hydro.nlev();
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
        seam.fill_nan();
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
            cape: vec![0.0; ncol],
            cin: vec![0.0; ncol],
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
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(t_chunk),
            WeatherSlice::from_slice(q_chunk),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: WeatherSlice<'_>,
        q_chunk: WeatherSlice<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let exp = self.ncol * chunk_levels;
        if n_outer * n_inner != self.ncol || t_chunk.len() != exp || q_chunk.len() != exp {
            return Err(FullposError::DimensionMismatch {
                expected: format!("chunk len {exp}"),
                actual: t_chunk.len().to_string(),
            });
        }
        let ncol = self.ncol;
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
        let foew_tmin = fast_foew_f64_with_tc(bounds.t_min, 1.0, &thermo);
        let ak = hparts.ak;
        let bk = hparts.bk;
        let ps = hparts.ps;
        let sm = seam.split_mut();
        let ctx = CapeCinStepCtx {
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
                    for lk in (0..chunk_levels).rev() {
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
                let mut t_scratch = RowScratch::for_slice(t_chunk, tile_cols);
                let mut q_scratch = RowScratch::for_slice(q_chunk, tile_cols);
                let mut tile_done = 0usize;
                for lk in (0..chunk_levels).rev() {
                    if active_cols == 0 {
                        break;
                    }
                    let k_glob = k_start + lk;
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let t_row = read_tile_row_f64(t_chunk, row_off, tile_cols, &mut t_scratch);
                    let q_row = read_tile_row_f64(q_chunk, row_off, tile_cols, &mut q_scratch);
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
        if k_glob < ctx.ntcvim {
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
            (k_glob == ctx.ntcvim) || (ctx.top_pressure_pa > 0.0 && pf < ctx.top_pressure_pa);
        let (inv_p_up, zlog_up) = if !stop_here {
            let pf_up = 0.5 * ((ctx.ak[k_glob - 1] + ctx.bk[k_glob - 1] * ps_j) + p0);
            (1.0 / pf_up, fast_ln_f64(pf_up / pf))
        } else {
            (0.0, 0.0)
        };

        let prev_klcl = st.klcl;
        let prev_kfcl = st.kfcl;
        let prev_klnb = st.klnb;
        fpcincape_step_point_undiluted(
            &mut st,
            k_glob + 1,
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
                let zbincape = fortran_step(ca - gcapemin);
                zbincape * gcinmax.min(ci) + (1.0 - zbincape) * gmiscinv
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
        // Normalize invalid -1 levels cleanly if any
        for idx in 0..self.ncol {
            if lcl_level[idx] < 1 {
                lcl_level[idx] = -1;
                lcl_pressure[idx] = f64::NAN;
            }
            if lfc_level[idx] < 1 {
                lfc_level[idx] = -1;
                lfc_pressure[idx] = f64::NAN;
            }
            if el_level[idx] < 1 {
                el_level[idx] = -1;
                el_pressure[idx] = f64::NAN;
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
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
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
        let mut cloned = self.clone();
        Ok(cloned.build_cape_result(false))
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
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
        let cfg = CapeConfig::default();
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

/// Bottom-up WMO tropopause (`TROPLEV`) streaming accumulator with early exit above `p_min_pa`.
#[derive(Debug, Clone)]
pub struct StreamingTropopauseAccumulator {
    ncol: usize,
    nlev: usize,
    ak: Vec<f64>,
    bk: Vec<f64>,
    ps: Vec<f64>,
    p_min_pa: f64,
    p_max_pa: f64,
    lapse_rate: f64,
    constants: ThermodynamicConstants,
    seam: ChunkSeamState,
    trop_p: Vec<f64>,
    trop_t: Vec<f64>,
    trop_level: Vec<usize>,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingTropopauseAccumulator {
    /// Initialize a bottom-up WMO lapse-rate tropopause (`TROPLEV`) accumulator bounded to `[p_min_pa, p_max_pa]`.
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

    /// Initialize a bottom-up WMO lapse-rate tropopause (`TROPLEV`) accumulator with a custom lapse-rate threshold.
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
        constants.validate()?;
        if !lapse_rate.is_finite() {
            return Err(FullposError::InvalidArgument(
                "lapse_rate must be finite".to_string(),
            ));
        }
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev < 2 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(
                "invalid ak/bk for StreamingTropopauseAccumulator".to_string(),
            ));
        }
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
        seam.fill_nan();
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            p_min_pa,
            p_max_pa,
            lapse_rate,
            constants,
            seam,
            trop_p: vec![f64::NAN; ncol],
            trop_t: vec![f64::NAN; ncol],
            trop_level: vec![usize::MAX; ncol],
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up temperature chunk `[k_start, k_stop)` of layout `(n_outer, chunk_levels, n_inner)`.
    ///
    /// Marks columns done on first WMO lapse-rate crossing (`-dT/dz <= 2e-3 K m-1`) inside
    /// `[p_min_pa, p_max_pa]` or once `p < p_min_pa`; returns `Ok(true)` when all columns complete.
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.update_chunk_erased(
            k_start,
            k_stop,
            WeatherSlice::from_slice(t_chunk),
            n_outer,
            n_inner,
        )
    }

    fn update_chunk_erased(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: WeatherSlice<'_>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol || t_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
                actual: t_chunk.len().to_string(),
            });
        }
        let ncol = self.ncol;
        let p_min_pa = self.p_min_pa;
        let p_max_pa = self.p_max_pa;
        let lapse_rate = self.lapse_rate;
        let g_over_rd = self.constants.g / self.constants.rd;
        let Self {
            ak,
            bk,
            ps,
            seam,
            trop_p,
            trop_t,
            trop_level,
            ..
        } = self;
        let sm = seam.split_mut();
        let prev_p = &mut sm.coord_seam[..ncol];
        let prev_t = &mut sm.field_seams[..ncol];
        let ctx = TropopauseStepCtx {
            p_min_pa,
            p_max_pa,
            lapse_rate,
            g_over_rd,
        };

        let newly_done = TropopauseTile {
            prev_p,
            prev_t,
            trop_p,
            trop_t,
            trop_level,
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
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = k_start + lk;
                        let pf = 0.5
                            * (ak[k_glob]
                                + bk[k_glob] * ps_j
                                + ak[k_glob + 1]
                                + bk[k_glob + 1] * ps_j);
                        let tk = t_chunk.get_f64(off + lk);
                        if tile.step_col(lj, &ctx, k_glob, pf, tk) {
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
                let mut t_scratch = RowScratch::for_slice(t_chunk, tile_cols);
                let mut tile_done = 0usize;
                for lk in (0..chunk_levels).rev() {
                    if active_cols == 0 {
                        break;
                    }
                    let k_glob = k_start + lk;
                    let a0 = ak[k_glob];
                    let b0 = bk[k_glob];
                    let a1 = ak[k_glob + 1];
                    let b1 = bk[k_glob + 1];
                    let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                    let t_row = read_tile_row_f64(t_chunk, row_off, tile_cols, &mut t_scratch);
                    for lj in 0..tile_cols {
                        if tile.done[lj] != 0 {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let pf = 0.5 * (a0 + b0 * ps_j + a1 + b1 * ps_j);
                        if tile.step_col(lj, &ctx, k_glob, pf, t_row[lj]) {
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

define_weather_tile!(TropopauseTile, {
    prev_p: f64,
    prev_t: f64,
    trop_p: f64,
    trop_t: f64,
    trop_level: usize,
    done: u8,
});

struct TropopauseStepCtx {
    p_min_pa: f64,
    p_max_pa: f64,
    lapse_rate: f64,
    g_over_rd: f64,
}

impl TropopauseTile<'_> {
    #[inline(never)]
    fn step_col(
        &mut self,
        lj: usize,
        ctx: &TropopauseStepCtx,
        k_glob: usize,
        pf: f64,
        tk: f64,
    ) -> bool {
        if self.prev_p[lj].is_finite()
            && self.prev_t[lj].is_finite()
            && tk.is_finite()
            && pf <= ctx.p_max_pa
            && pf >= ctx.p_min_pa
        {
            // WMO lapse rate: -dT/dz = (g / R_d) * (p / T) * (dT / dp) <= 2e-3 K m-1
            let dp = self.prev_p[lj] - pf;
            if dp > 0.0 {
                let dtdz = -ctx.g_over_rd
                    * (0.5 * (self.prev_p[lj] + pf) / (0.5 * (self.prev_t[lj] + tk)))
                    * ((self.prev_t[lj] - tk) / dp);
                if dtdz <= ctx.lapse_rate && self.trop_level[lj] == usize::MAX {
                    self.trop_p[lj] = pf;
                    self.trop_t[lj] = tk;
                    self.trop_level[lj] = k_glob;
                    self.done[lj] = 1;
                    return true;
                }
            }
        }
        if pf < ctx.p_min_pa {
            self.done[lj] = 1;
            return true;
        }
        self.prev_p[lj] = pf;
        self.prev_t[lj] = tk;
        false
    }
}

impl StreamingTropopauseAccumulator {
    fn build_tropopause_result(
        &self,
        pressure: Vec<f64>,
        temperature: Vec<f64>,
    ) -> TropopauseResult<f64> {
        let level: Vec<i32> = if should_parallelize(self.ncol) {
            self.trop_level
                .par_iter()
                .map(|&lvl| if lvl == usize::MAX { -1 } else { lvl as i32 })
                .collect()
        } else {
            self.trop_level
                .iter()
                .map(|&lvl| if lvl == usize::MAX { -1 } else { lvl as i32 })
                .collect()
        };
        TropopauseResult {
            level_index: level,
            pressure,
            temperature,
            geopotential: None,
        }
    }
}

impl StreamingAccumulator for StreamingTropopauseAccumulator {
    type Output = TropopauseResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.ncol * 2) as u64) * 8
            + (self.trop_level.len() * std::mem::size_of::<usize>()) as u64
            + self.seam.memory_bytes();
        let per_level_input_bytes = (self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 8;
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
        reset_vec_with(&mut self.trop_p, self.ncol, f64::NAN);
        reset_vec_with(&mut self.trop_t, self.ncol, f64::NAN);
        reset_vec_with(&mut self.trop_level, self.ncol, usize::MAX);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        Ok(self.build_tropopause_result(self.trop_p.clone(), self.trop_t.clone()))
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let pressure = take_or_clone_vec(&mut self.trop_p, consume);
        let temperature = take_or_clone_vec(&mut self.trop_t, consume);
        let out = self.build_tropopause_result(pressure, temperature);
        if consume {
            drop(std::mem::take(&mut self.trop_level));
            self.consumed = true;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weather::{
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

    fn u_slice_level_major(
        arr: &[f64],
        ncol: usize,
        nlev: usize,
        ks: usize,
        ke: usize,
    ) -> Vec<f64> {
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
}

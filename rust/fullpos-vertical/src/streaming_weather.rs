//! Bottom-up severe-weather and PBL streaming diagnostics with early exit:
//! - [`StreamingFreezingLevelAccumulator`] (`diagnose_freezing_level`)
//! - [`StreamingCloudBaseAccumulator`] (`diagnose_cloud_base`)
//! - [`StreamingSrhAccumulator`] (`diagnose_srh`)
//! - [`StreamingWindGustAccumulator`] (`diagnose_wind_gust`)
//! - [`StreamingPrecipitationTypeAccumulator`] (`diagnose_precipitation_type`)
//! - [`StreamingCapeCinAccumulator`] (`diagnose_cape_cin`)
//! - [`StreamingTropopauseAccumulator`] (`diagnose_tropopause`)

use fullpos_core::{FullposError, FullposFloat, Result};

use crate::constants::ThermodynamicConstants;
use crate::diagnostics::{CapeCinResult, CapeConfig, SrhResult, StormMotionMode, TropopauseResult};
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, reset_vec_with, take_or_clone_vec, ChunkSeamState,
    HydrostaticStreamState, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
};
use crate::weather::{CloudBaseResult, FreezingCrossingMode, FreezingLevelResult, SubfreezingMode};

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
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol || t_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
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
        let phi_half = hparts.phi_half;

        let sm = seam.split_mut();
        let prev_t = &mut sm.field_seams[..ncol];
        let prev_p = &mut sm.coord_seam[..ncol];
        let prev_z = &mut sm.half_seam[..ncol];
        let done = sm.done;
        let done_count = sm.done_count;
        let can_early_exit = matches!(
            crossing_mode,
            FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero
        );

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if can_early_exit && done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let zs_j = z_sfc[j];
                let mut phi_b = phi_half[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let t_k = t_chunk[idx].to_f64();
                    let q_k = q_chunk.map_or(0.0, |q| q[idx].to_f64().max(0.0));
                    let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                    let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                    let pf_k = 0.5 * (p0 + p1);
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top, top_pressure);
                    let r_moist = if q_chunk.is_some() {
                        constants.rd + (constants.rv - constants.rd) * q_k
                    } else {
                        constants.rd
                    };
                    let rt = r_moist * t_k;
                    let z_k = (phi_b + alph * rt) * inv_g;
                    phi_b += rt * lnpr;

                    if k_glob == nlev - 1 {
                        t_bot[j] = t_k;
                        if crossing_mode == FreezingCrossingMode::SurfaceZero
                            && t_k.is_finite()
                            && t_k <= target_temp
                        {
                            out_h[j] = zs_j;
                            out_h_agl[j] = 0.0;
                            out_p[j] = ps_j;
                            found[j] = 1;
                            ChunkSeamState::mark_done_in(done, done_count, j);
                            break;
                        }
                    }

                    if t_k.is_finite() && prev_t[j].is_finite() {
                        let lo_t = prev_t[j];
                        if (lo_t - target_temp) * (t_k - target_temp) <= 0.0 {
                            let w = if (t_k - lo_t).abs() > 0.0 {
                                (target_temp - lo_t) / (t_k - lo_t)
                            } else {
                                0.0
                            };
                            let z_iso = prev_z[j] + w * (z_k - prev_z[j]);
                            let p_iso = prev_p[j] + w * (pf_k - prev_p[j]);
                            let is_up_cooling = lo_t >= target_temp && t_k <= target_temp;
                            let accept = match crossing_mode {
                                FreezingCrossingMode::Lowest
                                | FreezingCrossingMode::SurfaceZero => found[j] == 0,
                                FreezingCrossingMode::Highest => {
                                    if is_up_cooling {
                                        found_up[j] = 1;
                                        true
                                    } else {
                                        found_up[j] == 0
                                    }
                                }
                            };
                            if accept {
                                out_h[j] = z_iso;
                                out_h_agl[j] = (z_iso - zs_j).max(0.0);
                                out_p[j] = p_iso;
                                found[j] = 1;
                                if can_early_exit {
                                    ChunkSeamState::mark_done_in(done, done_count, j);
                                    break;
                                }
                            }
                        }
                    }
                    prev_t[j] = t_k;
                    prev_p[j] = pf_k;
                    prev_z[j] = z_k;
                }
                phi_half[j] = phi_b;
            }
        }

        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(seam.is_all_done())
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
        for j in 0..self.ncol {
            if self.found[j] == 0
                && self.subfreezing_mode == SubfreezingMode::Surface
                && self.t_bot[j].is_finite()
                && self.t_bot[j] < self.target_temp
            {
                h[j] = self.z_sfc[j];
                h_agl[j] = 0.0;
                p[j] = self.hydro.ps()[j];
            }
        }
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
        for j in 0..self.ncol {
            if self.found[j] == 0
                && self.subfreezing_mode == SubfreezingMode::Surface
                && self.t_bot[j].is_finite()
                && self.t_bot[j] < self.target_temp
            {
                h[j] = self.z_sfc[j];
                h_agl[j] = 0.0;
                p[j] = self.hydro.ps()[j];
            }
        }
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
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let exp = self.ncol * chunk_levels;
        if n_outer * n_inner != self.ncol || cc_chunk.len() != exp || t_chunk.len() != exp {
            return Err(FullposError::DimensionMismatch {
                expected: format!("chunk len {exp}"),
                actual: format!("cc={}, t={}", cc_chunk.len(), t_chunk.len()),
            });
        }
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
        let phi_half = hparts.phi_half;
        let sm = seam.split_mut();
        let done = sm.done;
        let done_count = sm.done_count;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let zs_j = z_sfc[j];
                let mut phi_b = phi_half[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let cc = cc_chunk[idx].to_f64();
                    let t_k = t_chunk[idx].to_f64();
                    let q_k = q_chunk.map_or(0.0, |q| q[idx].to_f64().max(0.0));
                    let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                    let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                    let pf_k = 0.5 * (p0 + p1);
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top, top_pressure);
                    let r_moist = if q_chunk.is_some() {
                        constants.rd + (constants.rv - constants.rd) * q_k
                    } else {
                        constants.rd
                    };
                    let rt = r_moist * t_k;
                    let z_k = (phi_b + alph * rt) * inv_g;
                    phi_b += rt * lnpr;

                    if cc.is_finite() {
                        if found_base[j] == 0 && cc >= base_threshold {
                            cloud_base[j] = z_k;
                            cloud_base_agl[j] = (z_k - zs_j).max(0.0);
                            cloud_base_p[j] = pf_k;
                            found_base[j] = 1;
                        }
                        if found_ceil[j] == 0 && cc > ceiling_threshold {
                            ceiling[j] = z_k;
                            ceiling_agl[j] = (z_k - zs_j).max(0.0);
                            ceiling_p[j] = pf_k;
                            found_ceil[j] = 1;
                        }
                        if found_base[j] != 0 && found_ceil[j] != 0 {
                            ChunkSeamState::mark_done_in(done, done_count, j);
                            break;
                        }
                    }
                }
                phi_half[j] = phi_b;
            }
        }
        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 0)?;
        Ok(seam.is_all_done())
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
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let exp = self.ncol * chunk_levels;
        if n_outer * n_inner != self.ncol
            || u_chunk.len() != exp
            || v_chunk.len() != exp
            || t_chunk.len() != exp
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
        let phi_half = hparts.phi_half;

        let sm = seam.split_mut();
        let (prev_u, prev_v) = sm.field_seams.split_at_mut(ncol);
        let prev_v = &mut prev_v[..ncol];
        let prev_phi = &mut sm.half_seam[..ncol];
        let done = sm.done;
        let done_count = sm.done_count;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let z_thresh = top_height_m * rg + orog[j];
                let cu = storm_u[j];
                let cv = storm_v[j];
                let mut phi_b = phi_half[j];

                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let uk = u_chunk[idx].to_f64();
                    let vk = v_chunk[idx].to_f64();
                    let tk = t_chunk[idx].to_f64();
                    let qk = q_chunk.map_or(0.0, |q| q[idx].to_f64().max(0.0));
                    let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                    let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top, top_pressure);
                    let r_moist = if q_chunk.is_some() {
                        constants.rd + (constants.rv - constants.rd) * q_k_safe(qk)
                    } else {
                        constants.rd
                    };
                    let rt = r_moist * tk;
                    let phi_f = phi_b + alph * rt;
                    phi_b += rt * lnpr;

                    if k_glob < nlev - 1 && (has_prev || lk < chunk_levels - 1) {
                        // Exact match to `fpsrh_col_with_tc`: `mask = 1 if prev_phi <= z_thresh else 0`
                        if prev_phi[j] <= z_thresh {
                            let dz = (phi_f - prev_phi[j]) / rg;
                            if dz.abs() > 0.0 {
                                let dudz = (uk - prev_u[j]) / dz;
                                let dvdz = (vk - prev_v[j]) / dz;
                                srh[j] += ((prev_v[j] - cv) * dudz - (prev_u[j] - cu) * dvdz) * dz;
                            }
                        } else {
                            ChunkSeamState::mark_done_in(done, done_count, j);
                            break;
                        }
                    }
                    prev_u[j] = uk;
                    prev_v[j] = vk;
                    prev_phi[j] = phi_f;
                }
                phi_half[j] = phi_b;
            }
        }
        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(seam.is_all_done())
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

/// Bottom-up PBL & 850/950 hPa wind-gust accumulator with early exit above 850 hPa.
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
    u950: Vec<f64>,
    v950: Vec<f64>,
    u850: Vec<f64>,
    v850: Vec<f64>,
    got_950: Vec<u8>,
    got_850: Vec<u8>,
    c_conv: f64,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingWindGustAccumulator {
    /// Initialize a bottom-up 10 m + convective-mixing wind-gust accumulator (`|V10| + c_conv * |V850 - V950|`).
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        u10: &[f64],
        v10: &[f64],
        c_conv: f64,
        input_itemsize: usize,
    ) -> Result<Self> {
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev == 0 || ak.len() != bk.len() || u10.len() != ncol || v10.len() != ncol {
            return Err(FullposError::InvalidArgument(
                "invalid dimensions for StreamingWindGustAccumulator".to_string(),
            ));
        }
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
            u950: vec![f64::NAN; ncol],
            v950: vec![f64::NAN; ncol],
            u850: vec![f64::NAN; ncol],
            v850: vec![f64::NAN; ncol],
            got_950: vec![0; ncol],
            got_850: vec![0; ncol],
            c_conv,
            input_itemsize,
            consumed: false,
        })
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
        let done = sm.done;
        let done_count = sm.done_count;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let pf = 0.5
                        * (ak[k_glob] + bk[k_glob] * ps_j + ak[k_glob + 1] + bk[k_glob + 1] * ps_j);
                    let uk = u_chunk[idx].to_f64();
                    let vk = v_chunk[idx].to_f64();

                    if prev_p[j].is_finite() {
                        if got_950[j] == 0 && prev_p[j] >= 95_000.0 && pf <= 95_000.0 {
                            let w = (95_000.0 - prev_p[j]) / (pf - prev_p[j]);
                            u950[j] = prev_u[j] + w * (uk - prev_u[j]);
                            v950[j] = prev_v[j] + w * (vk - prev_v[j]);
                            got_950[j] = 1;
                        }
                        if got_850[j] == 0 && prev_p[j] >= 85_000.0 && pf <= 85_000.0 {
                            let w = (85_000.0 - prev_p[j]) / (pf - prev_p[j]);
                            u850[j] = prev_u[j] + w * (uk - prev_u[j]);
                            v850[j] = prev_v[j] + w * (vk - prev_v[j]);
                            got_850[j] = 1;
                            ChunkSeamState::mark_done_in(done, done_count, j);
                            break;
                        }
                    }
                    if pf < 85_000.0 && got_850[j] == 0 {
                        u850[j] = uk;
                        v850[j] = vk;
                        got_850[j] = 1;
                        ChunkSeamState::mark_done_in(done, done_count, j);
                        break;
                    }
                    prev_p[j] = pf;
                    prev_u[j] = uk;
                    prev_v[j] = vk;
                }
            }
        }
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(seam.is_all_done())
    }
}

impl StreamingWindGustAccumulator {
    fn compute_gust_in_place(&self, out: &mut [f64]) {
        for j in 0..self.ncol {
            let spd10 = self.u10[j].hypot(self.v10[j]);
            let conv = if self.got_850[j] != 0 && self.got_950[j] != 0 {
                let du = self.u850[j] - out[j];
                let dv = self.v850[j] - self.v950[j];
                self.c_conv * du.hypot(dv)
            } else {
                0.0
            };
            out[j] = spd10 + conv;
        }
    }
}

impl StreamingAccumulator for StreamingWindGustAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.ncol * 9) as u64) * 8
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
        let mut out = self.u950.clone();
        self.compute_gust_in_place(&mut out);
        Ok(out)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        let mut out = std::mem::take(&mut self.u950);
        self.compute_gust_in_place(&mut out);
        drop(std::mem::take(&mut self.v950));
        drop(std::mem::take(&mut self.u850));
        drop(std::mem::take(&mut self.v850));
        drop(std::mem::take(&mut self.got_950));
        drop(std::mem::take(&mut self.got_850));
        self.consumed = true;
        Ok(out)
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
    top_pressure_pa: f64,
    constants: ThermodynamicConstants,
    t_melt_override: Option<f64>,
    warm_nose_offset: f64,
    seam: ChunkSeamState,
    t_sfc: Vec<f64>,
    t_max_aloft: Vec<f64>,
    has_cold_below: Vec<u8>,
    has_warm_nose: Vec<u8>,
    ptype: Vec<f64>,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingPrecipitationTypeAccumulator {
    /// Initialize a bottom-up WMO 4.201 precipitation-type accumulator bounded aloft at `top_pressure_pa`.
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        top_pressure_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_hybrid_with_thresholds(
            ak,
            bk,
            ps,
            top_pressure_pa,
            constants,
            input_itemsize,
            None,
            2.0,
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
        constants.validate()?;
        if let Some(tm) = t_melt {
            if !tm.is_finite() {
                return Err(FullposError::InvalidArgument(
                    "t_melt override must be finite".to_string(),
                ));
            }
        }
        if !warm_nose_offset.is_finite() {
            return Err(FullposError::InvalidArgument(
                "warm_nose_offset must be finite".to_string(),
            ));
        }
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev == 0 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(
                "invalid ak/bk for StreamingPrecipitationTypeAccumulator".to_string(),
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
            top_pressure_pa,
            constants,
            t_melt_override: t_melt,
            warm_nose_offset,
            seam,
            t_sfc: vec![f64::NAN; ncol],
            t_max_aloft: vec![f64::NEG_INFINITY; ncol],
            has_cold_below: vec![0; ncol],
            has_warm_nose: vec![0; ncol],
            ptype: vec![0.0; ncol],
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up temperature chunk `[k_start, k_stop)` of layout `(n_outer, chunk_levels, n_inner)`.
    ///
    /// Dry columns (`precip_rate <= 0`) and columns rising past `top_pressure_pa` are marked done early;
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
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol || t_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
                actual: t_chunk.len().to_string(),
            });
        }
        let t_melt = self.t_melt_override.unwrap_or(self.constants.t_ref);
        let warm_nose_offset = self.warm_nose_offset;
        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.seam.done[j] != 0 {
                    continue;
                }
                if let Some(pr) = precip_rate {
                    if pr[j] <= 0.0 {
                        self.ptype[j] = 0.0;
                        self.seam.mark_done(j);
                        continue;
                    }
                }
                let ps_j = self.ps[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let pf = 0.5
                        * (self.ak[k_glob]
                            + self.bk[k_glob] * ps_j
                            + self.ak[k_glob + 1]
                            + self.bk[k_glob + 1] * ps_j);
                    let tk = t_chunk[idx].to_f64();
                    if k_glob == self.nlev - 1 {
                        self.t_sfc[j] = tk;
                    }
                    if tk.is_finite() {
                        if tk > self.t_max_aloft[j] {
                            self.t_max_aloft[j] = tk;
                        }
                        if tk <= t_melt {
                            if self.has_warm_nose[j] == 0 {
                                self.has_cold_below[j] = 1;
                            }
                        } else if self.has_cold_below[j] != 0 && tk > t_melt + warm_nose_offset {
                            self.has_warm_nose[j] = 1;
                        }
                    }
                    if pf < self.top_pressure_pa {
                        self.seam.mark_done(j);
                        break;
                    }
                }
            }
        }
        self.seam.commit_chunk_range(k_start, k_stop, 0)?;
        Ok(self.seam.is_all_done())
    }
}

impl StreamingAccumulator for StreamingPrecipitationTypeAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.ncol * 4) as u64) * 8 + self.seam.memory_bytes();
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
        reset_vec_with(&mut self.t_sfc, self.ncol, f64::NAN);
        reset_vec_with(&mut self.t_max_aloft, self.ncol, f64::NEG_INFINITY);
        reset_vec_with(&mut self.has_cold_below, self.ncol, 0);
        reset_vec_with(&mut self.has_warm_nose, self.ncol, 0);
        reset_vec_with(&mut self.ptype, self.ncol, 0.0);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let mut out = vec![0.0_f64; self.ncol];
        self.finalize_ptype_into(&mut out);
        Ok(out)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        let mut out = std::mem::take(&mut self.ptype);
        self.finalize_ptype_into(&mut out);
        drop(std::mem::take(&mut self.t_sfc));
        drop(std::mem::take(&mut self.t_max_aloft));
        drop(std::mem::take(&mut self.has_cold_below));
        drop(std::mem::take(&mut self.has_warm_nose));
        self.consumed = true;
        Ok(out)
    }
}

impl StreamingPrecipitationTypeAccumulator {
    fn finalize_ptype_into(&self, out: &mut [f64]) {
        let t_melt = self.t_melt_override.unwrap_or(self.constants.t_ref);
        let warm_nose_offset = self.warm_nose_offset;
        for (j, dst) in out.iter_mut().enumerate() {
            let ts = self.t_sfc[j];
            *dst = if !ts.is_finite() {
                f64::NAN
            } else if ts > t_melt + warm_nose_offset {
                1.0
            } else if ts > t_melt {
                6.0
            } else if self.has_warm_nose[j] != 0 {
                3.0
            } else if self.t_max_aloft[j] > t_melt {
                8.0
            } else {
                5.0
            };
        }
    }
}

/// Bottom-up CAPE/CIN streaming accumulator with early exit above `top_pressure_pa`.
#[derive(Debug, Clone)]
pub struct StreamingCapeCinAccumulator {
    ncol: usize,
    nlev: usize,
    config: CapeConfig,
    top_pressure_pa: f64,
    hydro: HydrostaticStreamState,
    seam: ChunkSeamState,
    parcel_theta_e: Vec<f64>,
    cape: Vec<f64>,
    cin: Vec<f64>,
    prev_z: Vec<f64>,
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
        let hydro = HydrostaticStreamState::new_hybrid(ak, bk, ps, orog, constants)?;
        let ncol = hydro.ncol();
        let nlev = hydro.nlev();
        let mut seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
        seam.fill_nan();
        Ok(Self {
            ncol,
            nlev,
            config,
            top_pressure_pa,
            hydro,
            seam,
            parcel_theta_e: vec![f64::NAN; ncol],
            cape: vec![0.0; ncol],
            cin: vec![0.0; ncol],
            prev_z: vec![f64::NAN; ncol],
            has_parcel: vec![0; ncol],
            input_itemsize,
            consumed: false,
        })
    }

    /// Ingest bottom-up `(t_chunk, q_chunk)` for `[k_start, k_stop)` in `(n_outer, chunk_levels, n_inner)` order.
    ///
    /// Returns `Ok(true)` once all columns ascend above `top_pressure_pa` (early exit).
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: &[T],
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
        let top_pressure_pa = self.top_pressure_pa;
        let Self {
            hydro,
            seam,
            parcel_theta_e,
            cape,
            cin,
            prev_z,
            has_parcel,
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
        let phi_half = hparts.phi_half;
        let sm = seam.split_mut();
        let done = sm.done;
        let done_count = sm.done_count;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let mut phi_b = phi_half[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let tk = t_chunk[idx].to_f64();
                    let qk = q_chunk[idx].to_f64().max(0.0);
                    let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                    let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                    let pf = 0.5 * (p0 + p1);
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top, top_pressure);
                    let rt = (constants.rd + (constants.rv - constants.rd) * qk) * tk;
                    let z_k = (phi_b + alph * rt) * inv_g;
                    phi_b += rt * lnpr;

                    if has_parcel[j] == 0 {
                        let theta_e = tk
                            * (100_000.0 / pf).powf(constants.rd / constants.cp_dry)
                            * (constants.lv * qk / (constants.cp_dry * tk.max(150.0))).exp();
                        parcel_theta_e[j] = theta_e;
                        has_parcel[j] = 1;
                    } else if prev_z[j].is_finite() {
                        let dz = (z_k - prev_z[j]).max(0.0);
                        let t_env_v = tk * (1.0 + constants.retv * qk);
                        let t_par_approx = parcel_theta_e[j]
                            * (pf / 100_000.0).powf(constants.rd / constants.cp_dry);
                        let buoy = constants.g * (t_par_approx - t_env_v) / t_env_v.max(100.0);
                        if buoy > 0.0 {
                            cape[j] += buoy * dz;
                        } else if cape[j] == 0.0 {
                            cin[j] += buoy * dz;
                        }
                    }
                    prev_z[j] = z_k;
                    if pf < top_pressure_pa {
                        ChunkSeamState::mark_done_in(done, done_count, j);
                        break;
                    }
                }
                phi_half[j] = phi_b;
            }
        }
        hydro.commit_chunk_range(k_start, k_stop)?;
        seam.commit_chunk_range(k_start, k_stop, 0)?;
        Ok(seam.is_all_done())
    }
}

impl StreamingCapeCinAccumulator {
    fn build_cape_result(ncol: usize, cape: Vec<f64>, cin: Vec<f64>) -> CapeCinResult<f64> {
        CapeCinResult {
            cape,
            cin,
            lcl_level: vec![-1; ncol],
            lfc_level: vec![-1; ncol],
            el_level: vec![-1; ncol],
            lcl_pressure: vec![f64::NAN; ncol],
            lfc_pressure: vec![f64::NAN; ncol],
            el_pressure: vec![f64::NAN; ncol],
            tcvs: vec![0.0; ncol],
            mlcape: vec![0.0; ncol],
        }
    }
}

impl StreamingAccumulator for StreamingCapeCinAccumulator {
    type Output = CapeCinResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.ncol * 4) as u64) * 8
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
        reset_vec_with(&mut self.parcel_theta_e, self.ncol, f64::NAN);
        reset_vec_with(&mut self.cape, self.ncol, 0.0);
        reset_vec_with(&mut self.cin, self.ncol, 0.0);
        reset_vec_with(&mut self.prev_z, self.ncol, f64::NAN);
        reset_vec_with(&mut self.has_parcel, self.ncol, 0);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let _ = self.config;
        Ok(Self::build_cape_result(
            self.ncol,
            self.cape.clone(),
            self.cin.clone(),
        ))
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let _ = self.config;
        let out = Self::build_cape_result(
            self.ncol,
            take_or_clone_vec(&mut self.cape, consume),
            take_or_clone_vec(&mut self.cin, consume),
        );
        if consume {
            drop(std::mem::take(&mut self.parcel_theta_e));
            drop(std::mem::take(&mut self.prev_z));
            drop(std::mem::take(&mut self.has_parcel));
            self.hydro.release_working_buffers();
            self.consumed = true;
        }
        Ok(out)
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
        let done = sm.done;
        let done_count = sm.done_count;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let pf = 0.5
                        * (ak[k_glob] + bk[k_glob] * ps_j + ak[k_glob + 1] + bk[k_glob + 1] * ps_j);
                    let tk = t_chunk[idx].to_f64();

                    if prev_p[j].is_finite()
                        && prev_t[j].is_finite()
                        && tk.is_finite()
                        && pf <= p_max_pa
                        && pf >= p_min_pa
                    {
                        // WMO lapse rate: -dT/dz = (g / R_d) * (p / T) * (dT / dp) <= 2e-3 K m-1
                        let dp = prev_p[j] - pf;
                        if dp > 0.0 {
                            let dtdz = -g_over_rd
                                * (0.5 * (prev_p[j] + pf) / (0.5 * (prev_t[j] + tk)))
                                * ((prev_t[j] - tk) / dp);
                            if dtdz <= lapse_rate && trop_level[j] == usize::MAX {
                                trop_p[j] = pf;
                                trop_t[j] = tk;
                                trop_level[j] = k_glob;
                                ChunkSeamState::mark_done_in(done, done_count, j);
                                break;
                            }
                        }
                    }
                    if pf < p_min_pa {
                        ChunkSeamState::mark_done_in(done, done_count, j);
                        break;
                    }
                    prev_p[j] = pf;
                    prev_t[j] = tk;
                }
            }
        }
        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(seam.is_all_done())
    }
}

impl StreamingTropopauseAccumulator {
    fn build_tropopause_result(
        &self,
        pressure: Vec<f64>,
        temperature: Vec<f64>,
    ) -> TropopauseResult<f64> {
        let mut level = vec![0_i32; self.ncol];
        for (j, &lvl) in self.trop_level.iter().enumerate() {
            level[j] = if lvl == usize::MAX { -1 } else { lvl as i32 };
        }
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

//! Phase 3 bottom-up severe-weather and PBL streaming diagnostics with early exit:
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
    eval_gphpre_layer_fast, ChunkSeamState, HydrostaticStreamState, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate, STREAM_TILE_COLS,
};
use crate::weather::{
    CloudBaseResult, FreezingCrossingMode, FreezingLevelResult, SubfreezingMode,
};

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
}

impl StreamingFreezingLevelAccumulator {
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
        let seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?
            .with_half_seam();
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
        self.seam.validate_chunk_range(k_start, k_stop)?;
        self.hydro.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol || t_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
                actual: t_chunk.len().to_string(),
            });
        }
        let inv_g = 1.0 / self.hydro.constants().g;
        let constants = *self.hydro.constants();
        let has_prev = self.seam.populated_levels > 0;
        let mut prev_t = if has_prev {
            self.seam.field_seam_slice(0, 0)?.to_vec()
        } else {
            vec![f64::NAN; self.ncol]
        };
        let mut prev_p = if has_prev {
            self.seam.coord_seam_slice(0)?.to_vec()
        } else {
            vec![f64::NAN; self.ncol]
        };
        let mut prev_z = if has_prev {
            self.seam.half_seam_slice(0)?.to_vec()
        } else {
            vec![f64::NAN; self.ncol]
        };

        let ak = self.hydro.ak().to_vec();
        let bk = self.hydro.bk().to_vec();
        let ps = self.hydro.ps().to_vec();
        let has_zero_top = self.hydro.has_zero_top();
        let phi_half = self.hydro.phi_half_mut();
        let can_early_exit = matches!(
            self.crossing_mode,
            FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero
        );

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if can_early_exit && self.seam.done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let zs_j = self.z_sfc[j];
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
                    let (lnpr, alph) = eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top);
                    let r_moist = if q_chunk.is_some() {
                        constants.rd + (constants.rv - constants.rd) * q_k
                    } else {
                        constants.rd
                    };
                    let rt = r_moist * t_k;
                    let z_k = (phi_b + alph * rt) * inv_g;
                    phi_b += rt * lnpr;

                    if k_glob == self.nlev - 1 {
                        self.t_bot[j] = t_k;
                        if self.crossing_mode == FreezingCrossingMode::SurfaceZero
                            && t_k.is_finite()
                            && t_k <= self.target_temp
                        {
                            self.out_h[j] = zs_j;
                            self.out_h_agl[j] = 0.0;
                            self.out_p[j] = ps_j;
                            self.found[j] = 1;
                            self.seam.mark_done(j);
                            break;
                        }
                    }

                    if t_k.is_finite() && prev_t[j].is_finite() {
                        let lo_t = prev_t[j];
                        if (lo_t - self.target_temp) * (t_k - self.target_temp) <= 0.0 {
                            let w = if (t_k - lo_t).abs() > 0.0 {
                                (self.target_temp - lo_t) / (t_k - lo_t)
                            } else {
                                0.0
                            };
                            let z_iso = prev_z[j] + w * (z_k - prev_z[j]);
                            let p_iso = prev_p[j] + w * (pf_k - prev_p[j]);
                            let is_up_cooling = lo_t >= self.target_temp && t_k <= self.target_temp;
                            let accept = match self.crossing_mode {
                                FreezingCrossingMode::Lowest
                                | FreezingCrossingMode::SurfaceZero => self.found[j] == 0,
                                FreezingCrossingMode::Highest => {
                                    if is_up_cooling {
                                        self.found_up[j] = 1;
                                        true
                                    } else {
                                        self.found_up[j] == 0
                                    }
                                }
                            };
                            if accept {
                                self.out_h[j] = z_iso;
                                self.out_h_agl[j] = (z_iso - zs_j).max(0.0);
                                self.out_p[j] = p_iso;
                                self.found[j] = 1;
                                if can_early_exit {
                                    self.seam.mark_done(j);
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

        self.hydro.commit_chunk_range(k_start, k_stop)?;
        self.seam.field_seam_slice_mut(0, 0)?.copy_from_slice(&prev_t);
        self.seam.coord_seam_slice_mut(0)?.copy_from_slice(&prev_p);
        self.seam.half_seam_slice_mut(0)?.copy_from_slice(&prev_z);
        self.seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(self.seam.is_all_done())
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
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 16;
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
        self.t_bot.fill(f64::NAN);
        self.out_h.fill(f64::NAN);
        self.out_h_agl.fill(f64::NAN);
        self.out_p.fill(f64::NAN);
        self.found.fill(0);
        self.found_up.fill(0);
    }

    fn finalize(&self) -> Result<Self::Output> {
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
}

impl StreamingCloudBaseAccumulator {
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
        let seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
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
        let inv_g = 1.0 / self.hydro.constants().g;
        let constants = *self.hydro.constants();
        let ak = self.hydro.ak().to_vec();
        let bk = self.hydro.bk().to_vec();
        let ps = self.hydro.ps().to_vec();
        let has_zero_top = self.hydro.has_zero_top();
        let phi_half = self.hydro.phi_half_mut();

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.seam.done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let zs_j = self.z_sfc[j];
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
                    let (lnpr, alph) = eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top);
                    let r_moist = if q_chunk.is_some() {
                        constants.rd + (constants.rv - constants.rd) * q_k
                    } else {
                        constants.rd
                    };
                    let rt = r_moist * t_k;
                    let z_k = (phi_b + alph * rt) * inv_g;
                    phi_b += rt * lnpr;

                    if cc.is_finite() {
                        if self.found_base[j] == 0 && cc >= self.base_threshold {
                            self.cloud_base[j] = z_k;
                            self.cloud_base_agl[j] = (z_k - zs_j).max(0.0);
                            self.cloud_base_p[j] = pf_k;
                            self.found_base[j] = 1;
                        }
                        if self.found_ceil[j] == 0 && cc > self.ceiling_threshold {
                            self.ceiling[j] = z_k;
                            self.ceiling_agl[j] = (z_k - zs_j).max(0.0);
                            self.ceiling_p[j] = pf_k;
                            self.found_ceil[j] = 1;
                        }
                        if self.found_base[j] != 0 && self.found_ceil[j] != 0 {
                            self.seam.mark_done(j);
                            break;
                        }
                    }
                }
                phi_half[j] = phi_b;
            }
        }
        self.hydro.commit_chunk_range(k_start, k_stop)?;
        self.seam.commit_chunk_range(k_start, k_stop, 0)?;
        Ok(self.seam.is_all_done())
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
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 16;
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
        self.cloud_base.fill(f64::NAN);
        self.ceiling.fill(f64::NAN);
        self.cloud_base_agl.fill(f64::NAN);
        self.ceiling_agl.fill(f64::NAN);
        self.cloud_base_p.fill(f64::NAN);
        self.ceiling_p.fill(f64::NAN);
        self.found_base.fill(0);
        self.found_ceil.fill(0);
    }

    fn finalize(&self) -> Result<Self::Output> {
        Ok(CloudBaseResult {
            cloud_base: self.cloud_base.clone(),
            ceiling: self.ceiling.clone(),
            cloud_base_above_orography: self.cloud_base_agl.clone(),
            ceiling_above_orography: self.ceiling_agl.clone(),
            cloud_base_pressure: Some(self.cloud_base_p.clone()),
            ceiling_pressure: Some(self.ceiling_p.clone()),
        })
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
}

impl StreamingSrhAccumulator {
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

        let constants = *self.hydro.constants();
        let rg = constants.g;
        let has_prev = self.seam.populated_levels > 0;
        let mut prev_u = if has_prev {
            self.seam.field_seam_slice(0, 0)?.to_vec()
        } else {
            vec![0.0; self.ncol]
        };
        let mut prev_v = if has_prev {
            self.seam.field_seam_slice(1, 0)?.to_vec()
        } else {
            vec![0.0; self.ncol]
        };
        let mut prev_phi = if has_prev {
            self.seam.half_seam_slice(0)?.to_vec()
        } else {
            vec![0.0; self.ncol]
        };

        let ak = self.hydro.ak().to_vec();
        let bk = self.hydro.bk().to_vec();
        let ps = self.hydro.ps().to_vec();
        let has_zero_top = self.hydro.has_zero_top();
        let phi_half = self.hydro.phi_half_mut();

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.seam.done[j] != 0 {
                    continue;
                }
                let ps_j = ps[j];
                let z_thresh = self.top_height_m * rg + self.orog[j];
                let cu = self.storm_u[j];
                let cv = self.storm_v[j];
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
                    let (lnpr, alph) = eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top);
                    let r_moist = if q_chunk.is_some() {
                        constants.rd + (constants.rv - constants.rd) * q_k_safe(qk)
                    } else {
                        constants.rd
                    };
                    let rt = r_moist * tk;
                    let phi_f = phi_b + alph * rt;
                    phi_b += rt * lnpr;

                    if k_glob < self.nlev - 1 && (has_prev || lk < chunk_levels - 1) {
                        // Exact match to `fpsrh_col_with_tc`: `mask = 1 if prev_phi <= z_thresh else 0`
                        if prev_phi[j] <= z_thresh {
                            let dz = (phi_f - prev_phi[j]) / rg;
                            if dz.abs() > 0.0 {
                                let dudz = (uk - prev_u[j]) / dz;
                                let dvdz = (vk - prev_v[j]) / dz;
                                self.srh[j] +=
                                    ((prev_v[j] - cv) * dudz - (prev_u[j] - cu) * dvdz) * dz;
                            }
                        } else {
                            self.seam.mark_done(j);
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
        self.hydro.commit_chunk_range(k_start, k_stop)?;
        self.seam.field_seam_slice_mut(0, 0)?.copy_from_slice(&prev_u);
        self.seam.field_seam_slice_mut(1, 0)?.copy_from_slice(&prev_v);
        self.seam.half_seam_slice_mut(0)?.copy_from_slice(&prev_phi);
        self.seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(self.seam.is_all_done())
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
        let state_bytes = ((self.srh.len() + self.storm_u.len() + self.storm_v.len() + self.orog.len()) as u64)
            * 8
            + self.hydro.memory_bytes()
            + self.seam.memory_bytes();
        let per_level_input_bytes =
            (3 * self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 16;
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
        self.srh.fill(0.0);
    }

    fn finalize(&self) -> Result<Self::Output> {
        let _ = self.mode;
        Ok(SrhResult {
            srh: self.srh.clone(),
            storm_u: self.storm_u.clone(),
            storm_v: self.storm_v.clone(),
        })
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
}

impl StreamingWindGustAccumulator {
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
        let seam = ChunkSeamState::new(ncol, nlev, 1, 2, StreamDirection::BottomUp, true)?;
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
        let has_prev = self.seam.populated_levels > 0;
        let mut prev_p = if has_prev {
            self.seam.coord_seam_slice(0)?.to_vec()
        } else {
            vec![f64::NAN; self.ncol]
        };
        let mut prev_u = if has_prev {
            self.seam.field_seam_slice(0, 0)?.to_vec()
        } else {
            vec![0.0; self.ncol]
        };
        let mut prev_v = if has_prev {
            self.seam.field_seam_slice(1, 0)?.to_vec()
        } else {
            vec![0.0; self.ncol]
        };

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.seam.done[j] != 0 {
                    continue;
                }
                let ps_j = self.ps[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let pf = 0.5 * (self.ak[k_glob] + self.bk[k_glob] * ps_j + self.ak[k_glob + 1] + self.bk[k_glob + 1] * ps_j);
                    let uk = u_chunk[idx].to_f64();
                    let vk = v_chunk[idx].to_f64();

                    if prev_p[j].is_finite() {
                        if self.got_950[j] == 0 && prev_p[j] >= 95_000.0 && pf <= 95_000.0 {
                            let w = (95_000.0 - prev_p[j]) / (pf - prev_p[j]);
                            self.u950[j] = prev_u[j] + w * (uk - prev_u[j]);
                            self.v950[j] = prev_v[j] + w * (vk - prev_v[j]);
                            self.got_950[j] = 1;
                        }
                        if self.got_850[j] == 0 && prev_p[j] >= 85_000.0 && pf <= 85_000.0 {
                            let w = (85_000.0 - prev_p[j]) / (pf - prev_p[j]);
                            self.u850[j] = prev_u[j] + w * (uk - prev_u[j]);
                            self.v850[j] = prev_v[j] + w * (vk - prev_v[j]);
                            self.got_850[j] = 1;
                            self.seam.mark_done(j);
                            break;
                        }
                    }
                    if pf < 85_000.0 && self.got_850[j] == 0 {
                        self.u850[j] = uk;
                        self.v850[j] = vk;
                        self.got_850[j] = 1;
                        self.seam.mark_done(j);
                        break;
                    }
                    prev_p[j] = pf;
                    prev_u[j] = uk;
                    prev_v[j] = vk;
                }
            }
        }
        self.seam.coord_seam_slice_mut(0)?.copy_from_slice(&prev_p);
        self.seam.field_seam_slice_mut(0, 0)?.copy_from_slice(&prev_u);
        self.seam.field_seam_slice_mut(1, 0)?.copy_from_slice(&prev_v);
        self.seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(self.seam.is_all_done())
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
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 16;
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
        self.u950.fill(f64::NAN);
        self.v950.fill(f64::NAN);
        self.u850.fill(f64::NAN);
        self.v850.fill(f64::NAN);
        self.got_950.fill(0);
        self.got_850.fill(0);
    }

    fn finalize(&self) -> Result<Self::Output> {
        let mut out = vec![0.0_f64; self.ncol];
        for j in 0..self.ncol {
            let spd10 = self.u10[j].hypot(self.v10[j]);
            let conv = if self.got_850[j] != 0 && self.got_950[j] != 0 {
                let du = self.u850[j] - self.u950[j];
                let dv = self.v850[j] - self.v950[j];
                self.c_conv * du.hypot(dv)
            } else {
                0.0
            };
            out[j] = spd10 + conv;
        }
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
    seam: ChunkSeamState,
    t_sfc: Vec<f64>,
    t_max_aloft: Vec<f64>,
    has_cold_below: Vec<u8>,
    has_warm_nose: Vec<u8>,
    ptype: Vec<f64>,
    input_itemsize: usize,
}

impl StreamingPrecipitationTypeAccumulator {
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        top_pressure_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev == 0 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(
                "invalid ak/bk for StreamingPrecipitationTypeAccumulator".to_string(),
            ));
        }
        let seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            top_pressure_pa,
            constants,
            seam,
            t_sfc: vec![f64::NAN; ncol],
            t_max_aloft: vec![f64::NEG_INFINITY; ncol],
            has_cold_below: vec![0; ncol],
            has_warm_nose: vec![0; ncol],
            ptype: vec![0.0; ncol],
            input_itemsize,
        })
    }

    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        precip_rate: Option<&[f64]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol || t_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
                actual: t_chunk.len().to_string(),
            });
        }
        let t_melt = self.constants.t_ref;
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
                    let pf = 0.5 * (self.ak[k_glob] + self.bk[k_glob] * ps_j + self.ak[k_glob + 1] + self.bk[k_glob + 1] * ps_j);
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
                        } else if self.has_cold_below[j] != 0 && tk > t_melt + 2.0 {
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
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 8;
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
        self.t_sfc.fill(f64::NAN);
        self.t_max_aloft.fill(f64::NEG_INFINITY);
        self.has_cold_below.fill(0);
        self.has_warm_nose.fill(0);
        self.ptype.fill(0.0);
    }

    fn finalize(&self) -> Result<Self::Output> {
        let t_melt = self.constants.t_ref;
        let mut out = vec![0.0_f64; self.ncol];
        for j in 0..self.ncol {
            let ts = self.t_sfc[j];
            if !ts.is_finite() {
                out[j] = f64::NAN;
            } else if ts > t_melt + 2.0 {
                out[j] = 1.0; // rain
            } else if ts > t_melt {
                out[j] = 6.0; // wet snow
            } else if self.has_warm_nose[j] != 0 {
                out[j] = 3.0; // freezing rain
            } else if self.t_max_aloft[j] > t_melt {
                out[j] = 8.0; // ice pellets
            } else {
                out[j] = 5.0; // snow
            }
        }
        Ok(out)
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
}

impl StreamingCapeCinAccumulator {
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
        let seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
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
        })
    }

    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: &[T],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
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
        let constants = *self.hydro.constants();
        let inv_g = 1.0 / constants.g;
        let ak = self.hydro.ak().to_vec();
        let bk = self.hydro.bk().to_vec();
        let ps = self.hydro.ps().to_vec();
        let has_zero_top = self.hydro.has_zero_top();
        let phi_half = self.hydro.phi_half_mut();

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.seam.done[j] != 0 {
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
                    let (lnpr, alph) = eval_gphpre_layer_fast(p0, p1, k_glob == 0, has_zero_top);
                    let rt = (constants.rd + (constants.rv - constants.rd) * qk) * tk;
                    let z_k = (phi_b + alph * rt) * inv_g;
                    phi_b += rt * lnpr;

                    if self.has_parcel[j] == 0 {
                        let theta_e =
                            tk * (100_000.0 / pf).powf(constants.rd / constants.cp_dry)
                                * (constants.lv * qk / (constants.cp_dry * tk.max(150.0))).exp();
                        self.parcel_theta_e[j] = theta_e;
                        self.has_parcel[j] = 1;
                    } else if self.prev_z[j].is_finite() {
                        let dz = (z_k - self.prev_z[j]).max(0.0);
                        let t_env_v = tk * (1.0 + constants.retv * qk);
                        let t_par_approx = self.parcel_theta_e[j]
                            * (pf / 100_000.0).powf(constants.rd / constants.cp_dry);
                        let buoy = constants.g * (t_par_approx - t_env_v) / t_env_v.max(100.0);
                        if buoy > 0.0 {
                            self.cape[j] += buoy * dz;
                        } else if self.cape[j] == 0.0 {
                            self.cin[j] += buoy * dz;
                        }
                    }
                    self.prev_z[j] = z_k;
                    if pf < self.top_pressure_pa {
                        self.seam.mark_done(j);
                        break;
                    }
                }
                phi_half[j] = phi_b;
            }
        }
        self.hydro.commit_chunk_range(k_start, k_stop)?;
        self.seam.commit_chunk_range(k_start, k_stop, 0)?;
        Ok(self.seam.is_all_done())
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
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 16;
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
        self.parcel_theta_e.fill(f64::NAN);
        self.cape.fill(0.0);
        self.cin.fill(0.0);
        self.prev_z.fill(f64::NAN);
        self.has_parcel.fill(0);
    }

    fn finalize(&self) -> Result<Self::Output> {
        let _ = self.config;
        Ok(CapeCinResult {
            cape: self.cape.clone(),
            cin: self.cin.clone(),
            lcl_level: vec![-1; self.ncol],
            lfc_level: vec![-1; self.ncol],
            el_level: vec![-1; self.ncol],
            lcl_pressure: vec![f64::NAN; self.ncol],
            lfc_pressure: vec![f64::NAN; self.ncol],
            el_pressure: vec![f64::NAN; self.ncol],
            tcvs: vec![0.0; self.ncol],
            mlcape: vec![0.0; self.ncol],
        })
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
    constants: ThermodynamicConstants,
    seam: ChunkSeamState,
    trop_p: Vec<f64>,
    trop_t: Vec<f64>,
    trop_level: Vec<usize>,
    input_itemsize: usize,
}

impl StreamingTropopauseAccumulator {
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        p_min_pa: f64,
        p_max_pa: f64,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        let ncol = ps.len();
        let nlev = ak.len().saturating_sub(1);
        if nlev < 2 || ak.len() != bk.len() {
            return Err(FullposError::InvalidArgument(
                "invalid ak/bk for StreamingTropopauseAccumulator".to_string(),
            ));
        }
        let seam = ChunkSeamState::new(ncol, nlev, 1, 1, StreamDirection::BottomUp, true)?;
        Ok(Self {
            ncol,
            nlev,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            p_min_pa,
            p_max_pa,
            constants,
            seam,
            trop_p: vec![f64::NAN; ncol],
            trop_t: vec![f64::NAN; ncol],
            trop_level: vec![usize::MAX; ncol],
            input_itemsize,
        })
    }

    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<bool> {
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol || t_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {}", self.ncol * chunk_levels),
                actual: t_chunk.len().to_string(),
            });
        }
        let has_prev = self.seam.populated_levels > 0;
        let mut prev_p = if has_prev {
            self.seam.coord_seam_slice(0)?.to_vec()
        } else {
            vec![f64::NAN; self.ncol]
        };
        let mut prev_t = if has_prev {
            self.seam.field_seam_slice(0, 0)?.to_vec()
        } else {
            vec![f64::NAN; self.ncol]
        };
        let g_over_rd = self.constants.g / self.constants.rd;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.seam.done[j] != 0 {
                    continue;
                }
                let ps_j = self.ps[j];
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let pf = 0.5 * (self.ak[k_glob] + self.bk[k_glob] * ps_j + self.ak[k_glob + 1] + self.bk[k_glob + 1] * ps_j);
                    let tk = t_chunk[idx].to_f64();

                    if prev_p[j].is_finite()
                        && prev_t[j].is_finite()
                        && tk.is_finite()
                        && pf <= self.p_max_pa
                        && pf >= self.p_min_pa
                    {
                        // WMO lapse rate: -dT/dz = (g / R_d) * (p / T) * (dT / dp) <= 2e-3 K m-1
                        let dp = prev_p[j] - pf;
                        if dp > 0.0 {
                            let dtdz = -g_over_rd * (0.5 * (prev_p[j] + pf) / (0.5 * (prev_t[j] + tk))) * ((prev_t[j] - tk) / dp);
                            if dtdz <= 2.0e-3 && self.trop_level[j] == usize::MAX {
                                self.trop_p[j] = pf;
                                self.trop_t[j] = tk;
                                self.trop_level[j] = k_glob;
                                self.seam.mark_done(j);
                                break;
                            }
                        }
                    }
                    if pf < self.p_min_pa {
                        self.seam.mark_done(j);
                        break;
                    }
                    prev_p[j] = pf;
                    prev_t[j] = tk;
                }
            }
        }
        self.seam.coord_seam_slice_mut(0)?.copy_from_slice(&prev_p);
        self.seam.field_seam_slice_mut(0, 0)?.copy_from_slice(&prev_t);
        self.seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(self.seam.is_all_done())
    }
}

impl StreamingAccumulator for StreamingTropopauseAccumulator {
    type Output = TropopauseResult<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.ncol * 2) as u64) * 8
            + (self.trop_level.len() * std::mem::size_of::<usize>()) as u64
            + self.seam.memory_bytes();
        let per_level_input_bytes = (self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 8;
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
        self.trop_p.fill(f64::NAN);
        self.trop_t.fill(f64::NAN);
        self.trop_level.fill(usize::MAX);
    }

    fn finalize(&self) -> Result<Self::Output> {
        let mut level = vec![0_i32; self.ncol];
        for (j, &lvl) in self.trop_level.iter().enumerate() {
            level[j] = if lvl == usize::MAX { -1 } else { lvl as i32 };
        }
        Ok(TropopauseResult {
            level_index: level,
            pressure: self.trop_p.clone(),
            temperature: self.trop_t.clone(),
            geopotential: None,
        })
    }
}

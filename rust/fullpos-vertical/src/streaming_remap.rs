//! Cross-chunk vertical remapping, interpolation, and ocean streaming accumulators:
//! - [`StreamingConservativeRemapAccumulator`]: 1st-order & 2nd/3rd-order PPM conservative
//!   pressure-thickness remapping across chunks `[k_start, k_stop)` using `ChunkSeamState`.
//! - [`StreamingVerticalInterpAccumulator`]: OpenIFS `PPQ`, `PPT`, `PPUV`, and `PPGEOP`
//!   cross-chunk interpolation using `ChunkSeamState` + `HydrostaticStreamState`.
//! - [`StreamingOceanVerticalAccumulator`]: ocean conservative depth, linear/PCHIP depth, and
//!   isopycnal cross-chunk streaming using `ChunkSeamState`.

use fullpos_core::constants::{RDTDZ1, RHYDR0};
use fullpos_core::runtime_config::stream_tile_cols;
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::conservative_remap::{
    cw_interior_edge, cw_monotone_slope, cw_near_bottom_edge, cw_near_top_edge, fclamp_fast,
    fmax_fast, fmin_fast, ppm_cell_coeffs_flags, ppm_sub_mean, ConservativeRemapConfig,
    ConservativeRemapMethod, OutOfBoundsPolicy,
};
use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::ocean::{
    eval_hermite, ocean_potential_density_point, pchip_edge_slope, pchip_interior_slope,
    IsopycnalInversionMode, OceanDepthMethod, OceanEos, OceanExtrapolateMode,
};
use crate::pp_chain::{
    ppsta_icao_point_with_tc, ppsta_icao_zp_with_tc, ppsta_t_fast, should_parallelize,
};
use crate::stream_state::{
    ensure_not_consumed, reset_vec_with, ChunkSeamState, HydrostaticStreamState, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate,
};

trait FloatReader: Sync {
    fn fill_f64(&self, start: usize, dst: &mut [f64]);
}

impl<T: FullposFloat> FloatReader for &[T] {
    #[inline(always)]
    fn fill_f64(&self, start: usize, dst: &mut [f64]) {
        let n = dst.len();
        for (d, &s) in dst.iter_mut().zip(self[start..start + n].iter()) {
            *d = s.to_f64();
        }
    }
}

struct TileF64Buf {
    stack: [f64; 256],
    heap: Vec<f64>,
    len: usize,
}

impl TileF64Buf {
    #[inline]
    fn new(len: usize) -> Self {
        if len <= 256 {
            Self {
                stack: [0.0; 256],
                heap: Vec::new(),
                len,
            }
        } else {
            Self {
                stack: [0.0; 256],
                heap: vec![0.0; len],
                len,
            }
        }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        if self.heap.is_empty() {
            &mut self.stack[..self.len]
        } else {
            &mut self.heap[..self.len]
        }
    }
}

#[inline]
fn next_opt_chunk<'a, T>(it: &mut Option<std::slice::ChunksMut<'a, T>>) -> &'a mut [T] {
    match it {
        Some(iter) => iter.next().unwrap_or(&mut []),
        None => &mut [],
    }
}

/// Cross-chunk conservative pressure-thickness vertical remapping accumulator (`1st-order` and `PPM`).
///
/// Streams source chunks `[k_start, k_stop)` using a 4-cell [`ChunkSeamState`] window and
/// accumulates target numerator/denominator integrals in `O(ncol * nout)` memory without
/// materializing full 3D source arrays.
#[derive(Debug, Clone)]
pub struct StreamingConservativeRemapAccumulator {
    ncol: usize,
    nlev: usize,
    nout: usize,
    config: ConservativeRemapConfig,
    src_ak: Vec<f64>,
    src_bk: Vec<f64>,
    ps: Vec<f64>,
    src_p_half_1d: Vec<f64>,
    tgt_p_lo: Vec<f64>,
    tgt_p_hi: Vec<f64>,
    tgt_is_1d: bool,
    tgt_reversed: bool,
    seam: ChunkSeamState,
    /// Per-column ring of up to 5 source cells `(p_lo, p_hi, q)` for online 5-point CW84 PPM:
    /// `ring_len[j]` in `0..=5`, stored in `(ncol, 5)` slots.
    ring_p_lo: Vec<f64>,
    ring_p_hi: Vec<f64>,
    ring_q: Vec<f64>,
    ring_len: Vec<u8>,
    q_top: Vec<f64>,
    q_bot: Vec<f64>,
    p_top_col: Vec<f64>,
    p_bot_col: Vec<f64>,
    has_nan: Vec<u8>,
    num: Vec<f64>,
    den: Vec<f64>,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingConservativeRemapAccumulator {
    /// Create a hybrid-source to target-pressure [`StreamingConservativeRemapAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_to_pressures<P: FullposFloat>(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        tgt_p_half: &[P],
        tgt_is_1d: bool,
        nout: usize,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        if ak.len() != bk.len() || ak.len() < 2 {
            return Err(FullposError::InvalidArgument(
                "ak/bk must have matching lengths >= 2".to_string(),
            ));
        }
        let nlev = ak.len() - 1;
        let ncol = ps.len();
        for (j, &p) in ps.iter().enumerate() {
            if !p.is_finite() || p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "surface_pressure must be positive and finite at col {j}, got {p}"
                )));
            }
        }
        Self::new_inner(
            ncol,
            nlev,
            nout,
            ak.to_vec(),
            bk.to_vec(),
            ps.to_vec(),
            Vec::new(),
            tgt_p_half,
            tgt_is_1d,
            config,
            input_itemsize,
        )
    }

    /// Create a pressure-source to target-pressure [`StreamingConservativeRemapAccumulator`].
    pub fn new_pressures<P: FullposFloat>(
        ncol: usize,
        nlev: usize,
        src_p_half_1d: Option<&[P]>,
        tgt_p_half: &[P],
        tgt_is_1d: bool,
        nout: usize,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        let src_1d = match src_p_half_1d {
            Some(s) => {
                if s.len() != nlev + 1 {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("src_p_half_1d len {}", nlev + 1),
                        actual: s.len().to_string(),
                    });
                }
                s.iter().map(|v| v.to_f64()).collect()
            }
            None => Vec::new(),
        };
        Self::new_inner(
            ncol,
            nlev,
            nout,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            src_1d,
            tgt_p_half,
            tgt_is_1d,
            config,
            input_itemsize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner<P: FullposFloat>(
        ncol: usize,
        nlev: usize,
        nout: usize,
        src_ak: Vec<f64>,
        src_bk: Vec<f64>,
        ps: Vec<f64>,
        src_p_half_1d: Vec<f64>,
        tgt_p_half: &[P],
        tgt_is_1d: bool,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        if nlev == 0 || nout == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev and nout must be positive".to_string(),
            ));
        }
        let expected_tgt = if tgt_is_1d {
            nout + 1
        } else {
            ncol * (nout + 1)
        };
        if tgt_p_half.len() != expected_tgt {
            return Err(FullposError::DimensionMismatch {
                expected: format!("tgt_p_half len {expected_tgt}"),
                actual: tgt_p_half.len().to_string(),
            });
        }

        let tgt_cols = if tgt_is_1d { 1 } else { ncol.max(1) };
        let mut tgt_p_lo = vec![0.0_f64; tgt_cols * nout];
        let mut tgt_p_hi = vec![0.0_f64; tgt_cols * nout];
        let mut tgt_reversed = false;

        for j in 0..tgt_cols {
            if tgt_is_1d || ncol > 0 {
                let slice = &tgt_p_half[j * (nout + 1)..(j + 1) * (nout + 1)];
                let rev = slice[nout].to_f64() < slice[0].to_f64();
                if j == 0 {
                    tgt_reversed = rev;
                }
                for m in 0..nout {
                    let a = slice[m].to_f64();
                    let b = slice[m + 1].to_f64();
                    let (lo, hi) = if !rev { (a, b) } else { (b, a) };
                    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                        return Err(FullposError::InvalidArgument(format!(
                            "target half-level pressures must be finite and strictly monotonic at col {j}, level {m}"
                        )));
                    }
                    let out_m = if !rev { m } else { nout - 1 - m };
                    tgt_p_lo[j * nout + out_m] = lo;
                    tgt_p_hi[j * nout + out_m] = hi;
                }
            }
        }

        let overlap = if config.method == ConservativeRemapMethod::Ppm {
            4
        } else {
            1
        };
        let seam = ChunkSeamState::new(ncol, nlev, overlap, 1, StreamDirection::TopDown, false)?;
        let out_elems = ncol.checked_mul(nout).ok_or_else(|| {
            FullposError::InvalidArgument("StreamingConservativeRemap output overflow".to_string())
        })?;
        Ok(Self {
            ncol,
            nlev,
            nout,
            config,
            src_ak,
            src_bk,
            ps,
            src_p_half_1d,
            tgt_p_lo,
            tgt_p_hi,
            tgt_is_1d,
            tgt_reversed,
            seam,
            ring_p_lo: vec![0.0; ncol * 5],
            ring_p_hi: vec![0.0; ncol * 5],
            ring_q: vec![0.0; ncol * 5],
            ring_len: vec![0; ncol],
            q_top: vec![f64::NAN; ncol],
            q_bot: vec![f64::NAN; ncol],
            p_top_col: vec![f64::INFINITY; ncol],
            p_bot_col: vec![0.0; ncol],
            has_nan: vec![0; ncol],
            num: vec![0.0; out_elems],
            den: vec![0.0; out_elems],
            input_itemsize,
            consumed: false,
        })
    }

    #[inline]
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    #[inline]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    #[inline]
    pub fn nout(&self) -> usize {
        self.nout
    }

    /// Ingest contiguous top-down source chunk `[k_start, k_stop)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        q_chunk: &[T],
        src_p_half_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: (n_outer * n_inner).to_string(),
            });
        }
        if q_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("q_chunk len {}", self.ncol * chunk_levels),
                actual: q_chunk.len().to_string(),
            });
        }

        let is_hybrid = !self.src_ak.is_empty();
        if !is_hybrid && self.src_p_half_1d.is_empty() {
            let p_s = src_p_half_chunk.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "src_p_half_chunk is required for chunked pressure remapping".to_string(),
                )
            })?;
            let exp = if p_is_1d {
                chunk_levels + 1
            } else {
                self.ncol * (chunk_levels + 1)
            };
            if p_s.len() != exp {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("src_p_half_chunk len {exp}"),
                    actual: p_s.len().to_string(),
                });
            }
        }

        if self.ncol == 0 {
            self.seam
                .commit_chunk_range(k_start, k_stop, self.seam.overlap_levels)?;
            return Ok(());
        }

        self.update_chunk_inner(
            k_start,
            k_stop,
            &q_chunk,
            src_p_half_chunk.as_ref().map(|s| s as &dyn FloatReader),
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_inner(
        &mut self,
        k_start: usize,
        k_stop: usize,
        q_chunk: &dyn FloatReader,
        src_p_half_chunk: Option<&dyn FloatReader>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let chunk_levels = k_stop - k_start;
        let is_hybrid = !self.src_ak.is_empty();
        let tile_w = stream_tile_cols().max(1);
        let use_par = should_parallelize(self.ncol * chunk_levels);
        let p_1d_buf = if !is_hybrid && self.src_p_half_1d.is_empty() && p_is_1d {
            let p_s = src_p_half_chunk.unwrap();
            let mut v = vec![0.0_f64; chunk_levels + 1];
            p_s.fill_f64(0, &mut v);
            v
        } else {
            Vec::new()
        };
        let ctx = RemapCtx {
            nlev: self.nlev,
            nout: self.nout,
            is_ppm: self.config.method == ConservativeRemapMethod::Ppm,
            pos_def: self.config.positive_definite,
            is_hybrid,
            has_src_1d: !self.src_p_half_1d.is_empty(),
            p_is_1d,
            tgt_is_1d: self.tgt_is_1d,
            src_ak: &self.src_ak,
            src_bk: &self.src_bk,
            ps: &self.ps,
            src_p_half_1d: &self.src_p_half_1d,
            tgt_p_lo: &self.tgt_p_lo,
            tgt_p_hi: &self.tgt_p_hi,
        };

        if n_inner == 1 {
            let tiles = collect_remap_tiles_1d(
                &mut self.has_nan,
                &mut self.p_top_col,
                &mut self.q_top,
                &mut self.p_bot_col,
                &mut self.q_bot,
                &mut self.ring_len,
                &mut self.ring_p_lo,
                &mut self.ring_p_hi,
                &mut self.ring_q,
                &mut self.num,
                &mut self.den,
                self.nout,
                tile_w,
            );
            if use_par {
                tiles.into_par_iter().enumerate().for_each(|(t_idx, tile)| {
                    process_remap_tile_1d(
                        t_idx,
                        tile,
                        tile_w,
                        k_start,
                        chunk_levels,
                        q_chunk,
                        src_p_half_chunk,
                        &p_1d_buf,
                        &ctx,
                    );
                });
            } else {
                for (t_idx, tile) in tiles.into_iter().enumerate() {
                    process_remap_tile_1d(
                        t_idx,
                        tile,
                        tile_w,
                        k_start,
                        chunk_levels,
                        q_chunk,
                        src_p_half_chunk,
                        &p_1d_buf,
                        &ctx,
                    );
                }
            }
        } else {
            let tiles = collect_remap_tiles_strided(
                &mut self.has_nan,
                &mut self.p_top_col,
                &mut self.q_top,
                &mut self.p_bot_col,
                &mut self.q_bot,
                &mut self.ring_len,
                &mut self.ring_p_lo,
                &mut self.ring_p_hi,
                &mut self.ring_q,
                &mut self.num,
                &mut self.den,
                self.nout,
                n_outer,
                n_inner,
                tile_w,
            );
            if use_par {
                tiles.into_par_iter().for_each(|(o, ci_start, tile)| {
                    process_remap_tile_strided(
                        o,
                        ci_start,
                        tile,
                        k_start,
                        chunk_levels,
                        n_inner,
                        q_chunk,
                        src_p_half_chunk,
                        &p_1d_buf,
                        &ctx,
                    );
                });
            } else {
                for (o, ci_start, tile) in tiles {
                    process_remap_tile_strided(
                        o,
                        ci_start,
                        tile,
                        k_start,
                        chunk_levels,
                        n_inner,
                        q_chunk,
                        src_p_half_chunk,
                        &p_1d_buf,
                        &ctx,
                    );
                }
            }
        }

        self.seam
            .commit_chunk_range(k_start, k_stop, self.seam.overlap_levels)?;
        Ok(())
    }
}

impl StreamingAccumulator for StreamingConservativeRemapAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.num.len()
            + self.den.len()
            + self.ring_p_lo.len()
            + self.ring_p_hi.len()
            + self.ring_q.len()
            + self.q_top.len()
            + self.q_bot.len()
            + self.p_top_col.len()
            + self.p_bot_col.len()
            + self.tgt_p_lo.len()
            + self.tgt_p_hi.len()
            + self.ps.len()) as u64)
            * 8
            + self.seam.memory_bytes()
            + (self.ring_len.len() + self.has_nan.len()) as u64;
        let per_level_input_bytes = (self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (rayon::current_num_threads().max(1) as u64)
            * (fullpos_core::runtime_config::stream_tile_cols() as u64)
            * 32;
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
        let out_elems = self.ncol * self.nout;
        self.seam.reset();
        reset_vec_with(&mut self.ring_p_lo, self.ncol * 5, 0.0);
        reset_vec_with(&mut self.ring_p_hi, self.ncol * 5, 0.0);
        reset_vec_with(&mut self.ring_q, self.ncol * 5, 0.0);
        reset_vec_with(&mut self.ring_len, self.ncol, 0);
        reset_vec_with(&mut self.q_top, self.ncol, f64::NAN);
        reset_vec_with(&mut self.q_bot, self.ncol, f64::NAN);
        reset_vec_with(&mut self.p_top_col, self.ncol, f64::INFINITY);
        reset_vec_with(&mut self.p_bot_col, self.ncol, 0.0);
        reset_vec_with(&mut self.has_nan, self.ncol, 0);
        reset_vec_with(&mut self.num, out_elems, 0.0);
        reset_vec_with(&mut self.den, out_elems, 0.0);
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all vertical levels were ingested".to_string(),
            ));
        }
        let mut num = self.num.clone();
        let mut den = self.den.clone();
        self.finalize_remap_in_place(&mut num, &mut den);
        Ok(num)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all vertical levels were ingested".to_string(),
            ));
        }
        let mut num = std::mem::take(&mut self.num);
        let mut den = std::mem::take(&mut self.den);
        self.finalize_remap_in_place(&mut num, &mut den);
        drop(den);
        drop(std::mem::take(&mut self.ring_p_lo));
        drop(std::mem::take(&mut self.ring_p_hi));
        drop(std::mem::take(&mut self.ring_q));
        drop(std::mem::take(&mut self.ring_len));
        drop(std::mem::take(&mut self.q_top));
        drop(std::mem::take(&mut self.q_bot));
        drop(std::mem::take(&mut self.p_top_col));
        drop(std::mem::take(&mut self.p_bot_col));
        drop(std::mem::take(&mut self.has_nan));
        self.consumed = true;
        Ok(num)
    }
}

impl StreamingConservativeRemapAccumulator {
    fn finalize_remap_in_place(&self, num: &mut [f64], den: &mut [f64]) {
        if self.ncol == 0 || self.nout == 0 {
            return;
        }
        let tile_w = stream_tile_cols().max(1);
        let tile_out_elems = tile_w * self.nout;

        if should_parallelize(self.ncol * self.nout) {
            num.par_chunks_mut(tile_out_elems)
                .zip(den.par_chunks_mut(tile_out_elems))
                .enumerate()
                .for_each(|(t_idx, (num_tile, den_tile))| {
                    self.finalize_remap_tile(t_idx, tile_w, num_tile, den_tile);
                });
        } else {
            for (t_idx, (num_tile, den_tile)) in num
                .chunks_mut(tile_out_elems)
                .zip(den.chunks_mut(tile_out_elems))
                .enumerate()
            {
                self.finalize_remap_tile(t_idx, tile_w, num_tile, den_tile);
            }
        }
    }

    #[inline(never)]
    fn finalize_remap_tile(
        &self,
        t_idx: usize,
        tile_w: usize,
        num_tile: &mut [f64],
        den_tile: &mut [f64],
    ) {
        let nout = self.nout;
        let nlev = self.nlev;
        let is_ppm = self.config.method == ConservativeRemapMethod::Ppm;
        let pos_def = self.config.positive_definite;
        let col_start = t_idx * tile_w;
        let tile_cols = num_tile.len() / nout;
        for lj in 0..tile_cols {
            let j = col_start + lj;
            let out_base = lj * nout;
            if self.has_nan[j] != 0 {
                num_tile[out_base..out_base + nout].fill(f64::NAN);
                continue;
            }
            let tgt_off = if self.tgt_is_1d { 0 } else { j * nout };
            let t_lo = &self.tgt_p_lo[tgt_off..tgt_off + nout];
            let t_hi = &self.tgt_p_hi[tgt_off..tgt_off + nout];

            if is_ppm {
                let rbase = j * 5;
                let rlen = self.ring_len[j] as usize;
                let plo = &self.ring_p_lo[rbase..rbase + rlen];
                let phi = &self.ring_p_hi[rbase..rbase + rlen];
                let rq = &self.ring_q[rbase..rbase + rlen];
                if nlev == 1 {
                    accumulate_pwc_cell(
                        plo[0],
                        phi[0],
                        rq[0],
                        t_lo,
                        t_hi,
                        &mut num_tile[out_base..out_base + nout],
                        &mut den_tile[out_base..out_base + nout],
                    );
                } else if nlev == 2 {
                    for idx in 0..2 {
                        accumulate_pwc_cell(
                            plo[idx],
                            phi[idx],
                            rq[idx],
                            t_lo,
                            t_hi,
                            &mut num_tile[out_base..out_base + nout],
                            &mut den_tile[out_base..out_base + nout],
                        );
                    }
                } else if nlev == 3 {
                    // nlev=3: k=0 was emitted when k=2 arrived; emit k=1 and k=2
                    emit_ppm_from_window(
                        plo,
                        phi,
                        rq,
                        1,
                        false,
                        false,
                        pos_def,
                        t_lo,
                        t_hi,
                        &mut num_tile[out_base..out_base + nout],
                        &mut den_tile[out_base..out_base + nout],
                    );
                    emit_ppm_from_window(
                        plo,
                        phi,
                        rq,
                        2,
                        false,
                        true,
                        pos_def,
                        t_lo,
                        t_hi,
                        &mut num_tile[out_base..out_base + nout],
                        &mut den_tile[out_base..out_base + nout],
                    );
                } else {
                    // Flush last 2 cells: `rlen - 2` (nlev-2) and `rlen - 1` (nlev-1)
                    emit_ppm_from_window(
                        plo,
                        phi,
                        rq,
                        rlen - 2,
                        false,
                        false,
                        pos_def,
                        t_lo,
                        t_hi,
                        &mut num_tile[out_base..out_base + nout],
                        &mut den_tile[out_base..out_base + nout],
                    );
                    emit_ppm_from_window(
                        plo,
                        phi,
                        rq,
                        rlen - 1,
                        false,
                        true,
                        pos_def,
                        t_lo,
                        t_hi,
                        &mut num_tile[out_base..out_base + nout],
                        &mut den_tile[out_base..out_base + nout],
                    );
                }
            }

            let p_top = self.p_top_col[j];
            let p_bot = self.p_bot_col[j];
            let tol = 1.0e-12 * (p_bot - p_top).max(1.0);
            for m in 0..nout {
                let ta = t_lo[m];
                let tb = t_hi[m];
                let tdp = tb - ta;
                let ov_den = den_tile[out_base + m];
                let val = match self.config.out_of_bounds {
                    OutOfBoundsPolicy::Nan => {
                        if ta < p_top - tol || tb > p_bot + tol || ov_den <= 0.0 {
                            f64::NAN
                        } else {
                            num_tile[out_base + m] / ov_den
                        }
                    }
                    OutOfBoundsPolicy::Renormalize => {
                        if ov_den > 0.0 {
                            num_tile[out_base + m] / ov_den
                        } else {
                            f64::NAN
                        }
                    }
                    OutOfBoundsPolicy::Clamp => {
                        let top_part = fmax_fast(fmin_fast(tb, p_top) - ta, 0.0) * self.q_top[j];
                        let bot_part = fmax_fast(tb - fmax_fast(ta, p_bot), 0.0) * self.q_bot[j];
                        (num_tile[out_base + m] + top_part + bot_part) / tdp
                    }
                };
                num_tile[out_base + m] = if pos_def && val.is_finite() {
                    fmax_fast(val, 0.0)
                } else {
                    val
                };
            }
            if self.tgt_reversed {
                num_tile[out_base..out_base + nout].reverse();
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_remap_tile_1d(
    t_idx: usize,
    mut tile: RemapTile<'_>,
    tile_w: usize,
    k_start: usize,
    chunk_levels: usize,
    q_chunk: &dyn FloatReader,
    src_p_half_chunk: Option<&dyn FloatReader>,
    p_1d_buf: &[f64],
    ctx: &RemapCtx<'_>,
) {
    let col_start = t_idx * tile_w;
    let tile_cols = tile.has_nan.len();
    let mut q_buf = TileF64Buf::new(chunk_levels);
    let mut p_buf = TileF64Buf::new(if !ctx.is_hybrid && !ctx.has_src_1d && !ctx.p_is_1d {
        chunk_levels + 1
    } else {
        0
    });
    for lj in 0..tile_cols {
        if tile.has_nan[lj] != 0 {
            continue;
        }
        let j = col_start + lj;
        let tgt_off = if ctx.tgt_is_1d { 0 } else { j * ctx.nout };
        let t_lo = &ctx.tgt_p_lo[tgt_off..tgt_off + ctx.nout];
        let t_hi = &ctx.tgt_p_hi[tgt_off..tgt_off + ctx.nout];
        let q_col = q_buf.as_mut_slice();
        q_chunk.fill_f64(j * chunk_levels, q_col);
        let p_col = p_buf.as_mut_slice();
        if !p_col.is_empty() {
            src_p_half_chunk
                .unwrap()
                .fill_f64(j * (chunk_levels + 1), p_col);
        }
        let ps_j = if ctx.is_hybrid { ctx.ps[j] } else { 0.0 };
        for lk in 0..chunk_levels {
            if tile.has_nan[lj] != 0 {
                break;
            }
            let k_glob = k_start + lk;
            let qv = q_col[lk];
            let (a, b) = if ctx.is_hybrid {
                let p0 = ctx.src_ak[k_glob] + ctx.src_bk[k_glob] * ps_j;
                let p1 = ctx.src_ak[k_glob + 1] + ctx.src_bk[k_glob + 1] * ps_j;
                if p0 <= p1 {
                    (p0, p1)
                } else {
                    (p1, p0)
                }
            } else if ctx.has_src_1d {
                let p0 = ctx.src_p_half_1d[k_glob];
                let p1 = ctx.src_p_half_1d[k_glob + 1];
                if p0 <= p1 {
                    (p0, p1)
                } else {
                    (p1, p0)
                }
            } else {
                let (p0, p1) = if ctx.p_is_1d {
                    (p_1d_buf[lk], p_1d_buf[lk + 1])
                } else {
                    (p_col[lk], p_col[lk + 1])
                };
                if p0 <= p1 {
                    (p0, p1)
                } else {
                    (p1, p0)
                }
            };
            process_remap_cell(&mut tile, lj, k_glob, ctx, qv, a, b, t_lo, t_hi);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_remap_tile_strided(
    o: usize,
    ci_start: usize,
    mut tile: RemapTile<'_>,
    k_start: usize,
    chunk_levels: usize,
    n_inner: usize,
    q_chunk: &dyn FloatReader,
    src_p_half_chunk: Option<&dyn FloatReader>,
    p_1d_buf: &[f64],
    ctx: &RemapCtx<'_>,
) {
    let tile_cols = tile.has_nan.len();
    let row_col_start = o * n_inner + ci_start;
    let ps_tile = if ctx.is_hybrid {
        &ctx.ps[row_col_start..row_col_start + tile_cols]
    } else {
        &[]
    };
    let mut q_buf = TileF64Buf::new(tile_cols);
    let need_p_rows = !ctx.is_hybrid && !ctx.has_src_1d && !ctx.p_is_1d;
    let mut p0_buf = TileF64Buf::new(if need_p_rows { tile_cols } else { 0 });
    let mut p1_buf = TileF64Buf::new(if need_p_rows { tile_cols } else { 0 });

    for lk in 0..chunk_levels {
        let k_glob = k_start + lk;
        let q_off = (o * chunk_levels + lk) * n_inner + ci_start;
        let q_row = q_buf.as_mut_slice();
        q_chunk.fill_f64(q_off, q_row);
        let (a_1d, b_1d) = if !ctx.is_hybrid && ctx.has_src_1d {
            let p0 = ctx.src_p_half_1d[k_glob];
            let p1 = ctx.src_p_half_1d[k_glob + 1];
            if p0 <= p1 {
                (p0, p1)
            } else {
                (p1, p0)
            }
        } else if !ctx.is_hybrid && !ctx.has_src_1d && ctx.p_is_1d {
            let p0 = p_1d_buf[lk];
            let p1 = p_1d_buf[lk + 1];
            if p0 <= p1 {
                (p0, p1)
            } else {
                (p1, p0)
            }
        } else {
            (0.0, 0.0)
        };
        let p0_row = p0_buf.as_mut_slice();
        let p1_row = p1_buf.as_mut_slice();
        if need_p_rows {
            let p_s = src_p_half_chunk.unwrap();
            let p0_off = (o * (chunk_levels + 1) + lk) * n_inner + ci_start;
            let p1_off = p0_off + n_inner;
            p_s.fill_f64(p0_off, p0_row);
            p_s.fill_f64(p1_off, p1_row);
        }
        let a_k0 = if ctx.is_hybrid {
            ctx.src_ak[k_glob]
        } else {
            0.0
        };
        let b_k0 = if ctx.is_hybrid {
            ctx.src_bk[k_glob]
        } else {
            0.0
        };
        let a_k1 = if ctx.is_hybrid {
            ctx.src_ak[k_glob + 1]
        } else {
            0.0
        };
        let b_k1 = if ctx.is_hybrid {
            ctx.src_bk[k_glob + 1]
        } else {
            0.0
        };

        for lj in 0..tile_cols {
            if tile.has_nan[lj] != 0 {
                continue;
            }
            let j = row_col_start + lj;
            let tgt_off = if ctx.tgt_is_1d { 0 } else { j * ctx.nout };
            let t_lo = &ctx.tgt_p_lo[tgt_off..tgt_off + ctx.nout];
            let t_hi = &ctx.tgt_p_hi[tgt_off..tgt_off + ctx.nout];
            let qv = q_row[lj];
            let (a, b) = if ctx.is_hybrid {
                let ps_j = ps_tile[lj];
                let p0 = a_k0 + b_k0 * ps_j;
                let p1 = a_k1 + b_k1 * ps_j;
                if p0 <= p1 {
                    (p0, p1)
                } else {
                    (p1, p0)
                }
            } else if need_p_rows {
                let p0 = p0_row[lj];
                let p1 = p1_row[lj];
                if p0 <= p1 {
                    (p0, p1)
                } else {
                    (p1, p0)
                }
            } else {
                (a_1d, b_1d)
            };
            process_remap_cell(&mut tile, lj, k_glob, ctx, qv, a, b, t_lo, t_hi);
        }
    }
}

struct RemapCtx<'a> {
    nlev: usize,
    nout: usize,
    is_ppm: bool,
    pos_def: bool,
    is_hybrid: bool,
    has_src_1d: bool,
    p_is_1d: bool,
    tgt_is_1d: bool,
    src_ak: &'a [f64],
    src_bk: &'a [f64],
    ps: &'a [f64],
    src_p_half_1d: &'a [f64],
    tgt_p_lo: &'a [f64],
    tgt_p_hi: &'a [f64],
}

struct RemapTile<'a> {
    has_nan: &'a mut [u8],
    p_top_col: &'a mut [f64],
    q_top: &'a mut [f64],
    p_bot_col: &'a mut [f64],
    q_bot: &'a mut [f64],
    ring_len: &'a mut [u8],
    ring_p_lo: &'a mut [f64],
    ring_p_hi: &'a mut [f64],
    ring_q: &'a mut [f64],
    num: &'a mut [f64],
    den: &'a mut [f64],
}

#[allow(clippy::too_many_arguments)]
fn collect_remap_tiles_1d<'a>(
    has_nan: &'a mut [u8],
    p_top_col: &'a mut [f64],
    q_top: &'a mut [f64],
    p_bot_col: &'a mut [f64],
    q_bot: &'a mut [f64],
    ring_len: &'a mut [u8],
    ring_p_lo: &'a mut [f64],
    ring_p_hi: &'a mut [f64],
    ring_q: &'a mut [f64],
    num: &'a mut [f64],
    den: &'a mut [f64],
    nout: usize,
    tile_w: usize,
) -> Vec<RemapTile<'a>> {
    let mut out = Vec::with_capacity(has_nan.len().div_ceil(tile_w));
    let mut it_nan = has_nan.chunks_mut(tile_w);
    let mut it_pt = p_top_col.chunks_mut(tile_w);
    let mut it_qt = q_top.chunks_mut(tile_w);
    let mut it_pb = p_bot_col.chunks_mut(tile_w);
    let mut it_qb = q_bot.chunks_mut(tile_w);
    let mut it_rl = ring_len.chunks_mut(tile_w);
    let mut it_rlo = ring_p_lo.chunks_mut(tile_w * 5);
    let mut it_rhi = ring_p_hi.chunks_mut(tile_w * 5);
    let mut it_rq = ring_q.chunks_mut(tile_w * 5);
    let mut it_num = num.chunks_mut(tile_w * nout);
    let mut it_den = den.chunks_mut(tile_w * nout);

    while let (
        Some(hn),
        Some(pt),
        Some(qt),
        Some(pb),
        Some(qb),
        Some(rl),
        Some(rlo),
        Some(rhi),
        Some(rq),
        Some(n),
        Some(d),
    ) = (
        it_nan.next(),
        it_pt.next(),
        it_qt.next(),
        it_pb.next(),
        it_qb.next(),
        it_rl.next(),
        it_rlo.next(),
        it_rhi.next(),
        it_rq.next(),
        it_num.next(),
        it_den.next(),
    ) {
        out.push(RemapTile {
            has_nan: hn,
            p_top_col: pt,
            q_top: qt,
            p_bot_col: pb,
            q_bot: qb,
            ring_len: rl,
            ring_p_lo: rlo,
            ring_p_hi: rhi,
            ring_q: rq,
            num: n,
            den: d,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_remap_tiles_strided<'a>(
    has_nan: &'a mut [u8],
    p_top_col: &'a mut [f64],
    q_top: &'a mut [f64],
    p_bot_col: &'a mut [f64],
    q_bot: &'a mut [f64],
    ring_len: &'a mut [u8],
    ring_p_lo: &'a mut [f64],
    ring_p_hi: &'a mut [f64],
    ring_q: &'a mut [f64],
    num: &'a mut [f64],
    den: &'a mut [f64],
    nout: usize,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<(usize, usize, RemapTile<'a>)> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut out = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_nan = has_nan.chunks_exact_mut(n_inner);
    let mut r_pt = p_top_col.chunks_exact_mut(n_inner);
    let mut r_qt = q_top.chunks_exact_mut(n_inner);
    let mut r_pb = p_bot_col.chunks_exact_mut(n_inner);
    let mut r_qb = q_bot.chunks_exact_mut(n_inner);
    let mut r_rl = ring_len.chunks_exact_mut(n_inner);
    let mut r_rlo = ring_p_lo.chunks_exact_mut(n_inner * 5);
    let mut r_rhi = ring_p_hi.chunks_exact_mut(n_inner * 5);
    let mut r_rq = ring_q.chunks_exact_mut(n_inner * 5);
    let mut r_num = num.chunks_exact_mut(n_inner * nout);
    let mut r_den = den.chunks_exact_mut(n_inner * nout);

    for o in 0..n_outer {
        let row_tiles = collect_remap_tiles_1d(
            r_nan.next().unwrap(),
            r_pt.next().unwrap(),
            r_qt.next().unwrap(),
            r_pb.next().unwrap(),
            r_qb.next().unwrap(),
            r_rl.next().unwrap(),
            r_rlo.next().unwrap(),
            r_rhi.next().unwrap(),
            r_rq.next().unwrap(),
            r_num.next().unwrap(),
            r_den.next().unwrap(),
            nout,
            tile_w,
        );
        for (t_idx, tile) in row_tiles.into_iter().enumerate() {
            out.push((o, t_idx * tile_w, tile));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn process_remap_cell(
    tile: &mut RemapTile<'_>,
    lj: usize,
    k_glob: usize,
    ctx: &RemapCtx<'_>,
    qv: f64,
    a: f64,
    b: f64,
    t_lo: &[f64],
    t_hi: &[f64],
) {
    if !qv.is_finite() {
        tile.has_nan[lj] = 1;
        return;
    }
    if a < tile.p_top_col[lj] {
        tile.p_top_col[lj] = a;
        tile.q_top[lj] = qv;
    }
    if b > tile.p_bot_col[lj] {
        tile.p_bot_col[lj] = b;
        tile.q_bot[lj] = qv;
    }
    let out_base = lj * ctx.nout;
    if !ctx.is_ppm {
        accumulate_pwc_cell(
            a,
            b,
            qv,
            t_lo,
            t_hi,
            &mut tile.num[out_base..out_base + ctx.nout],
            &mut tile.den[out_base..out_base + ctx.nout],
        );
    } else {
        // Push into 5-cell rolling window `[0..ring_len]` for column `lj`.
        let rbase = lj * 5;
        let mut rlen = tile.ring_len[lj] as usize;
        if rlen == 5 {
            for s in 0..4 {
                tile.ring_p_lo[rbase + s] = tile.ring_p_lo[rbase + s + 1];
                tile.ring_p_hi[rbase + s] = tile.ring_p_hi[rbase + s + 1];
                tile.ring_q[rbase + s] = tile.ring_q[rbase + s + 1];
            }
            rlen = 4;
        }
        tile.ring_p_lo[rbase + rlen] = a;
        tile.ring_p_hi[rbase + rlen] = b;
        tile.ring_q[rbase + rlen] = qv;
        rlen += 1;
        tile.ring_len[lj] = rlen as u8;

        // Emit cells whose 5-point right-lookahead (`k + 2`) is now ready.
        if k_glob == 2 && ctx.nlev >= 3 {
            // Emit k=0 (needs 0,1,2) when k=2 arrives
            emit_ppm_from_window(
                &tile.ring_p_lo[rbase..rbase + rlen],
                &tile.ring_p_hi[rbase..rbase + rlen],
                &tile.ring_q[rbase..rbase + rlen],
                0,
                true,
                false,
                ctx.pos_def,
                t_lo,
                t_hi,
                &mut tile.num[out_base..out_base + ctx.nout],
                &mut tile.den[out_base..out_base + ctx.nout],
            );
        }
        if k_glob == 3 && ctx.nlev >= 4 {
            // Emit k=1 (needs 0,1,2,3)
            emit_ppm_from_window(
                &tile.ring_p_lo[rbase..rbase + rlen],
                &tile.ring_p_hi[rbase..rbase + rlen],
                &tile.ring_q[rbase..rbase + rlen],
                1,
                false,
                false,
                ctx.pos_def,
                t_lo,
                t_hi,
                &mut tile.num[out_base..out_base + ctx.nout],
                &mut tile.den[out_base..out_base + ctx.nout],
            );
        }
        if k_glob >= 4 {
            // Emit center cell index 2 (needs 0,1,2,3,4)
            emit_ppm_from_window(
                &tile.ring_p_lo[rbase..rbase + rlen],
                &tile.ring_p_hi[rbase..rbase + rlen],
                &tile.ring_q[rbase..rbase + rlen],
                2,
                false,
                false,
                ctx.pos_def,
                t_lo,
                t_hi,
                &mut tile.num[out_base..out_base + ctx.nout],
                &mut tile.den[out_base..out_base + ctx.nout],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_pwc_cell(
    a: f64,
    b: f64,
    q: f64,
    t_lo: &[f64],
    t_hi: &[f64],
    num: &mut [f64],
    den: &mut [f64],
) {
    for m in 0..t_lo.len() {
        let ov = fmin_fast(b, t_hi[m]) - fmax_fast(a, t_lo[m]);
        if ov > 0.0 {
            num[m] += q * ov;
            den[m] += ov;
        }
    }
}

fn cw_slope_at(dp: &[f64], q: &[f64], k: usize) -> f64 {
    if k == 0 || k + 1 >= dp.len() {
        return 0.0;
    }
    cw_monotone_slope(dp[k - 1], dp[k], dp[k + 1], q[k - 1], q[k], q[k + 1])
}

fn cw_edge_right(
    dp: &[f64],
    q: &[f64],
    k: usize,
    is_first_total: bool,
    is_last_total: bool,
) -> f64 {
    let n = dp.len();
    if is_last_total || k + 1 >= n {
        return q[k];
    }
    if is_first_total || k == 0 {
        return cw_near_top_edge(dp[0], dp[1], q[0], q[1], cw_slope_at(dp, q, 1));
    }
    if k + 2 == n {
        return cw_near_bottom_edge(dp[k], dp[k + 1], q[k], q[k + 1], cw_slope_at(dp, q, k));
    }
    cw_interior_edge(
        dp[k - 1],
        dp[k],
        dp[k + 1],
        dp[k + 2],
        q[k],
        q[k + 1],
        cw_slope_at(dp, q, k),
        cw_slope_at(dp, q, k + 1),
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_ppm_from_window(
    plo: &[f64],
    phi: &[f64],
    q: &[f64],
    idx: usize,
    is_seg_start: bool,
    is_seg_end: bool,
    positive_definite: bool,
    t_lo: &[f64],
    t_hi: &[f64],
    num: &mut [f64],
    den: &mut [f64],
) {
    let n = plo.len();
    let mut dp = [0.0_f64; 5];
    for i in 0..n {
        dp[i] = phi[i] - plo[i];
    }
    let a = plo[idx];
    let b = phi[idx];
    let inv_h = 1.0 / dp[idx];
    let (ql, dq, q6) = if is_seg_start || is_seg_end {
        (q[idx], 0.0, 0.0)
    } else {
        let edge_l = cw_edge_right(&dp[..n], q, idx - 1, idx == 1, false);
        let edge_r = cw_edge_right(&dp[..n], q, idx, false, false);
        ppm_cell_coeffs_flags(false, false, q[idx], edge_l, edge_r, positive_definite)
    };

    for m in 0..t_lo.len() {
        let ov = fmin_fast(b, t_hi[m]) - fmax_fast(a, t_lo[m]);
        if ov > 0.0 {
            let val = if a >= t_lo[m] && b <= t_hi[m] {
                q[idx]
            } else {
                let xi0 = fclamp_fast((fmax_fast(a, t_lo[m]) - a) * inv_h, 0.0, 1.0);
                let xi1 = fclamp_fast((fmin_fast(b, t_hi[m]) - a) * inv_h, 0.0, 1.0);
                ppm_sub_mean(ql, dq, q6, xi0, xi1)
            };
            num[m] += val * ov;
            den[m] += ov;
        }
    }
}

// ============================================================================
// StreamingVerticalInterpAccumulator (PPQ, PPT, PPUV, PPGEOP)
// ============================================================================

/// OpenIFS vertical post-processing mode for [`StreamingVerticalInterpAccumulator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerticalStreamInterpMode {
    Ppq,
    Ppt { extrapolate: bool },
    Ppuv,
    Ppgeop { extrapolate: bool },
}

/// Native typed output buffer for [`StreamingVerticalInterpAccumulator`].
#[derive(Debug, Clone)]
pub enum InterpOutBuf {
    F64(Vec<f64>),
    F32(Vec<f32>),
}

impl InterpOutBuf {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn byte_len(&self) -> u64 {
        match self {
            Self::F64(v) => (v.len() * std::mem::size_of::<f64>()) as u64,
            Self::F32(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
        }
    }

    fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::F64(v) => v.clone(),
            Self::F32(v) => v.iter().map(|&x| x as f64).collect(),
        }
    }

    fn into_f64_vec(self) -> Vec<f64> {
        match self {
            Self::F64(v) => v,
            Self::F32(v) => v.into_iter().map(|x| x as f64).collect(),
        }
    }

    fn reset_nan(&mut self, len: usize) {
        match self {
            Self::F64(v) => reset_vec_with(v, len, f64::NAN),
            Self::F32(v) => reset_vec_with(v, len, f32::NAN),
        }
    }

    fn empty_like(&self) -> Self {
        match self {
            Self::F64(_) => Self::F64(Vec::new()),
            Self::F32(_) => Self::F32(Vec::new()),
        }
    }

    fn chunks_mut(&mut self, chunk_size: usize) -> InterpOutChunksMut<'_> {
        match self {
            Self::F64(v) => InterpOutChunksMut::F64(v.chunks_mut(chunk_size)),
            Self::F32(v) => InterpOutChunksMut::F32(v.chunks_mut(chunk_size)),
        }
    }

    fn chunks_exact_mut(&mut self, chunk_size: usize) -> InterpOutChunksExactMut<'_> {
        match self {
            Self::F64(v) => InterpOutChunksExactMut::F64(v.chunks_exact_mut(chunk_size)),
            Self::F32(v) => InterpOutChunksExactMut::F32(v.chunks_exact_mut(chunk_size)),
        }
    }
}

enum InterpOutTile<'a> {
    F64(&'a mut [f64]),
    F32(&'a mut [f32]),
}

impl InterpOutTile<'_> {
    #[inline(always)]
    fn set(&mut self, idx: usize, val: f64) {
        match self {
            Self::F64(s) => s[idx] = val,
            Self::F32(s) => s[idx] = val as f32,
        }
    }
}

enum InterpOutChunksMut<'a> {
    F64(std::slice::ChunksMut<'a, f64>),
    F32(std::slice::ChunksMut<'a, f32>),
}

impl<'a> Iterator for InterpOutChunksMut<'a> {
    type Item = InterpOutTile<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::F64(it) => it.next().map(InterpOutTile::F64),
            Self::F32(it) => it.next().map(InterpOutTile::F32),
        }
    }
}

enum InterpOutChunksExactMut<'a> {
    F64(std::slice::ChunksExactMut<'a, f64>),
    F32(std::slice::ChunksExactMut<'a, f32>),
}

impl<'a> InterpOutChunksExactMut<'a> {
    #[inline]
    fn next_chunks_mut(&mut self, tile_chunk_size: usize) -> Option<InterpOutChunksMut<'a>> {
        match self {
            Self::F64(it) => it
                .next()
                .map(|row| InterpOutChunksMut::F64(row.chunks_mut(tile_chunk_size))),
            Self::F32(it) => it
                .next()
                .map(|row| InterpOutChunksMut::F32(row.chunks_mut(tile_chunk_size))),
        }
    }
}

/// Cross-chunk vertical interpolation accumulator for OpenIFS `PPQ`, `PPT`, `PPUV`, and `PPGEOP`.
#[derive(Debug, Clone)]
pub struct StreamingVerticalInterpAccumulator {
    ncol: usize,
    nlev: usize,
    nout: usize,
    mode: VerticalStreamInterpMode,
    ak: Vec<f64>,
    bk: Vec<f64>,
    ps: Vec<f64>,
    orog: Vec<f64>,
    target_p: Vec<f64>,
    target_lnp: Vec<f64>,
    target_p_sorted: Vec<f64>,
    target_lnp_sorted: Vec<f64>,
    target_order: Vec<usize>,
    target_is_1d: bool,
    hydro: Option<HydrostaticStreamState>,
    seam: ChunkSeamState,
    constants: ThermodynamicConstants,
    out0: InterpOutBuf,
    out1: InterpOutBuf,
    cursor: Vec<u32>,
    assigned: Vec<u8>,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingVerticalInterpAccumulator {
    /// Construct a hybrid-level [`StreamingVerticalInterpAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid<P: FullposFloat>(
        mode: VerticalStreamInterpMode,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: Option<&[f64]>,
        target_pressures: &[P],
        target_is_1d: bool,
        nout: usize,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        if ak.len() != bk.len() || ak.len() < 2 {
            return Err(FullposError::InvalidArgument(
                "ak/bk must have matching lengths >= 2".to_string(),
            ));
        }
        let nlev = ak.len() - 1;
        let ncol = ps.len();
        let expected_tgt = if target_is_1d { nout } else { ncol * nout };
        if target_pressures.len() != expected_tgt {
            return Err(FullposError::DimensionMismatch {
                expected: format!("target_pressures len {expected_tgt}"),
                actual: target_pressures.len().to_string(),
            });
        }
        let target_p: Vec<f64> = target_pressures.iter().map(|v| v.to_f64()).collect();
        let mut target_lnp = Vec::with_capacity(target_p.len());
        for &p in &target_p {
            if !p.is_finite() || p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "target pressure must be positive and finite, got {p}"
                )));
            }
            target_lnp.push(p.ln());
        }
        let is_ppgeop = matches!(mode, VerticalStreamInterpMode::Ppgeop { .. });
        let orog_vec = match orog {
            Some(o) => {
                if o.len() != ncol {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("orog len {ncol}"),
                        actual: o.len().to_string(),
                    });
                }
                if is_ppgeop {
                    o.to_vec()
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        let hydro = if is_ppgeop {
            let phis_opt = if orog_vec.is_empty() {
                None
            } else {
                Some(orog_vec.as_slice())
            };
            Some(HydrostaticStreamState::new_hybrid(
                ak, bk, ps, phis_opt, constants,
            )?)
        } else {
            None
        };
        // Overlap levels = 3 stores up to `[k_above, k_curr, k_below]` for PPITPQ top-3 quadratic & PPT brackets.
        let n_fields = match mode {
            VerticalStreamInterpMode::Ppuv => 2,
            VerticalStreamInterpMode::Ppgeop { .. } => 2, // (T, q_or_phi)
            _ => 1,
        };
        let mut seam =
            ChunkSeamState::new(ncol, nlev, 3, n_fields, StreamDirection::BottomUp, false)?;
        if is_ppgeop {
            seam = seam.with_half_seam();
        }
        let out_len = ncol * nout;
        let need_out1 = matches!(mode, VerticalStreamInterpMode::Ppuv);
        let (target_p_sorted, target_lnp_sorted, target_order, cursor, assigned) = if target_is_1d {
            let mut order: Vec<usize> = (0..nout).collect();
            order.sort_by(|&a, &b| target_p[b].total_cmp(&target_p[a]).then_with(|| a.cmp(&b)));
            let p_sorted = order.iter().map(|&i| target_p[i]).collect();
            let lnp_sorted = order.iter().map(|&i| target_lnp[i]).collect();
            (p_sorted, lnp_sorted, order, vec![0_u32; ncol], Vec::new())
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![0_u8; out_len],
            )
        };
        let (out0, out1) = if input_itemsize == 4 {
            (
                InterpOutBuf::F32(vec![f32::NAN; out_len]),
                InterpOutBuf::F32(if need_out1 {
                    vec![f32::NAN; out_len]
                } else {
                    Vec::new()
                }),
            )
        } else {
            (
                InterpOutBuf::F64(vec![f64::NAN; out_len]),
                InterpOutBuf::F64(if need_out1 {
                    vec![f64::NAN; out_len]
                } else {
                    Vec::new()
                }),
            )
        };
        Ok(Self {
            ncol,
            nlev,
            nout,
            mode,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            ps: ps.to_vec(),
            orog: orog_vec,
            target_p,
            target_lnp,
            target_p_sorted,
            target_lnp_sorted,
            target_order,
            target_is_1d,
            hydro,
            seam,
            constants,
            out0,
            out1,
            cursor,
            assigned,
            input_itemsize,
            consumed: false,
        })
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    pub fn nlev(&self) -> usize {
        self.nlev
    }

    pub fn nout(&self) -> usize {
        self.nout
    }

    /// Ingest bottom-up chunk `[k_start, k_stop)` for `PPQ`, `PPT`, `PPUV`, or `PPGEOP`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        f0_chunk: &[T],
        f1_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: (n_outer * n_inner).to_string(),
            });
        }
        if f0_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("f0_chunk len {}", self.ncol * chunk_levels),
                actual: f0_chunk.len().to_string(),
            });
        }
        if let Some(f1) = f1_chunk {
            if f1.len() != self.ncol * chunk_levels {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("f1_chunk len {}", self.ncol * chunk_levels),
                    actual: f1.len().to_string(),
                });
            }
        }
        let thermo = self.constants.into_effective_custom()?;
        self.update_chunk_impl(
            k_start,
            k_stop,
            &f0_chunk,
            f1_chunk.as_ref().map(|s| s as &dyn FloatReader),
            n_outer,
            n_inner,
            thermo,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_impl(
        &mut self,
        k_start: usize,
        k_stop: usize,
        f0_chunk: &dyn FloatReader,
        f1_chunk: Option<&dyn FloatReader>,
        n_outer: usize,
        n_inner: usize,
        thermo: CustomThermo,
    ) -> Result<()> {
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let ncol = self.ncol;
        let nlev = self.nlev;
        let nout = self.nout;
        let has_prev = self.seam.populated_levels > 0;
        let has_hydro = self.hydro.is_some();
        let has_f1 = f1_chunk.is_some();
        let icao_zp = ppsta_icao_zp_with_tc(thermo);

        if let Some(ref mut h) = self.hydro {
            h.validate_chunk_range(k_start, k_stop)?;
        }
        if ncol == 0 || nout == 0 {
            if let Some(ref mut h) = self.hydro {
                h.commit_chunk_range(k_start, k_stop)?;
            }
            self.seam.commit_chunk_range(k_start, k_stop, 3)?;
            return Ok(());
        }

        let tile_w = stream_tile_cols().max(1);
        let use_par = should_parallelize(ncol * chunk_levels);

        let Self {
            mode,
            ak,
            bk,
            ps,
            orog,
            target_p,
            target_lnp,
            target_p_sorted,
            target_lnp_sorted,
            target_order,
            target_is_1d,
            hydro,
            seam,
            out0,
            out1,
            cursor,
            assigned,
            ..
        } = self;

        let mut empty_phi: [f64; 0] = [];
        let phi_half_slice: &mut [f64] = match hydro {
            Some(ref mut h) => h.update_parts_mut().phi_half,
            None => &mut empty_phi,
        };

        let sm = seam.split_mut();
        let (prev_pf, rest_c) = sm.coord_seam.split_at_mut(ncol);
        let (top_pf_1, top_pf_2) = rest_c.split_at_mut(ncol);
        let (prev_zfldf, zfldh): (&mut [f64], &mut [f64]) = if !sm.half_seam.is_empty() {
            let (_prev_ph, rest_h) = sm.half_seam.split_at_mut(ncol);
            rest_h.split_at_mut(ncol)
        } else {
            (&mut [], &mut [])
        };
        let mut empty_f1: [f64; 0] = [];
        let (f0_all, f1_all) = if sm.n_fields >= 2 {
            sm.field_seams.split_at_mut(3 * ncol)
        } else {
            (&mut sm.field_seams[..], &mut empty_f1[..])
        };
        let (prev_v0, rest_f0) = f0_all.split_at_mut(ncol);
        let (top_v0_1, top_v0_2) = rest_f0.split_at_mut(ncol);
        let (prev_v1, top_v1_1, top_v1_2): (&mut [f64], &mut [f64], &mut [f64]) =
            if sm.n_fields >= 2 {
                let (p1, r1) = f1_all.split_at_mut(ncol);
                let (t1, t2) = r1.split_at_mut(ncol);
                (p1, t1, t2)
            } else {
                (&mut [], &mut [], &mut [])
            };

        let ctx = InterpCtx {
            nlev,
            nout,
            chunk_levels,
            k_start,
            has_prev,
            has_hydro,
            has_f1,
            mode: *mode,
            ak,
            bk,
            ps,
            orog,
            target_p,
            target_lnp,
            target_p_sorted,
            target_lnp_sorted,
            target_order,
            target_is_1d: *target_is_1d,
            icao_zp: &icao_zp,
            thermo,
        };

        if n_inner == 1 {
            let tiles = collect_interp_tiles_1d(
                out0,
                out1,
                cursor,
                assigned,
                phi_half_slice,
                prev_pf,
                top_pf_1,
                top_pf_2,
                prev_zfldf,
                zfldh,
                prev_v0,
                top_v0_1,
                top_v0_2,
                prev_v1,
                top_v1_1,
                top_v1_2,
                nout,
                tile_w,
            );
            if use_par {
                tiles.into_par_iter().enumerate().for_each(|(t_idx, tile)| {
                    process_interp_tile_1d(
                        t_idx,
                        tile,
                        tile_w,
                        chunk_levels,
                        f0_chunk,
                        f1_chunk,
                        &ctx,
                    );
                });
            } else {
                for (t_idx, tile) in tiles.into_iter().enumerate() {
                    process_interp_tile_1d(
                        t_idx,
                        tile,
                        tile_w,
                        chunk_levels,
                        f0_chunk,
                        f1_chunk,
                        &ctx,
                    );
                }
            }
        } else {
            let tiles = collect_interp_tiles_strided(
                out0,
                out1,
                cursor,
                assigned,
                phi_half_slice,
                prev_pf,
                top_pf_1,
                top_pf_2,
                prev_zfldf,
                zfldh,
                prev_v0,
                top_v0_1,
                top_v0_2,
                prev_v1,
                top_v1_1,
                top_v1_2,
                nout,
                n_outer,
                n_inner,
                tile_w,
            );
            if use_par {
                tiles.into_par_iter().for_each(|(o, ci_start, tile)| {
                    process_interp_tile_strided(
                        o,
                        ci_start,
                        tile,
                        chunk_levels,
                        n_inner,
                        f0_chunk,
                        f1_chunk,
                        &ctx,
                    );
                });
            } else {
                for (o, ci_start, tile) in tiles {
                    process_interp_tile_strided(
                        o,
                        ci_start,
                        tile,
                        chunk_levels,
                        n_inner,
                        f0_chunk,
                        f1_chunk,
                        &ctx,
                    );
                }
            }
        }

        if let Some(ref mut h) = hydro {
            h.commit_chunk_range(k_start, k_stop)?;
        }
        seam.commit_chunk_range(k_start, k_stop, 3)?;
        Ok(())
    }

    /// Finalize accumulated state, preserving native precision (`F32` when `input_itemsize == 4`,
    /// `F64` otherwise) and optionally consuming internal buffers for zero-copy transfer.
    pub fn finalize_typed_with_consume(
        &mut self,
        consume: bool,
    ) -> Result<(InterpOutBuf, Option<InterpOutBuf>)> {
        ensure_not_consumed(self.consumed)?;
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all vertical levels were ingested".to_string(),
            ));
        }
        if !consume {
            let opt1 = if self.out1.is_empty() {
                None
            } else {
                Some(self.out1.clone())
            };
            return Ok((self.out0.clone(), opt1));
        }
        let empty0 = self.out0.empty_like();
        let empty1 = self.out1.empty_like();
        let out0 = std::mem::replace(&mut self.out0, empty0);
        let out1 = std::mem::replace(&mut self.out1, empty1);
        let opt1 = if out1.is_empty() { None } else { Some(out1) };
        drop(std::mem::take(&mut self.cursor));
        drop(std::mem::take(&mut self.assigned));
        if let Some(ref mut h) = self.hydro {
            h.release_working_buffers();
        }
        self.consumed = true;
        Ok((out0, opt1))
    }
}

impl StreamingAccumulator for StreamingVerticalInterpAccumulator {
    type Output = (Vec<f64>, Option<Vec<f64>>);

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let mut state_bytes = self.out0.byte_len()
            + self.out1.byte_len()
            + ((self.target_p.len()
                + self.target_lnp.len()
                + self.target_p_sorted.len()
                + self.target_lnp_sorted.len()
                + self.ps.len()
                + self.orog.len()) as u64)
                * 8
            + (self.target_order.len() * std::mem::size_of::<usize>()) as u64
            + (self.cursor.len() * std::mem::size_of::<u32>()) as u64
            + self.assigned.len() as u64
            + self.seam.memory_bytes();
        if let Some(ref h) = self.hydro {
            state_bytes += h.memory_bytes();
        }
        let n_in = match self.mode {
            VerticalStreamInterpMode::Ppuv => 2_u64,
            VerticalStreamInterpMode::Ppgeop { .. } => 2_u64,
            _ => 1_u64,
        };
        let per_level_input_bytes = n_in
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (stream_tile_cols() as u64) * 32;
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
        let out_len = self.ncol * self.nout;
        let need_out1 = matches!(self.mode, VerticalStreamInterpMode::Ppuv);
        self.seam.reset();
        if let Some(ref mut h) = self.hydro {
            h.reset();
        }
        self.out0.reset_nan(out_len);
        self.out1.reset_nan(if need_out1 { out_len } else { 0 });
        if self.target_is_1d {
            reset_vec_with(&mut self.cursor, self.ncol, 0);
        } else {
            reset_vec_with(&mut self.assigned, out_len, 0);
        }
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all vertical levels were ingested".to_string(),
            ));
        }
        let opt1 = if self.out1.is_empty() {
            None
        } else {
            Some(self.out1.to_f64_vec())
        };
        Ok((self.out0.to_f64_vec(), opt1))
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        if !consume {
            return self.finalize();
        }
        let (out0, opt1) = self.finalize_typed_with_consume(true)?;
        Ok((out0.into_f64_vec(), opt1.map(InterpOutBuf::into_f64_vec)))
    }
}

struct InterpCtx<'a> {
    nlev: usize,
    nout: usize,
    chunk_levels: usize,
    k_start: usize,
    has_prev: bool,
    has_hydro: bool,
    has_f1: bool,
    mode: VerticalStreamInterpMode,
    ak: &'a [f64],
    bk: &'a [f64],
    ps: &'a [f64],
    orog: &'a [f64],
    target_p: &'a [f64],
    target_lnp: &'a [f64],
    target_p_sorted: &'a [f64],
    target_lnp_sorted: &'a [f64],
    target_order: &'a [usize],
    target_is_1d: bool,
    icao_zp: &'a [f64; 9],
    thermo: CustomThermo,
}

struct InterpTile<'a> {
    out0: InterpOutTile<'a>,
    out1: Option<InterpOutTile<'a>>,
    cursor: &'a mut [u32],
    assigned: &'a mut [u8],
    phi_half: &'a mut [f64],
    prev_pf: &'a mut [f64],
    top_pf_1: &'a mut [f64],
    top_pf_2: &'a mut [f64],
    prev_zfldf: &'a mut [f64],
    zfldh: &'a mut [f64],
    prev_v0: &'a mut [f64],
    top_v0_1: &'a mut [f64],
    top_v0_2: &'a mut [f64],
    prev_v1: &'a mut [f64],
    top_v1_1: &'a mut [f64],
    top_v1_2: &'a mut [f64],
}

#[allow(clippy::too_many_arguments)]
fn collect_interp_tiles_1d<'a>(
    out0: &'a mut InterpOutBuf,
    out1: &'a mut InterpOutBuf,
    cursor: &'a mut [u32],
    assigned: &'a mut [u8],
    phi_half: &'a mut [f64],
    prev_pf: &'a mut [f64],
    top_pf_1: &'a mut [f64],
    top_pf_2: &'a mut [f64],
    prev_zfldf: &'a mut [f64],
    zfldh: &'a mut [f64],
    prev_v0: &'a mut [f64],
    top_v0_1: &'a mut [f64],
    top_v0_2: &'a mut [f64],
    prev_v1: &'a mut [f64],
    top_v1_1: &'a mut [f64],
    top_v1_2: &'a mut [f64],
    nout: usize,
    tile_w: usize,
) -> Vec<InterpTile<'a>> {
    let mut out = Vec::with_capacity(prev_pf.len().div_ceil(tile_w));
    let mut it_o0 = out0.chunks_mut(tile_w * nout);
    let mut it_o1 = (!out1.is_empty()).then(|| out1.chunks_mut(tile_w * nout));
    let mut it_cur = (!cursor.is_empty()).then(|| cursor.chunks_mut(tile_w));
    let mut it_ass = (!assigned.is_empty()).then(|| assigned.chunks_mut(tile_w * nout));
    let mut it_phi = (!phi_half.is_empty()).then(|| phi_half.chunks_mut(tile_w));
    let mut it_ppf = prev_pf.chunks_mut(tile_w);
    let mut it_tp1 = top_pf_1.chunks_mut(tile_w);
    let mut it_tp2 = top_pf_2.chunks_mut(tile_w);
    let mut it_pzf = (!prev_zfldf.is_empty()).then(|| prev_zfldf.chunks_mut(tile_w));
    let mut it_zh = (!zfldh.is_empty()).then(|| zfldh.chunks_mut(tile_w));
    let mut it_pv0 = prev_v0.chunks_mut(tile_w);
    let mut it_tv01 = top_v0_1.chunks_mut(tile_w);
    let mut it_tv02 = top_v0_2.chunks_mut(tile_w);
    let mut it_pv1 = (!prev_v1.is_empty()).then(|| prev_v1.chunks_mut(tile_w));
    let mut it_tv11 = (!top_v1_1.is_empty()).then(|| top_v1_1.chunks_mut(tile_w));
    let mut it_tv12 = (!top_v1_2.is_empty()).then(|| top_v1_2.chunks_mut(tile_w));

    while let (Some(o0), Some(ppf), Some(tp1), Some(tp2), Some(pv0), Some(tv01), Some(tv02)) = (
        it_o0.next(),
        it_ppf.next(),
        it_tp1.next(),
        it_tp2.next(),
        it_pv0.next(),
        it_tv01.next(),
        it_tv02.next(),
    ) {
        out.push(InterpTile {
            out0: o0,
            out1: it_o1.as_mut().and_then(|it| it.next()),
            cursor: next_opt_chunk(&mut it_cur),
            assigned: next_opt_chunk(&mut it_ass),
            phi_half: next_opt_chunk(&mut it_phi),
            prev_pf: ppf,
            top_pf_1: tp1,
            top_pf_2: tp2,
            prev_zfldf: next_opt_chunk(&mut it_pzf),
            zfldh: next_opt_chunk(&mut it_zh),
            prev_v0: pv0,
            top_v0_1: tv01,
            top_v0_2: tv02,
            prev_v1: next_opt_chunk(&mut it_pv1),
            top_v1_1: next_opt_chunk(&mut it_tv11),
            top_v1_2: next_opt_chunk(&mut it_tv12),
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_interp_tiles_strided<'a>(
    out0: &'a mut InterpOutBuf,
    out1: &'a mut InterpOutBuf,
    cursor: &'a mut [u32],
    assigned: &'a mut [u8],
    phi_half: &'a mut [f64],
    prev_pf: &'a mut [f64],
    top_pf_1: &'a mut [f64],
    top_pf_2: &'a mut [f64],
    prev_zfldf: &'a mut [f64],
    zfldh: &'a mut [f64],
    prev_v0: &'a mut [f64],
    top_v0_1: &'a mut [f64],
    top_v0_2: &'a mut [f64],
    prev_v1: &'a mut [f64],
    top_v1_1: &'a mut [f64],
    top_v1_2: &'a mut [f64],
    nout: usize,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<(usize, usize, InterpTile<'a>)> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut out = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_o0 = out0.chunks_exact_mut(n_inner * nout);
    let mut r_o1 = (!out1.is_empty()).then(|| out1.chunks_exact_mut(n_inner * nout));
    let mut r_cur = (!cursor.is_empty()).then(|| cursor.chunks_exact_mut(n_inner));
    let mut r_ass = (!assigned.is_empty()).then(|| assigned.chunks_exact_mut(n_inner * nout));
    let mut r_phi = (!phi_half.is_empty()).then(|| phi_half.chunks_exact_mut(n_inner));
    let mut r_ppf = prev_pf.chunks_exact_mut(n_inner);
    let mut r_tp1 = top_pf_1.chunks_exact_mut(n_inner);
    let mut r_tp2 = top_pf_2.chunks_exact_mut(n_inner);
    let mut r_pzf = (!prev_zfldf.is_empty()).then(|| prev_zfldf.chunks_exact_mut(n_inner));
    let mut r_zh = (!zfldh.is_empty()).then(|| zfldh.chunks_exact_mut(n_inner));
    let mut r_pv0 = prev_v0.chunks_exact_mut(n_inner);
    let mut r_tv01 = top_v0_1.chunks_exact_mut(n_inner);
    let mut r_tv02 = top_v0_2.chunks_exact_mut(n_inner);
    let mut r_pv1 = (!prev_v1.is_empty()).then(|| prev_v1.chunks_exact_mut(n_inner));
    let mut r_tv11 = (!top_v1_1.is_empty()).then(|| top_v1_1.chunks_exact_mut(n_inner));
    let mut r_tv12 = (!top_v1_2.is_empty()).then(|| top_v1_2.chunks_exact_mut(n_inner));

    for o in 0..n_outer {
        let mut it_o0 = r_o0.next_chunks_mut(tile_w * nout).unwrap();
        let mut it_o1 = r_o1.as_mut().and_then(|r| r.next_chunks_mut(tile_w * nout));
        let mut it_cur = r_cur.as_mut().map(|r| r.next().unwrap().chunks_mut(tile_w));
        let mut it_ass = r_ass
            .as_mut()
            .map(|r| r.next().unwrap().chunks_mut(tile_w * nout));
        let mut it_phi = r_phi.as_mut().map(|r| r.next().unwrap().chunks_mut(tile_w));
        let mut it_ppf = r_ppf.next().unwrap().chunks_mut(tile_w);
        let mut it_tp1 = r_tp1.next().unwrap().chunks_mut(tile_w);
        let mut it_tp2 = r_tp2.next().unwrap().chunks_mut(tile_w);
        let mut it_pzf = r_pzf.as_mut().map(|r| r.next().unwrap().chunks_mut(tile_w));
        let mut it_zh = r_zh.as_mut().map(|r| r.next().unwrap().chunks_mut(tile_w));
        let mut it_pv0 = r_pv0.next().unwrap().chunks_mut(tile_w);
        let mut it_tv01 = r_tv01.next().unwrap().chunks_mut(tile_w);
        let mut it_tv02 = r_tv02.next().unwrap().chunks_mut(tile_w);
        let mut it_pv1 = r_pv1.as_mut().map(|r| r.next().unwrap().chunks_mut(tile_w));
        let mut it_tv11 = r_tv11
            .as_mut()
            .map(|r| r.next().unwrap().chunks_mut(tile_w));
        let mut it_tv12 = r_tv12
            .as_mut()
            .map(|r| r.next().unwrap().chunks_mut(tile_w));

        let mut t_idx = 0usize;
        while let (Some(o0), Some(ppf), Some(tp1), Some(tp2), Some(pv0), Some(tv01), Some(tv02)) = (
            it_o0.next(),
            it_ppf.next(),
            it_tp1.next(),
            it_tp2.next(),
            it_pv0.next(),
            it_tv01.next(),
            it_tv02.next(),
        ) {
            out.push((
                o,
                t_idx * tile_w,
                InterpTile {
                    out0: o0,
                    out1: it_o1.as_mut().and_then(|it| it.next()),
                    cursor: next_opt_chunk(&mut it_cur),
                    assigned: next_opt_chunk(&mut it_ass),
                    phi_half: next_opt_chunk(&mut it_phi),
                    prev_pf: ppf,
                    top_pf_1: tp1,
                    top_pf_2: tp2,
                    prev_zfldf: next_opt_chunk(&mut it_pzf),
                    zfldh: next_opt_chunk(&mut it_zh),
                    prev_v0: pv0,
                    top_v0_1: tv01,
                    top_v0_2: tv02,
                    prev_v1: next_opt_chunk(&mut it_pv1),
                    top_v1_1: next_opt_chunk(&mut it_tv11),
                    top_v1_2: next_opt_chunk(&mut it_tv12),
                },
            ));
            t_idx += 1;
        }
    }
    out
}

#[inline(never)]
fn process_interp_tile_1d(
    t_idx: usize,
    mut tile: InterpTile<'_>,
    tile_w: usize,
    chunk_levels: usize,
    f0_chunk: &dyn FloatReader,
    f1_chunk: Option<&dyn FloatReader>,
    ctx: &InterpCtx<'_>,
) {
    let col_start = t_idx * tile_w;
    let tile_cols = tile.prev_pf.len();
    let mut f0_buf = TileF64Buf::new(chunk_levels);
    let mut f1_buf = TileF64Buf::new(if f1_chunk.is_some() { chunk_levels } else { 0 });
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let ps_j = ctx.ps[j];
        let orog_j = if ctx.orog.is_empty() {
            0.0
        } else {
            ctx.orog[j]
        };
        let off = j * chunk_levels;
        let f0_col = f0_buf.as_mut_slice();
        f0_chunk.fill_f64(off, f0_col);
        let f1_col = f1_buf.as_mut_slice();
        if let Some(f1) = f1_chunk {
            f1.fill_f64(off, f1_col);
        }
        for lk in (0..chunk_levels).rev() {
            let v0_k = f0_col[lk];
            let v1_k = if f1_col.is_empty() { 0.0 } else { f1_col[lk] };
            step_interp_level(&mut tile, lj, j, lk, ps_j, orog_j, v0_k, v1_k, ctx);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_interp_tile_strided(
    o: usize,
    ci_start: usize,
    mut tile: InterpTile<'_>,
    chunk_levels: usize,
    n_inner: usize,
    f0_chunk: &dyn FloatReader,
    f1_chunk: Option<&dyn FloatReader>,
    ctx: &InterpCtx<'_>,
) {
    let tile_cols = tile.prev_pf.len();
    let row_col_start = o * n_inner + ci_start;
    let ps_row = &ctx.ps[row_col_start..row_col_start + tile_cols];
    let orog_row = if ctx.orog.is_empty() {
        &[]
    } else {
        &ctx.orog[row_col_start..row_col_start + tile_cols]
    };
    let mut f0_buf = TileF64Buf::new(tile_cols);
    let mut f1_buf = TileF64Buf::new(if f1_chunk.is_some() { tile_cols } else { 0 });
    for lk in (0..chunk_levels).rev() {
        let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
        let f0_row = f0_buf.as_mut_slice();
        f0_chunk.fill_f64(row_off, f0_row);
        let f1_row = f1_buf.as_mut_slice();
        if let Some(f1) = f1_chunk {
            f1.fill_f64(row_off, f1_row);
        }
        for lj in 0..tile_cols {
            let j = row_col_start + lj;
            let ps_j = ps_row[lj];
            let orog_j = if orog_row.is_empty() {
                0.0
            } else {
                orog_row[lj]
            };
            let v0_k = f0_row[lj];
            let v1_k = if f1_row.is_empty() { 0.0 } else { f1_row[lj] };
            step_interp_level(&mut tile, lj, j, lk, ps_j, orog_j, v0_k, v1_k, ctx);
        }
    }
}

#[inline]
fn write_interp_out(
    out0: &mut InterpOutTile<'_>,
    out1: &mut Option<InterpOutTile<'_>>,
    idx: usize,
    val0: f64,
    val1: f64,
) {
    out0.set(idx, val0);
    if let Some(o1) = out1.as_mut() {
        o1.set(idx, val1);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_bottom_point(
    mode: VerticalStreamInterpMode,
    pt: f64,
    lnp: f64,
    v0_k: f64,
    v1_k: f64,
    phi_k: f64,
    zfldf_k: f64,
    pf_bot: f64,
    psurf: f64,
    ln_psurf: f64,
    ln_pbot: f64,
    orog_j: f64,
    zstzh: f64,
    icao_zp: &[f64; 9],
    thermo: CustomThermo,
) -> (f64, f64) {
    match mode {
        VerticalStreamInterpMode::Ppq => (v0_k, 0.0),
        VerticalStreamInterpMode::Ppuv => (v0_k, v1_k),
        VerticalStreamInterpMode::Ppt { extrapolate } => {
            let tstar = v0_k;
            let v = if pt <= psurf {
                let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
                tstar + zxx * (v0_k - tstar)
            } else if extrapolate {
                let zalpha = -RDTDZ1 * thermo.rd() / thermo.g();
                let zalp = zalpha * (lnp - ln_psurf);
                tstar * (1.0 + (1.0 + (0.5 + zalp / 6.0) * zalp) * zalp)
            } else {
                v0_k
            };
            (v, 0.0)
        }
        VerticalStreamInterpMode::Ppgeop { extrapolate } => {
            let v = if pt <= psurf {
                let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
                let (_, zstzp) = ppsta_icao_point_with_tc(pt, lnp, icao_zp, thermo);
                orog_j - zstzh + zstzp + zxx * zfldf_k
            } else if extrapolate {
                let (ptstar, _) =
                    crate::pp_chain::ctstar_point_with_tc(v0_k, psurf, pf_bot, orog_j, thermo);
                let ztx = 290.5;
                let zty = 255.0;
                let zdtdzsg = -RDTDZ1 / thermo.g();
                let ztstar = if ptstar < zty {
                    0.5 * (zty + ptstar)
                } else if ptstar < ztx {
                    ptstar
                } else {
                    0.5 * (ztx + ptstar)
                };
                let mut zt0 = ztstar + zdtdzsg * orog_j;
                if ztx > ztstar && zt0 > ztx {
                    zt0 = ztx;
                } else if ztx <= ztstar && zt0 > ztstar {
                    zt0 = ztstar;
                }
                let zorog = if orog_j >= 0.0 {
                    orog_j.abs().max(1.0)
                } else {
                    -(orog_j.abs().max(1.0))
                };
                let zalpha = thermo.rd() * (zt0 - ztstar) / zorog;
                let zlnprt = lnp - ln_psurf;
                let zalflpr = zalpha * zlnprt;
                orog_j - thermo.rd() * ztstar * zlnprt * (1.0 + zalflpr * (0.5 + zalflpr / 6.0))
            } else {
                phi_k
            };
            (v, 0.0)
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_interior_point(
    mode: VerticalStreamInterpMode,
    pt: f64,
    lnp: f64,
    p_lo: f64,
    p_hi: f64,
    lnp_lo: f64,
    lnp_hi: f64,
    denom: f64,
    zgam: f64,
    st_hi: f64,
    st_lo: f64,
    v0_k: f64,
    v1_k: f64,
    prev_v0: f64,
    prev_v1: f64,
    dev_k: f64,
    prev_zfldf: f64,
    orog_j: f64,
    icao_zp: &[f64; 9],
    thermo: CustomThermo,
) -> (f64, f64) {
    match mode {
        VerticalStreamInterpMode::Ppq => {
            let w = (pt - p_hi) / (p_lo - p_hi);
            (prev_v0 + w * (v0_k - prev_v0), 0.0)
        }
        VerticalStreamInterpMode::Ppuv => {
            let w = (lnp - lnp_hi) / (lnp_lo - lnp_hi);
            (
                prev_v0 + w * (v0_k - prev_v0),
                prev_v1 + w * (v1_k - prev_v1),
            )
        }
        VerticalStreamInterpMode::Ppt { .. } => {
            let st_t = ppsta_t_fast(pt, lnp, icao_zp, thermo.rd(), thermo.g());
            let dev_hi = prev_v0 - st_hi;
            let dev_lo = v0_k - st_lo;
            let zxx = if denom == 0.0 {
                0.0
            } else {
                (lnp_hi - lnp) / denom
            };
            let t_val = st_t + dev_hi + (dev_lo - dev_hi) * (zxx + 3.0 * zgam * zxx * (zxx - 1.0));
            (t_val, 0.0)
        }
        VerticalStreamInterpMode::Ppgeop { .. } => {
            let zxx = if denom == 0.0 {
                0.0
            } else {
                (lnp_hi - lnp) / denom
            };
            let zval = (0.5 + zgam * (zxx - 1.5)) * zxx;
            let sttf_hi = prev_v1;
            let sttf_lo = dev_k;
            let dep = prev_zfldf + (lnp_hi - lnp) * (sttf_hi + (sttf_lo - sttf_hi) * zval);
            let (_, zstzp) = ppsta_icao_point_with_tc(pt, lnp, icao_zp, thermo);
            (orog_j - st_hi + zstzp + dep, 0.0)
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_top_point(
    mode: VerticalStreamInterpMode,
    pt: f64,
    lnp: f64,
    lnp0: f64,
    st_0: f64,
    zstzh: f64,
    v0_k: f64,
    v1_k: f64,
    dev_k: f64,
    zfldf_k: f64,
    orog_j: f64,
    icao_zp: &[f64; 9],
    thermo: CustomThermo,
) -> (f64, f64) {
    match mode {
        VerticalStreamInterpMode::Ppq => (v0_k, 0.0),
        VerticalStreamInterpMode::Ppuv => (v0_k, v1_k),
        VerticalStreamInterpMode::Ppt { .. } => {
            let st_t = ppsta_t_fast(pt, lnp, icao_zp, thermo.rd(), thermo.g());
            (st_t + (v0_k - st_0), 0.0)
        }
        VerticalStreamInterpMode::Ppgeop { .. } => {
            let (_, zstzp) = ppsta_icao_point_with_tc(pt, lnp, icao_zp, thermo);
            let dep = zfldf_k + (lnp0 - lnp) * dev_k;
            (orog_j - zstzh + zstzp + dep, 0.0)
        }
    }
}

struct InteriorPrep {
    p_lo: f64,
    p_hi: f64,
    lnp_lo: f64,
    lnp_hi: f64,
    denom: f64,
    zgam: f64,
    st_hi: f64,
    st_lo: f64,
    prev_v0_j: f64,
    prev_v1_j: f64,
    prev_zfldf_j: f64,
}

impl InteriorPrep {
    #[inline]
    fn new(
        tile: &InterpTile<'_>,
        lj: usize,
        p_lo: f64,
        p_b: f64,
        ps_j: f64,
        ctx: &InterpCtx<'_>,
    ) -> Self {
        let p_hi = tile.prev_pf[lj].max(0.1);
        let lnp_lo = p_lo.ln();
        let lnp_hi = p_hi.ln();
        let lnh = p_b.max(0.1).ln();
        let denom = lnp_hi - lnp_lo;
        let (st_hi, st_lo, zgam) = match ctx.mode {
            VerticalStreamInterpMode::Ppt { .. } => (
                ppsta_t_fast(p_hi, lnp_hi, ctx.icao_zp, ctx.thermo.rd(), ctx.thermo.g()),
                ppsta_t_fast(p_lo, lnp_lo, ctx.icao_zp, ctx.thermo.rd(), ctx.thermo.g()),
                if denom == 0.0 {
                    0.0
                } else {
                    (lnp_lo + lnp_hi - 2.0 * lnh) / denom
                },
            ),
            VerticalStreamInterpMode::Ppgeop { .. } => {
                let psurf = ps_j.max(0.1);
                let zstzh = ppsta_icao_point_with_tc(psurf, psurf.ln(), ctx.icao_zp, ctx.thermo).1;
                let zg = if denom == 0.0 {
                    0.0
                } else {
                    (lnp_lo + lnp_hi - 2.0 * lnh) / denom
                };
                (zstzh, 0.0, zg)
            }
            _ => (0.0, 0.0, 0.0),
        };
        Self {
            p_lo,
            p_hi,
            lnp_lo,
            lnp_hi,
            denom,
            zgam,
            st_hi,
            st_lo,
            prev_v0_j: tile.prev_v0[lj],
            prev_v1_j: if tile.prev_v1.is_empty() {
                0.0
            } else {
                tile.prev_v1[lj]
            },
            prev_zfldf_j: if tile.prev_zfldf.is_empty() {
                0.0
            } else {
                tile.prev_zfldf[lj]
            },
        }
    }
}

#[inline]
fn prep_top_extrap(p_top0: f64, ps_j: f64, ctx: &InterpCtx<'_>) -> (f64, f64, f64) {
    let lnp0 = p_top0.ln();
    let (st_0, zstzh) = match ctx.mode {
        VerticalStreamInterpMode::Ppt { .. } => (
            ppsta_t_fast(p_top0, lnp0, ctx.icao_zp, ctx.thermo.rd(), ctx.thermo.g()),
            0.0,
        ),
        VerticalStreamInterpMode::Ppgeop { .. } => {
            let psurf = ps_j.max(0.1);
            (
                0.0,
                ppsta_icao_point_with_tc(psurf, psurf.ln(), ctx.icao_zp, ctx.thermo).1,
            )
        }
        _ => (0.0, 0.0),
    };
    (lnp0, st_0, zstzh)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_interp_level(
    tile: &mut InterpTile<'_>,
    lj: usize,
    j: usize,
    lk: usize,
    ps_j: f64,
    orog_j: f64,
    v0_k: f64,
    v1_k: f64,
    ctx: &InterpCtx<'_>,
) {
    let k_glob = ctx.k_start + lk;
    let p_t = ctx.ak[k_glob] + ctx.bk[k_glob] * ps_j;
    let p_b = ctx.ak[k_glob + 1] + ctx.bk[k_glob + 1] * ps_j;
    let top_p = ctx.thermo.top_pressure();
    let pf_k = 0.5 * (p_t + p_b);
    let nout = ctx.nout;
    let out_base = lj * nout;

    let (phi_k, dev_k, zfldf_k) = if ctx.has_hydro {
        let (lnpr, alph) = if k_glob == 0 && p_t <= top_p {
            ((p_b / top_p).ln(), RHYDR0)
        } else {
            let rdp = 1.0 / (p_b - p_t);
            let ln_ratio = (p_b * (1.0 / p_t)).ln();
            (ln_ratio, 1.0 - p_t * rdp * ln_ratio)
        };
        let r_moist = if ctx.has_f1 {
            ctx.thermo.r_moist(v1_k)
        } else {
            ctx.thermo.rd()
        };
        let rt = r_moist * v0_k;
        let pk = tile.phi_half[lj] + alph * rt;
        tile.phi_half[lj] += rt * lnpr;
        let pf_clamped = pf_k.max(0.1);
        let lnp_k = pf_clamped.ln();
        let st_t_k = ppsta_t_fast(
            pf_clamped,
            lnp_k,
            ctx.icao_zp,
            ctx.thermo.rd(),
            ctx.thermo.g(),
        );
        let sttf_k = (v0_k - st_t_k * ctx.thermo.rd() / r_moist) * r_moist;
        let zfk = tile.zfldh[lj] + alph * sttf_k;
        tile.zfldh[lj] += lnpr * sttf_k;
        (pk, sttf_k, zfk)
    } else {
        (0.0, 0.0, 0.0)
    };

    if k_glob == 1 {
        tile.top_pf_1[lj] = pf_k;
        tile.top_v0_1[lj] = v0_k;
        if !tile.top_v1_1.is_empty() {
            tile.top_v1_1[lj] = v1_k;
        }
    } else if k_glob == 2 {
        tile.top_pf_2[lj] = pf_k;
        tile.top_v0_2[lj] = v0_k;
        if !tile.top_v1_2.is_empty() {
            tile.top_v1_2[lj] = v1_k;
        }
    }

    if ctx.target_is_1d {
        let mut cur = tile.cursor[lj] as usize;
        let tp = ctx.target_p_sorted;
        let tlnp = ctx.target_lnp_sorted;
        let order = ctx.target_order;

        // Bottom boundary (below lowest model full level k = nlev - 1)
        if k_glob == ctx.nlev - 1 {
            let pf_bot = pf_k.max(0.1);
            if cur < nout && tp[cur] > pf_bot {
                let psurf = ps_j.max(0.1);
                let ln_psurf = psurf.ln();
                let ln_pbot = pf_bot.ln();
                let zstzh = if matches!(ctx.mode, VerticalStreamInterpMode::Ppgeop { .. }) {
                    ppsta_icao_point_with_tc(psurf, ln_psurf, ctx.icao_zp, ctx.thermo).1
                } else {
                    0.0
                };
                while cur < nout {
                    let pt = tp[cur];
                    if pt <= pf_bot {
                        break;
                    }
                    let lnp = tlnp[cur];
                    let (val0, val1) = eval_bottom_point(
                        ctx.mode,
                        pt,
                        lnp,
                        v0_k,
                        v1_k,
                        phi_k,
                        zfldf_k,
                        pf_bot,
                        psurf,
                        ln_psurf,
                        ln_pbot,
                        orog_j,
                        zstzh,
                        ctx.icao_zp,
                        ctx.thermo,
                    );
                    let lev = order[cur];
                    write_interp_out(&mut tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    cur += 1;
                }
            }
        }

        let ppitpq_start = cur;

        // Interior bracket [k_glob, k_glob + 1] (between current level and `prev` below)
        // Strict `pt > p_lo` matches `ppflev.F90` (`presf[ilb - 1] >= pt` places exact nodes in `[k-1, k]`).
        if k_glob < ctx.nlev - 1 && (ctx.has_prev || lk < ctx.chunk_levels - 1) {
            let p_lo = pf_k.max(0.1);
            if cur < nout && tp[cur] > p_lo {
                let prep = InteriorPrep::new(tile, lj, p_lo, p_b, ps_j, ctx);
                while cur < nout {
                    let pt = tp[cur];
                    if pt <= p_lo {
                        break;
                    }
                    if pt <= prep.p_hi {
                        let lnp = tlnp[cur];
                        let (val0, val1) = eval_interior_point(
                            ctx.mode,
                            pt,
                            lnp,
                            prep.p_lo,
                            prep.p_hi,
                            prep.lnp_lo,
                            prep.lnp_hi,
                            prep.denom,
                            prep.zgam,
                            prep.st_hi,
                            prep.st_lo,
                            v0_k,
                            v1_k,
                            prep.prev_v0_j,
                            prep.prev_v1_j,
                            dev_k,
                            prep.prev_zfldf_j,
                            orog_j,
                            ctx.icao_zp,
                            ctx.thermo,
                        );
                        let lev = order[cur];
                        write_interp_out(
                            &mut tile.out0,
                            &mut tile.out1,
                            out_base + lev,
                            val0,
                            val1,
                        );
                    }
                    cur += 1;
                }
            }
        }

        // Top extrapolation / PPITPQ quadratic when reaching k = 0
        if k_glob == 0 {
            let p_top0 = pf_k.max(0.1);
            if cur < nout && tp[cur] <= p_top0 {
                let (lnp0, st_0, zstzh) = prep_top_extrap(p_top0, ps_j, ctx);
                while cur < nout {
                    let pt = tp[cur];
                    if pt <= p_top0 {
                        let lnp = tlnp[cur];
                        let (val0, val1) = eval_top_point(
                            ctx.mode,
                            pt,
                            lnp,
                            lnp0,
                            st_0,
                            zstzh,
                            v0_k,
                            v1_k,
                            dev_k,
                            zfldf_k,
                            orog_j,
                            ctx.icao_zp,
                            ctx.thermo,
                        );
                        let lev = order[cur];
                        write_interp_out(
                            &mut tile.out0,
                            &mut tile.out1,
                            out_base + lev,
                            val0,
                            val1,
                        );
                    }
                    cur += 1;
                }
            }
            if matches!(ctx.mode, VerticalStreamInterpMode::Ppuv) && ctx.nlev >= 3 {
                if let Some(p) = PpuvItpqParams::from_tile(tile, lj, p_top0) {
                    for idx in ppitpq_start..nout {
                        if tp[idx] < p.top_pf1 {
                            let (val0, val1) = p.eval(tlnp[idx], v0_k, v1_k);
                            let lev = order[idx];
                            write_interp_out(
                                &mut tile.out0,
                                &mut tile.out1,
                                out_base + lev,
                                val0,
                                val1,
                            );
                        }
                    }
                }
            }
        }
        tile.cursor[lj] = cur as u32;
    } else {
        let tgt_base = j * nout;
        let tp = &ctx.target_p[tgt_base..tgt_base + nout];
        let tlnp = &ctx.target_lnp[tgt_base..tgt_base + nout];

        // Bottom boundary (below lowest model full level k = nlev - 1)
        if k_glob == ctx.nlev - 1 {
            let pf_bot = pf_k.max(0.1);
            let psurf = ps_j.max(0.1);
            let ln_psurf = psurf.ln();
            let ln_pbot = pf_bot.ln();
            let zstzh = if matches!(ctx.mode, VerticalStreamInterpMode::Ppgeop { .. }) {
                ppsta_icao_point_with_tc(psurf, ln_psurf, ctx.icao_zp, ctx.thermo).1
            } else {
                0.0
            };
            for lev in 0..nout {
                let pt = tp[lev];
                if pt > pf_bot {
                    let lnp = tlnp[lev];
                    let (val0, val1) = eval_bottom_point(
                        ctx.mode,
                        pt,
                        lnp,
                        v0_k,
                        v1_k,
                        phi_k,
                        zfldf_k,
                        pf_bot,
                        psurf,
                        ln_psurf,
                        ln_pbot,
                        orog_j,
                        zstzh,
                        ctx.icao_zp,
                        ctx.thermo,
                    );
                    write_interp_out(&mut tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    tile.assigned[out_base + lev] = 1;
                }
            }
        }

        // Interior bracket [k_glob, k_glob + 1] (between current level and `prev` below)
        if k_glob < ctx.nlev - 1 && (ctx.has_prev || lk < ctx.chunk_levels - 1) {
            let p_lo = pf_k.max(0.1);
            let p_hi_bound = tile.prev_pf[lj].max(0.1);
            let mut prep_cache: Option<InteriorPrep> = None;
            for lev in 0..nout {
                if tile.assigned[out_base + lev] != 0 {
                    continue;
                }
                let pt = tp[lev];
                if pt > p_lo && pt <= p_hi_bound {
                    let prep = prep_cache
                        .get_or_insert_with(|| InteriorPrep::new(tile, lj, p_lo, p_b, ps_j, ctx));
                    let lnp = tlnp[lev];
                    let (val0, val1) = eval_interior_point(
                        ctx.mode,
                        pt,
                        lnp,
                        prep.p_lo,
                        prep.p_hi,
                        prep.lnp_lo,
                        prep.lnp_hi,
                        prep.denom,
                        prep.zgam,
                        prep.st_hi,
                        prep.st_lo,
                        v0_k,
                        v1_k,
                        prep.prev_v0_j,
                        prep.prev_v1_j,
                        dev_k,
                        prep.prev_zfldf_j,
                        orog_j,
                        ctx.icao_zp,
                        ctx.thermo,
                    );
                    write_interp_out(&mut tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    tile.assigned[out_base + lev] = 1;
                }
            }
        }

        // Top extrapolation / PPITPQ quadratic when reaching k = 0
        if k_glob == 0 {
            let p_top0 = pf_k.max(0.1);
            let (lnp0, st_0, zstzh) = prep_top_extrap(p_top0, ps_j, ctx);
            let ppuv_itpq = if matches!(ctx.mode, VerticalStreamInterpMode::Ppuv) && ctx.nlev >= 3 {
                PpuvItpqParams::from_tile(tile, lj, p_top0)
            } else {
                None
            };

            for lev in 0..nout {
                let pt = tp[lev];
                let lnp = tlnp[lev];
                if tile.assigned[out_base + lev] == 0 && pt <= p_top0 {
                    let (val0, val1) = eval_top_point(
                        ctx.mode,
                        pt,
                        lnp,
                        lnp0,
                        st_0,
                        zstzh,
                        v0_k,
                        v1_k,
                        dev_k,
                        zfldf_k,
                        orog_j,
                        ctx.icao_zp,
                        ctx.thermo,
                    );
                    write_interp_out(&mut tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    tile.assigned[out_base + lev] = 1;
                }
                if let Some(ref p) = ppuv_itpq {
                    if pt < p.top_pf1 {
                        let (val0, val1) = p.eval(lnp, v0_k, v1_k);
                        write_interp_out(
                            &mut tile.out0,
                            &mut tile.out1,
                            out_base + lev,
                            val0,
                            val1,
                        );
                    }
                }
            }
        }
    }

    tile.prev_pf[lj] = pf_k;
    tile.prev_v0[lj] = v0_k;
    if !tile.prev_v1.is_empty() {
        tile.prev_v1[lj] = if ctx.has_hydro { dev_k } else { v1_k };
    }
    if !tile.prev_zfldf.is_empty() {
        tile.prev_zfldf[lj] = zfldf_k;
    }
}

struct PpuvItpqParams {
    top_pf1: f64,
    x1: f64,
    x2: f64,
    x3: f64,
    zden1: f64,
    zden2: f64,
    u2: f64,
    v2: f64,
    u3: f64,
    v3: f64,
}

impl PpuvItpqParams {
    fn from_tile(tile: &InterpTile<'_>, lj: usize, p_top0: f64) -> Option<Self> {
        let top_pf1 = tile.top_pf_1[lj].max(0.1);
        let x1 = p_top0.ln();
        let x2 = top_pf1.ln();
        let x3 = tile.top_pf_2[lj].max(0.1).ln();
        if x2 > x1 && x3 > x2 {
            Some(Self {
                top_pf1,
                x1,
                x2,
                x3,
                zden1: (x2 - x1) * (x1 - x3),
                zden2: (x2 - x3) * (x1 - x3),
                u2: tile.top_v0_1[lj],
                v2: tile.top_v1_1[lj],
                u3: tile.top_v0_2[lj],
                v3: tile.top_v1_2[lj],
            })
        } else {
            None
        }
    }

    fn eval(&self, lnp: f64, v0_k: f64, v1_k: f64) -> (f64, f64) {
        let f1 = (lnp - self.x2) * (lnp - self.x3) / self.zden1;
        let f2 = (lnp - self.x1) * (lnp - self.x2) / self.zden2;
        let val0 = self.u2 + (self.u2 - v0_k) * f1 - (self.u2 - self.u3) * f2;
        let val1 = self.v2 + (self.v2 - v1_k) * f1 - (self.v2 - self.v3) * f2;
        (val0, val1)
    }
}

// ============================================================================
// StreamingOceanVerticalAccumulator (Conservative Depth, Depth Linear/PCHIP, Isopycnal)
// ============================================================================

/// Ocean vertical streaming mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OceanStreamMode {
    ConservativeDepth,
    Depth {
        method: OceanDepthMethod,
        extrapolate: OceanExtrapolateMode,
    },
    Isopycnal {
        eos: OceanEos,
        p_ref: f64,
        inversion_mode: IsopycnalInversionMode,
        extrapolate: OceanExtrapolateMode,
    },
}

/// Cross-chunk ocean vertical interpolation and conservative depth remapping accumulator.
#[derive(Debug, Clone)]
pub struct StreamingOceanVerticalAccumulator {
    ncol: usize,
    nlev: usize,
    nout: usize,
    mode: OceanStreamMode,
    positive_down: bool,
    bottom_depth: Option<Vec<f64>>,
    dst_coords: Vec<f64>,
    dst_is_1d: bool,
    seam: ChunkSeamState,
    num: Vec<f64>,
    den: Vec<f64>,
    out: Vec<f64>,
    assigned: Vec<u8>,
    /// Running surface-downward density envelope for `IsopycnalInversionMode::MonotoneEnvelope`
    /// and extreme wet boundary tracking for `Clamp` extrapolation.
    sigma_env: Vec<f64>,
    first_val: Vec<f64>,
    last_val: Vec<f64>,
    has_wet: Vec<u8>,
    /// Per-column 4-level rolling window `(z, v)` for exact online PCHIP derivatives.
    pchip_z: Vec<f64>,
    pchip_v: Vec<f64>,
    pchip_len: Vec<u8>,
    pchip_d_prev: Vec<f64>,
    input_itemsize: usize,
    consumed: bool,
}

impl StreamingOceanVerticalAccumulator {
    #[allow(clippy::too_many_arguments)]
    pub fn new<P: FullposFloat>(
        mode: OceanStreamMode,
        ncol: usize,
        nlev: usize,
        dst_coords: &[P],
        dst_is_1d: bool,
        nout: usize,
        bottom_depth: Option<&[f64]>,
        positive_down: bool,
        input_itemsize: usize,
    ) -> Result<Self> {
        if nlev == 0 || nout == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev and nout must be positive".to_string(),
            ));
        }
        let expected_dst = match mode {
            OceanStreamMode::ConservativeDepth => {
                if dst_is_1d {
                    nout + 1
                } else {
                    ncol * (nout + 1)
                }
            }
            _ => {
                if dst_is_1d {
                    nout
                } else {
                    ncol * nout
                }
            }
        };
        if dst_coords.len() != expected_dst {
            return Err(FullposError::DimensionMismatch {
                expected: format!("dst_coords len {expected_dst}"),
                actual: dst_coords.len().to_string(),
            });
        }
        if let Some(bd) = bottom_depth {
            if bd.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("bottom_depth len {ncol}"),
                    actual: bd.len().to_string(),
                });
            }
        }
        let overlap = match mode {
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Pchip,
                ..
            } => 3,
            _ => 1,
        };
        let n_fields = match mode {
            OceanStreamMode::Isopycnal { .. } => 2, // (tracer, sigma)
            _ => 1,
        };
        let track_done = matches!(
            mode,
            OceanStreamMode::Isopycnal {
                inversion_mode: IsopycnalInversionMode::FirstCrossing,
                ..
            }
        );
        let mut seam = ChunkSeamState::new(
            ncol,
            nlev,
            overlap,
            n_fields,
            StreamDirection::TopDown,
            track_done,
        )?;
        seam.fill_nan();
        let out_elems = ncol * nout;
        Ok(Self {
            ncol,
            nlev,
            nout,
            mode,
            positive_down,
            bottom_depth: bottom_depth.map(|b| b.to_vec()),
            dst_coords: dst_coords.iter().map(|v| v.to_f64()).collect(),
            dst_is_1d,
            seam,
            num: if matches!(mode, OceanStreamMode::ConservativeDepth) {
                vec![0.0; out_elems]
            } else {
                Vec::new()
            },
            den: if matches!(mode, OceanStreamMode::ConservativeDepth) {
                vec![0.0; out_elems]
            } else {
                Vec::new()
            },
            out: vec![f64::NAN; out_elems],
            assigned: vec![0; out_elems],
            sigma_env: vec![f64::NEG_INFINITY; ncol],
            first_val: vec![f64::NAN; ncol],
            last_val: vec![f64::NAN; ncol],
            has_wet: vec![0; ncol],
            pchip_z: if matches!(
                mode,
                OceanStreamMode::Depth {
                    method: OceanDepthMethod::Pchip,
                    ..
                }
            ) {
                vec![0.0; ncol * 4]
            } else {
                Vec::new()
            },
            pchip_v: if matches!(
                mode,
                OceanStreamMode::Depth {
                    method: OceanDepthMethod::Pchip,
                    ..
                }
            ) {
                vec![0.0; ncol * 4]
            } else {
                Vec::new()
            },
            pchip_len: if matches!(
                mode,
                OceanStreamMode::Depth {
                    method: OceanDepthMethod::Pchip,
                    ..
                }
            ) {
                vec![0; ncol]
            } else {
                Vec::new()
            },
            pchip_d_prev: if matches!(
                mode,
                OceanStreamMode::Depth {
                    method: OceanDepthMethod::Pchip,
                    ..
                }
            ) {
                vec![0.0; ncol]
            } else {
                Vec::new()
            },
            input_itemsize,
            consumed: false,
        })
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    pub fn nlev(&self) -> usize {
        self.nlev
    }

    pub fn nout(&self) -> usize {
        self.nout
    }

    /// Ingest top-down chunk `[k_start, k_stop)` for ocean conservative depth or depth/isopycnal interpolation.
    ///
    /// For `ConservativeDepth`, `coord_chunk` has `chunk_levels + 1` edges; for `Depth` / `Isopycnal`,
    /// `coord_chunk` has `chunk_levels` depths (or pressures/depths) and for `Isopycnal`, `sal_chunk` +
    /// `temp_chunk` compute `sigma_k` on the fly with `tracer_chunk` = `values`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: &[T],
        coord_chunk: &[P],
        coord_is_1d: bool,
        temp_chunk: Option<&[T]>,
        sal_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: (n_outer * n_inner).to_string(),
            });
        }
        if values_chunk.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("values_chunk len {}", self.ncol * chunk_levels),
                actual: values_chunk.len().to_string(),
            });
        }
        let exp_c_levs = if matches!(self.mode, OceanStreamMode::ConservativeDepth) {
            chunk_levels + 1
        } else {
            chunk_levels
        };
        let exp_c_len = if coord_is_1d {
            exp_c_levs
        } else {
            self.ncol * exp_c_levs
        };
        if coord_chunk.len() != exp_c_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("coord_chunk len {exp_c_len}"),
                actual: coord_chunk.len().to_string(),
            });
        }

        if matches!(self.mode, OceanStreamMode::Isopycnal { .. }) {
            let (Some(ts), Some(ss)) = (temp_chunk, sal_chunk) else {
                return Err(FullposError::InvalidArgument(
                    "Isopycnal streaming requires temperature and salinity chunks".to_string(),
                ));
            };
            if ts.len() != self.ncol * chunk_levels || ss.len() != self.ncol * chunk_levels {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("temp/sal chunk len {}", self.ncol * chunk_levels),
                    actual: format!("({}, {})", ts.len(), ss.len()),
                });
            }
        }
        if self.ncol == 0 {
            self.seam.commit_chunk_range(k_start, k_stop, 1)?;
            return Ok(());
        }

        self.update_chunk_inner(
            k_start,
            k_stop,
            &values_chunk,
            &coord_chunk,
            coord_is_1d,
            temp_chunk.as_ref().map(|s| s as &dyn FloatReader),
            sal_chunk.as_ref().map(|s| s as &dyn FloatReader),
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_inner(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: &dyn FloatReader,
        coord_chunk: &dyn FloatReader,
        coord_is_1d: bool,
        temp_chunk: Option<&dyn FloatReader>,
        sal_chunk: Option<&dyn FloatReader>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let chunk_levels = k_stop - k_start;
        let ncol = self.ncol;
        let nout = self.nout;
        let tile_w = stream_tile_cols().max(1);
        let use_par = should_parallelize(ncol * chunk_levels);
        let is_cons = matches!(self.mode, OceanStreamMode::ConservativeDepth);
        let coord_1d_buf = if coord_is_1d {
            let mut v = vec![
                0.0_f64;
                if is_cons {
                    chunk_levels + 1
                } else {
                    chunk_levels
                }
            ];
            coord_chunk.fill_f64(0, &mut v);
            v
        } else {
            Vec::new()
        };

        let Self {
            mode,
            positive_down,
            bottom_depth,
            dst_coords,
            dst_is_1d,
            seam,
            num,
            den,
            out,
            assigned,
            sigma_env,
            first_val,
            last_val,
            has_wet,
            pchip_z,
            pchip_v,
            pchip_len,
            pchip_d_prev,
            ..
        } = self;

        let sm = seam.split_mut();
        let prev_z = &mut sm.coord_seam[..ncol];
        let mut empty_f1: [f64; 0] = [];
        let f_stride = sm.overlap_levels * ncol;
        let (f0_all, f1_all) = if sm.n_fields >= 2 {
            sm.field_seams.split_at_mut(f_stride)
        } else {
            (&mut sm.field_seams[..], &mut empty_f1[..])
        };
        let prev_v = &mut f0_all[..ncol];
        let prev_s: &mut [f64] = if sm.n_fields >= 2 {
            &mut f1_all[..ncol]
        } else {
            &mut []
        };

        let ctx = OceanCtx {
            nout,
            k_start,
            mode: *mode,
            positive_down: *positive_down,
            bottom_depth: bottom_depth.as_deref(),
            dst_coords,
            dst_is_1d: *dst_is_1d,
        };

        if n_inner == 1 {
            let tiles = collect_ocean_tiles_1d(
                num,
                den,
                out,
                assigned,
                sigma_env,
                first_val,
                last_val,
                has_wet,
                pchip_z,
                pchip_v,
                pchip_len,
                pchip_d_prev,
                prev_z,
                prev_v,
                prev_s,
                nout,
                tile_w,
            );
            if use_par {
                tiles.into_par_iter().enumerate().for_each(|(t_idx, tile)| {
                    process_ocean_tile_1d(
                        t_idx,
                        tile,
                        tile_w,
                        chunk_levels,
                        is_cons,
                        coord_is_1d,
                        &coord_1d_buf,
                        values_chunk,
                        coord_chunk,
                        temp_chunk,
                        sal_chunk,
                        &ctx,
                    );
                });
            } else {
                for (t_idx, tile) in tiles.into_iter().enumerate() {
                    process_ocean_tile_1d(
                        t_idx,
                        tile,
                        tile_w,
                        chunk_levels,
                        is_cons,
                        coord_is_1d,
                        &coord_1d_buf,
                        values_chunk,
                        coord_chunk,
                        temp_chunk,
                        sal_chunk,
                        &ctx,
                    );
                }
            }
        } else {
            let tiles = collect_ocean_tiles_strided(
                num,
                den,
                out,
                assigned,
                sigma_env,
                first_val,
                last_val,
                has_wet,
                pchip_z,
                pchip_v,
                pchip_len,
                pchip_d_prev,
                prev_z,
                prev_v,
                prev_s,
                nout,
                n_outer,
                n_inner,
                tile_w,
            );
            if use_par {
                tiles.into_par_iter().for_each(|(o, ci_start, tile)| {
                    process_ocean_tile_strided(
                        o,
                        ci_start,
                        tile,
                        chunk_levels,
                        n_inner,
                        is_cons,
                        coord_is_1d,
                        &coord_1d_buf,
                        values_chunk,
                        coord_chunk,
                        temp_chunk,
                        sal_chunk,
                        &ctx,
                    );
                });
            } else {
                for (o, ci_start, tile) in tiles {
                    process_ocean_tile_strided(
                        o,
                        ci_start,
                        tile,
                        chunk_levels,
                        n_inner,
                        is_cons,
                        coord_is_1d,
                        &coord_1d_buf,
                        values_chunk,
                        coord_chunk,
                        temp_chunk,
                        sal_chunk,
                        &ctx,
                    );
                }
            }
        }

        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(())
    }
}

impl StreamingAccumulator for StreamingOceanVerticalAccumulator {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = ((self.num.len()
            + self.den.len()
            + self.out.len()
            + self.dst_coords.len()
            + self.sigma_env.len()
            + self.first_val.len()
            + self.last_val.len()
            + self.pchip_z.len()
            + self.pchip_v.len()
            + self.pchip_d_prev.len()
            + self.bottom_depth.as_ref().map_or(0, Vec::len)) as u64)
            * 8
            + (self.assigned.len() + self.has_wet.len() + self.pchip_len.len()) as u64
            + self.seam.memory_bytes();
        let n_in = match self.mode {
            OceanStreamMode::Isopycnal { .. } => 3_u64,
            _ => 1_u64,
        };
        let per_level_input_bytes = n_in
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (stream_tile_cols() as u64) * 16;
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
        let out_elems = self.ncol * self.nout;
        let is_cons = matches!(self.mode, OceanStreamMode::ConservativeDepth);
        let is_pchip = matches!(
            self.mode,
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Pchip,
                ..
            }
        );
        self.seam.reset();
        self.seam.fill_nan();
        reset_vec_with(&mut self.num, if is_cons { out_elems } else { 0 }, 0.0);
        reset_vec_with(&mut self.den, if is_cons { out_elems } else { 0 }, 0.0);
        reset_vec_with(&mut self.out, out_elems, f64::NAN);
        reset_vec_with(&mut self.assigned, out_elems, 0);
        reset_vec_with(&mut self.sigma_env, self.ncol, f64::NEG_INFINITY);
        reset_vec_with(&mut self.first_val, self.ncol, f64::NAN);
        reset_vec_with(&mut self.last_val, self.ncol, f64::NAN);
        reset_vec_with(&mut self.has_wet, self.ncol, 0);
        reset_vec_with(
            &mut self.pchip_z,
            if is_pchip { self.ncol * 4 } else { 0 },
            0.0,
        );
        reset_vec_with(
            &mut self.pchip_v,
            if is_pchip { self.ncol * 4 } else { 0 },
            0.0,
        );
        reset_vec_with(&mut self.pchip_len, if is_pchip { self.ncol } else { 0 }, 0);
        reset_vec_with(
            &mut self.pchip_d_prev,
            if is_pchip { self.ncol } else { 0 },
            0.0,
        );
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all ocean depth levels were ingested".to_string(),
            ));
        }
        let mut out = if matches!(self.mode, OceanStreamMode::ConservativeDepth) {
            self.num.clone()
        } else {
            self.out.clone()
        };
        let mut assigned = if matches!(self.mode, OceanStreamMode::ConservativeDepth) {
            Vec::new()
        } else {
            self.assigned.clone()
        };
        self.finalize_ocean_in_place(&mut out, &mut assigned, &self.den)?;
        Ok(out)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all ocean depth levels were ingested".to_string(),
            ));
        }
        let is_cons = matches!(self.mode, OceanStreamMode::ConservativeDepth);
        let mut out = if is_cons {
            std::mem::take(&mut self.num)
        } else {
            std::mem::take(&mut self.out)
        };
        let mut assigned = if is_cons {
            Vec::new()
        } else {
            std::mem::take(&mut self.assigned)
        };
        let den = std::mem::take(&mut self.den);
        self.finalize_ocean_in_place(&mut out, &mut assigned, &den)?;
        drop(den);
        drop(assigned);
        drop(std::mem::take(&mut self.num));
        drop(std::mem::take(&mut self.out));
        drop(std::mem::take(&mut self.assigned));
        drop(std::mem::take(&mut self.sigma_env));
        drop(std::mem::take(&mut self.first_val));
        drop(std::mem::take(&mut self.last_val));
        drop(std::mem::take(&mut self.has_wet));
        drop(std::mem::take(&mut self.pchip_z));
        drop(std::mem::take(&mut self.pchip_v));
        drop(std::mem::take(&mut self.pchip_len));
        drop(std::mem::take(&mut self.pchip_d_prev));
        self.consumed = true;
        Ok(out)
    }
}

impl StreamingOceanVerticalAccumulator {
    fn finalize_ocean_in_place(
        &self,
        out: &mut [f64],
        assigned: &mut [u8],
        den: &[f64],
    ) -> Result<()> {
        if self.ncol == 0 || self.nout == 0 {
            return Ok(());
        }
        let nout = self.nout;
        let tile_w = stream_tile_cols().max(1);
        let tile_out_elems = tile_w * nout;
        let use_par = should_parallelize(self.ncol * nout);

        if let OceanStreamMode::Depth {
            method: OceanDepthMethod::Pchip,
            ..
        } = self.mode
        {
            if use_par {
                out.par_chunks_mut(tile_out_elems)
                    .zip(assigned.par_chunks_mut(tile_out_elems))
                    .enumerate()
                    .for_each(|(t_idx, (out_tile, ass_tile))| {
                        self.finalize_ocean_pchip_tile(t_idx, tile_w, out_tile, ass_tile);
                    });
            } else {
                for (t_idx, (out_tile, ass_tile)) in out
                    .chunks_mut(tile_out_elems)
                    .zip(assigned.chunks_mut(tile_out_elems))
                    .enumerate()
                {
                    self.finalize_ocean_pchip_tile(t_idx, tile_w, out_tile, ass_tile);
                }
            }
        }
        match self.mode {
            OceanStreamMode::ConservativeDepth => {
                if use_par {
                    out.par_chunks_mut(tile_out_elems)
                        .zip(den.par_chunks(tile_out_elems))
                        .for_each(|(out_tile, den_tile)| {
                            finalize_ocean_cons_tile(out_tile, den_tile);
                        });
                } else {
                    for (out_tile, den_tile) in out
                        .chunks_mut(tile_out_elems)
                        .zip(den.chunks(tile_out_elems))
                    {
                        finalize_ocean_cons_tile(out_tile, den_tile);
                    }
                }
            }
            OceanStreamMode::Depth { extrapolate, .. }
            | OceanStreamMode::Isopycnal { extrapolate, .. } => {
                if extrapolate == OceanExtrapolateMode::Clamp {
                    let first_z = self.seam.coord_seam_slice(0)?;
                    if use_par {
                        out.par_chunks_mut(tile_out_elems)
                            .zip(assigned.par_chunks(tile_out_elems))
                            .enumerate()
                            .for_each(|(t_idx, (out_tile, ass_tile))| {
                                self.finalize_ocean_clamp_tile(
                                    t_idx, tile_w, first_z, out_tile, ass_tile,
                                );
                            });
                    } else {
                        for (t_idx, (out_tile, ass_tile)) in out
                            .chunks_mut(tile_out_elems)
                            .zip(assigned.chunks(tile_out_elems))
                            .enumerate()
                        {
                            self.finalize_ocean_clamp_tile(
                                t_idx, tile_w, first_z, out_tile, ass_tile,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn finalize_ocean_pchip_tile(
        &self,
        t_idx: usize,
        tile_w: usize,
        out_tile: &mut [f64],
        ass_tile: &mut [u8],
    ) {
        let nout = self.nout;
        let col_start = t_idx * tile_w;
        let tile_cols = out_tile.len() / nout;
        for lj in 0..tile_cols {
            let j = col_start + lj;
            let plen = self.pchip_len[j] as usize;
            let pbase = j * 4;
            let out_base = lj * nout;
            let dst_off = if self.dst_is_1d { 0 } else { j * nout };
            let b_depth = self.bottom_depth.as_ref().map(|b| b[j]);
            if plen == 2 {
                let x = &self.pchip_z[pbase..pbase + 2];
                let y = &self.pchip_v[pbase..pbase + 2];
                let slope = (y[1] - y[0]) / (x[1] - x[0]);
                emit_hermite_segment(
                    x[0],
                    x[1],
                    y[0],
                    y[1],
                    slope,
                    slope,
                    &self.dst_coords[dst_off..dst_off + nout],
                    b_depth,
                    self.positive_down,
                    &mut out_tile[out_base..out_base + nout],
                    &mut ass_tile[out_base..out_base + nout],
                );
            } else if plen >= 3 {
                let x = &self.pchip_z[pbase..pbase + plen];
                let y = &self.pchip_v[pbase..pbase + plen];
                let h_last = x[plen - 1] - x[plen - 2];
                let m_last = (y[plen - 1] - y[plen - 2]) / h_last;
                let h_pen = x[plen - 2] - x[plen - 3];
                let m_pen = (y[plen - 2] - y[plen - 3]) / h_pen;
                let d_pen = pchip_interior_slope(h_pen, h_last, m_pen, m_last);
                let d_last = pchip_edge_slope(h_last, h_pen, m_last, m_pen);
                emit_hermite_segment(
                    x[plen - 2],
                    x[plen - 1],
                    y[plen - 2],
                    y[plen - 1],
                    d_pen,
                    d_last,
                    &self.dst_coords[dst_off..dst_off + nout],
                    b_depth,
                    self.positive_down,
                    &mut out_tile[out_base..out_base + nout],
                    &mut ass_tile[out_base..out_base + nout],
                );
            }
        }
    }

    #[inline(never)]
    fn finalize_ocean_clamp_tile(
        &self,
        t_idx: usize,
        tile_w: usize,
        first_z: &[f64],
        out_tile: &mut [f64],
        ass_tile: &[u8],
    ) {
        let nout = self.nout;
        let col_start = t_idx * tile_w;
        let tile_cols = out_tile.len() / nout;
        for lj in 0..tile_cols {
            let j = col_start + lj;
            if self.has_wet[j] == 0 {
                continue;
            }
            let local_base = lj * nout;
            let global_base = j * nout;
            let fz = first_z[j];
            for m in 0..nout {
                if ass_tile[local_base + m] == 0 {
                    let target = self.dst_coords[if self.dst_is_1d { m } else { global_base + m }];
                    out_tile[local_base + m] = if self.positive_down && target <= fz {
                        self.first_val[j]
                    } else {
                        self.last_val[j]
                    };
                }
            }
        }
    }
}

#[inline(never)]
fn finalize_ocean_cons_tile(out_tile: &mut [f64], den_tile: &[f64]) {
    for (o, &d) in out_tile.iter_mut().zip(den_tile.iter()) {
        *o = if d > 0.0 { *o / d } else { f64::NAN };
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_ocean_tile_1d(
    t_idx: usize,
    mut tile: OceanTile<'_>,
    tile_w: usize,
    chunk_levels: usize,
    is_cons: bool,
    coord_is_1d: bool,
    coord_1d_buf: &[f64],
    values_chunk: &dyn FloatReader,
    coord_chunk: &dyn FloatReader,
    temp_chunk: Option<&dyn FloatReader>,
    sal_chunk: Option<&dyn FloatReader>,
    ctx: &OceanCtx<'_>,
) {
    let col_start = t_idx * tile_w;
    let tile_cols = tile.has_wet.len();
    let mut v_buf = TileF64Buf::new(chunk_levels);
    let mut c_buf = TileF64Buf::new(if !coord_is_1d {
        if is_cons {
            chunk_levels + 1
        } else {
            chunk_levels
        }
    } else {
        0
    });
    let mut t_buf = TileF64Buf::new(if temp_chunk.is_some() {
        chunk_levels
    } else {
        0
    });
    let mut s_buf = TileF64Buf::new(if sal_chunk.is_some() { chunk_levels } else { 0 });

    for lj in 0..tile_cols {
        let j = col_start + lj;
        let b_depth = ctx.bottom_depth.map(|b| b[j]);
        if let Some(h) = b_depth {
            if !h.is_finite() || (ctx.positive_down && h <= 0.0) {
                continue;
            }
        }
        let v_off = j * chunk_levels;
        let v_col = v_buf.as_mut_slice();
        values_chunk.fill_f64(v_off, v_col);
        let c_col = c_buf.as_mut_slice();
        if !c_col.is_empty() {
            let c_off = if is_cons {
                j * (chunk_levels + 1)
            } else {
                v_off
            };
            coord_chunk.fill_f64(c_off, c_col);
        }
        let t_col = t_buf.as_mut_slice();
        if let Some(tc) = temp_chunk {
            tc.fill_f64(v_off, t_col);
        }
        let s_col = s_buf.as_mut_slice();
        if let Some(sc) = sal_chunk {
            sc.fill_f64(v_off, s_col);
        }
        for lk in 0..chunk_levels {
            let val = v_col[lk];
            let (e0, e1, zk) = if is_cons {
                let c_src = if coord_is_1d {
                    coord_1d_buf
                } else {
                    &c_col[..]
                };
                (c_src[lk], c_src[lk + 1], 0.0)
            } else {
                let c_src = if coord_is_1d {
                    coord_1d_buf
                } else {
                    &c_col[..]
                };
                (0.0, 0.0, c_src[lk])
            };
            let tk = if t_col.is_empty() { 0.0 } else { t_col[lk] };
            let sk = if s_col.is_empty() { 0.0 } else { s_col[lk] };
            step_ocean_level(&mut tile, lj, j, lk, b_depth, val, e0, e1, zk, tk, sk, ctx);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_ocean_tile_strided(
    o: usize,
    ci_start: usize,
    mut tile: OceanTile<'_>,
    chunk_levels: usize,
    n_inner: usize,
    is_cons: bool,
    coord_is_1d: bool,
    coord_1d_buf: &[f64],
    values_chunk: &dyn FloatReader,
    coord_chunk: &dyn FloatReader,
    temp_chunk: Option<&dyn FloatReader>,
    sal_chunk: Option<&dyn FloatReader>,
    ctx: &OceanCtx<'_>,
) {
    let tile_cols = tile.has_wet.len();
    let row_col_start = o * n_inner + ci_start;
    let mut v_buf = TileF64Buf::new(tile_cols);
    let mut t_buf = TileF64Buf::new(if temp_chunk.is_some() { tile_cols } else { 0 });
    let mut s_buf = TileF64Buf::new(if sal_chunk.is_some() { tile_cols } else { 0 });
    let mut e0_buf = TileF64Buf::new(if !coord_is_1d && is_cons {
        tile_cols
    } else {
        0
    });
    let mut e1_buf = TileF64Buf::new(if !coord_is_1d && is_cons {
        tile_cols
    } else {
        0
    });
    let mut z_buf = TileF64Buf::new(if !coord_is_1d && !is_cons {
        tile_cols
    } else {
        0
    });

    for lk in 0..chunk_levels {
        let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
        let v_row = v_buf.as_mut_slice();
        values_chunk.fill_f64(row_off, v_row);
        let t_row = t_buf.as_mut_slice();
        if let Some(tc) = temp_chunk {
            tc.fill_f64(row_off, t_row);
        }
        let s_row = s_buf.as_mut_slice();
        if let Some(sc) = sal_chunk {
            sc.fill_f64(row_off, s_row);
        }
        let (e0_1d, e1_1d, z_1d) = if coord_is_1d {
            if is_cons {
                (coord_1d_buf[lk], coord_1d_buf[lk + 1], 0.0)
            } else {
                (0.0, 0.0, coord_1d_buf[lk])
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        let e0_row = e0_buf.as_mut_slice();
        let e1_row = e1_buf.as_mut_slice();
        let z_row = z_buf.as_mut_slice();
        if !coord_is_1d {
            if is_cons {
                let c0_off = (o * (chunk_levels + 1) + lk) * n_inner + ci_start;
                let c1_off = c0_off + n_inner;
                coord_chunk.fill_f64(c0_off, e0_row);
                coord_chunk.fill_f64(c1_off, e1_row);
            } else {
                coord_chunk.fill_f64(row_off, z_row);
            }
        }

        for lj in 0..tile_cols {
            let j = row_col_start + lj;
            let b_depth = ctx.bottom_depth.map(|b| b[j]);
            if let Some(h) = b_depth {
                if !h.is_finite() || (ctx.positive_down && h <= 0.0) {
                    continue;
                }
            }
            let val = v_row[lj];
            let (e0, e1, zk) = if coord_is_1d {
                (e0_1d, e1_1d, z_1d)
            } else if is_cons {
                (e0_row[lj], e1_row[lj], 0.0)
            } else {
                (0.0, 0.0, z_row[lj])
            };
            let tk = if t_row.is_empty() { 0.0 } else { t_row[lj] };
            let sk = if s_row.is_empty() { 0.0 } else { s_row[lj] };
            step_ocean_level(&mut tile, lj, j, lk, b_depth, val, e0, e1, zk, tk, sk, ctx);
        }
    }
}

struct OceanCtx<'a> {
    nout: usize,
    k_start: usize,
    mode: OceanStreamMode,
    positive_down: bool,
    bottom_depth: Option<&'a [f64]>,
    dst_coords: &'a [f64],
    dst_is_1d: bool,
}

struct OceanTile<'a> {
    num: &'a mut [f64],
    den: &'a mut [f64],
    out: &'a mut [f64],
    assigned: &'a mut [u8],
    sigma_env: &'a mut [f64],
    first_val: &'a mut [f64],
    last_val: &'a mut [f64],
    has_wet: &'a mut [u8],
    pchip_z: &'a mut [f64],
    pchip_v: &'a mut [f64],
    pchip_len: &'a mut [u8],
    pchip_d_prev: &'a mut [f64],
    prev_z: &'a mut [f64],
    prev_v: &'a mut [f64],
    prev_s: &'a mut [f64],
}

#[allow(clippy::too_many_arguments)]
fn collect_ocean_tiles_1d<'a>(
    num: &'a mut [f64],
    den: &'a mut [f64],
    out: &'a mut [f64],
    assigned: &'a mut [u8],
    sigma_env: &'a mut [f64],
    first_val: &'a mut [f64],
    last_val: &'a mut [f64],
    has_wet: &'a mut [u8],
    pchip_z: &'a mut [f64],
    pchip_v: &'a mut [f64],
    pchip_len: &'a mut [u8],
    pchip_d_prev: &'a mut [f64],
    prev_z: &'a mut [f64],
    prev_v: &'a mut [f64],
    prev_s: &'a mut [f64],
    nout: usize,
    tile_w: usize,
) -> Vec<OceanTile<'a>> {
    let mut tiles = Vec::with_capacity(has_wet.len().div_ceil(tile_w));
    let mut it_num = (!num.is_empty()).then(|| num.chunks_mut(tile_w * nout));
    let mut it_den = (!den.is_empty()).then(|| den.chunks_mut(tile_w * nout));
    let mut it_out = out.chunks_mut(tile_w * nout);
    let mut it_ass = assigned.chunks_mut(tile_w * nout);
    let mut it_sig = sigma_env.chunks_mut(tile_w);
    let mut it_fv = first_val.chunks_mut(tile_w);
    let mut it_lv = last_val.chunks_mut(tile_w);
    let mut it_hw = has_wet.chunks_mut(tile_w);
    let mut it_pz = (!pchip_z.is_empty()).then(|| pchip_z.chunks_mut(tile_w * 4));
    let mut it_pv = (!pchip_v.is_empty()).then(|| pchip_v.chunks_mut(tile_w * 4));
    let mut it_pl = (!pchip_len.is_empty()).then(|| pchip_len.chunks_mut(tile_w));
    let mut it_pd = (!pchip_d_prev.is_empty()).then(|| pchip_d_prev.chunks_mut(tile_w));
    let mut it_prz = prev_z.chunks_mut(tile_w);
    let mut it_prv = prev_v.chunks_mut(tile_w);
    let mut it_prs = (!prev_s.is_empty()).then(|| prev_s.chunks_mut(tile_w));

    while let (Some(o), Some(ass), Some(sig), Some(fv), Some(lv), Some(hw), Some(prz), Some(prv)) = (
        it_out.next(),
        it_ass.next(),
        it_sig.next(),
        it_fv.next(),
        it_lv.next(),
        it_hw.next(),
        it_prz.next(),
        it_prv.next(),
    ) {
        tiles.push(OceanTile {
            num: next_opt_chunk(&mut it_num),
            den: next_opt_chunk(&mut it_den),
            out: o,
            assigned: ass,
            sigma_env: sig,
            first_val: fv,
            last_val: lv,
            has_wet: hw,
            pchip_z: next_opt_chunk(&mut it_pz),
            pchip_v: next_opt_chunk(&mut it_pv),
            pchip_len: next_opt_chunk(&mut it_pl),
            pchip_d_prev: next_opt_chunk(&mut it_pd),
            prev_z: prz,
            prev_v: prv,
            prev_s: next_opt_chunk(&mut it_prs),
        });
    }
    tiles
}

#[allow(clippy::too_many_arguments)]
fn collect_ocean_tiles_strided<'a>(
    num: &'a mut [f64],
    den: &'a mut [f64],
    out: &'a mut [f64],
    assigned: &'a mut [u8],
    sigma_env: &'a mut [f64],
    first_val: &'a mut [f64],
    last_val: &'a mut [f64],
    has_wet: &'a mut [u8],
    pchip_z: &'a mut [f64],
    pchip_v: &'a mut [f64],
    pchip_len: &'a mut [u8],
    pchip_d_prev: &'a mut [f64],
    prev_z: &'a mut [f64],
    prev_v: &'a mut [f64],
    prev_s: &'a mut [f64],
    nout: usize,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<(usize, usize, OceanTile<'a>)> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut tiles = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_num = (!num.is_empty()).then(|| num.chunks_exact_mut(n_inner * nout));
    let mut r_den = (!den.is_empty()).then(|| den.chunks_exact_mut(n_inner * nout));
    let mut r_out = out.chunks_exact_mut(n_inner * nout);
    let mut r_ass = assigned.chunks_exact_mut(n_inner * nout);
    let mut r_sig = sigma_env.chunks_exact_mut(n_inner);
    let mut r_fv = first_val.chunks_exact_mut(n_inner);
    let mut r_lv = last_val.chunks_exact_mut(n_inner);
    let mut r_hw = has_wet.chunks_exact_mut(n_inner);
    let mut r_pz = (!pchip_z.is_empty()).then(|| pchip_z.chunks_exact_mut(n_inner * 4));
    let mut r_pv = (!pchip_v.is_empty()).then(|| pchip_v.chunks_exact_mut(n_inner * 4));
    let mut r_pl = (!pchip_len.is_empty()).then(|| pchip_len.chunks_exact_mut(n_inner));
    let mut r_pd = (!pchip_d_prev.is_empty()).then(|| pchip_d_prev.chunks_exact_mut(n_inner));
    let mut r_prz = prev_z.chunks_exact_mut(n_inner);
    let mut r_prv = prev_v.chunks_exact_mut(n_inner);
    let mut r_prs = (!prev_s.is_empty()).then(|| prev_s.chunks_exact_mut(n_inner));

    for o in 0..n_outer {
        let row_tiles = collect_ocean_tiles_1d(
            r_num.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            r_den.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            r_out.next().unwrap(),
            r_ass.next().unwrap(),
            r_sig.next().unwrap(),
            r_fv.next().unwrap(),
            r_lv.next().unwrap(),
            r_hw.next().unwrap(),
            r_pz.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            r_pv.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            r_pl.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            r_pd.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            r_prz.next().unwrap(),
            r_prv.next().unwrap(),
            r_prs.as_mut().map_or(&mut [], |r| r.next().unwrap()),
            nout,
            tile_w,
        );
        for (t_idx, tile) in row_tiles.into_iter().enumerate() {
            tiles.push((o, t_idx * tile_w, tile));
        }
    }
    tiles
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_ocean_level(
    tile: &mut OceanTile<'_>,
    lj: usize,
    j: usize,
    lk: usize,
    b_depth: Option<f64>,
    val: f64,
    e0: f64,
    e1: f64,
    zk: f64,
    tk: f64,
    sk: f64,
    ctx: &OceanCtx<'_>,
) {
    let nout = ctx.nout;
    let out_base = lj * nout;
    let dst_off = if ctx.dst_is_1d { 0 } else { j * nout };

    match ctx.mode {
        OceanStreamMode::ConservativeDepth => {
            if !val.is_finite() || !e0.is_finite() || !e1.is_finite() {
                return;
            }
            let (mut a, mut b) = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
            if let Some(h) = b_depth {
                if ctx.positive_down {
                    b = fmin_fast(b, h);
                } else {
                    let floor_z = if h > 0.0 { -h } else { h };
                    a = fmax_fast(a, floor_z);
                }
            }
            if b <= a {
                return;
            }
            let d_base = if ctx.dst_is_1d { 0 } else { j * (nout + 1) };
            for m in 0..nout {
                let d0 = ctx.dst_coords[d_base + m];
                let d1 = ctx.dst_coords[d_base + m + 1];
                let (mut da, mut db) = if d0 <= d1 { (d0, d1) } else { (d1, d0) };
                if let Some(h) = b_depth {
                    if ctx.positive_down {
                        db = fmin_fast(db, h);
                    } else {
                        let floor_z = if h > 0.0 { -h } else { h };
                        da = fmax_fast(da, floor_z);
                    }
                }
                let ov = fmin_fast(b, db) - fmax_fast(a, da);
                if ov > 0.0 {
                    tile.num[out_base + m] += val * ov;
                    tile.den[out_base + m] += ov;
                }
            }
        }
        OceanStreamMode::Depth { method, .. } => {
            let wet = zk.is_finite()
                && val.is_finite()
                && b_depth.map_or(true, |h| {
                    if ctx.positive_down {
                        zk <= h
                    } else {
                        zk >= if h > 0.0 { -h } else { h }
                    }
                });
            if !wet {
                return;
            }
            if tile.has_wet[lj] == 0 {
                tile.first_val[lj] = val;
                tile.has_wet[lj] = 1;
            }
            tile.last_val[lj] = val;

            if method == OceanDepthMethod::Linear {
                let pz = tile.prev_z[lj];
                let pv = tile.prev_v[lj];
                if pz.is_finite() && pv.is_finite() {
                    let (z_lo, z_hi) = if pz <= zk { (pz, zk) } else { (zk, pz) };
                    for m in 0..nout {
                        let zq = ctx.dst_coords[dst_off + m];
                        if let Some(h) = b_depth {
                            let below = if ctx.positive_down {
                                zq > h
                            } else {
                                zq < if h > 0.0 { -h } else { h }
                            };
                            if below {
                                continue;
                            }
                        }
                        if zq >= z_lo && zq <= z_hi && tile.assigned[out_base + m] == 0 {
                            let w = (zq - pz) / (zk - pz);
                            tile.out[out_base + m] = (1.0 - w) * pv + w * val;
                            tile.assigned[out_base + m] = 1;
                        }
                    }
                }
            } else {
                // PCHIP: 4-point rolling window `[0, 1, 2, 3]` emitting interior/edge Hermite segments
                let pbase = lj * 4;
                let mut plen = tile.pchip_len[lj] as usize;
                if plen == 4 {
                    for s in 0..3 {
                        tile.pchip_z[pbase + s] = tile.pchip_z[pbase + s + 1];
                        tile.pchip_v[pbase + s] = tile.pchip_v[pbase + s + 1];
                    }
                    plen = 3;
                }
                tile.pchip_z[pbase + plen] = zk;
                tile.pchip_v[pbase + plen] = val;
                plen += 1;
                tile.pchip_len[lj] = plen as u8;

                if plen == 3
                    && (tile.assigned[out_base..out_base + nout]
                        .iter()
                        .all(|&a| a == 0)
                        || tile.pchip_z[pbase].is_finite())
                {
                    let x = &tile.pchip_z[pbase..pbase + 3];
                    let y = &tile.pchip_v[pbase..pbase + 3];
                    if !tile.pchip_d_prev[lj].is_finite()
                        || tile.pchip_d_prev[lj] == 0.0 && ctx.k_start + lk <= 2
                    {
                        let h0 = x[1] - x[0];
                        let h1 = x[2] - x[1];
                        let m0 = (y[1] - y[0]) / h0;
                        let m1 = (y[2] - y[1]) / h1;
                        let d0 = pchip_edge_slope(h0, h1, m0, m1);
                        let d1 = pchip_interior_slope(h0, h1, m0, m1);
                        emit_hermite_segment(
                            x[0],
                            x[1],
                            y[0],
                            y[1],
                            d0,
                            d1,
                            &ctx.dst_coords[dst_off..dst_off + nout],
                            b_depth,
                            ctx.positive_down,
                            &mut tile.out[out_base..out_base + nout],
                            &mut tile.assigned[out_base..out_base + nout],
                        );
                        tile.pchip_d_prev[lj] = d1;
                    }
                } else if plen == 4 {
                    let x = &tile.pchip_z[pbase..pbase + 4];
                    let y = &tile.pchip_v[pbase..pbase + 4];
                    let h0 = x[1] - x[0];
                    let h1 = x[2] - x[1];
                    let h2 = x[3] - x[2];
                    let m0 = (y[1] - y[0]) / h0;
                    let m1 = (y[2] - y[1]) / h1;
                    let m2 = (y[3] - y[2]) / h2;
                    let d1 = pchip_interior_slope(h0, h1, m0, m1);
                    let d2 = pchip_interior_slope(h1, h2, m1, m2);
                    emit_hermite_segment(
                        x[1],
                        x[2],
                        y[1],
                        y[2],
                        d1,
                        d2,
                        &ctx.dst_coords[dst_off..dst_off + nout],
                        b_depth,
                        ctx.positive_down,
                        &mut tile.out[out_base..out_base + nout],
                        &mut tile.assigned[out_base..out_base + nout],
                    );
                    tile.pchip_d_prev[lj] = d2;
                }
            }
            tile.prev_z[lj] = zk;
            tile.prev_v[lj] = val;
        }
        OceanStreamMode::Isopycnal {
            eos,
            p_ref,
            inversion_mode,
            ..
        } => {
            let wet = zk.is_finite()
                && val.is_finite()
                && tk.is_finite()
                && sk.is_finite()
                && b_depth.map_or(true, |h| {
                    if ctx.positive_down {
                        zk <= h
                    } else {
                        zk >= if h > 0.0 { -h } else { h }
                    }
                });
            if !wet {
                return;
            }
            let sig_raw = ocean_potential_density_point(tk, sk, p_ref, eos, true);
            let sig_k = if inversion_mode == IsopycnalInversionMode::MonotoneEnvelope {
                let env = fmax_fast(tile.sigma_env[lj], sig_raw);
                tile.sigma_env[lj] = env;
                env
            } else {
                sig_raw
            };
            if tile.has_wet[lj] == 0 {
                tile.first_val[lj] = val;
                tile.has_wet[lj] = 1;
            }
            tile.last_val[lj] = val;

            let ps = tile.prev_s[lj];
            let pv = tile.prev_v[lj];
            if ps.is_finite() && pv.is_finite() {
                let (s_lo, s_hi) = if ps <= sig_k {
                    (ps, sig_k)
                } else {
                    (sig_k, ps)
                };
                for m in 0..nout {
                    let sq = ctx.dst_coords[dst_off + m];
                    if sq >= s_lo && sq <= s_hi {
                        let write = match inversion_mode {
                            IsopycnalInversionMode::FirstCrossing
                            | IsopycnalInversionMode::MonotoneEnvelope => {
                                tile.assigned[out_base + m] == 0
                            }
                            IsopycnalInversionMode::DeepestCrossing => true,
                        };
                        if write {
                            let w = if (sig_k - ps).abs() > 0.0 {
                                (sq - ps) / (sig_k - ps)
                            } else {
                                0.0
                            };
                            tile.out[out_base + m] = (1.0 - w) * pv + w * val;
                            tile.assigned[out_base + m] = 1;
                        }
                    }
                }
            }
            tile.prev_z[lj] = zk;
            tile.prev_v[lj] = val;
            tile.prev_s[lj] = sig_k;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_hermite_segment(
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    d0: f64,
    d1: f64,
    dst_coords: &[f64],
    b_depth: Option<f64>,
    positive_down: bool,
    out: &mut [f64],
    assigned: &mut [u8],
) {
    let (z_lo, z_hi) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    let h = x1 - x0;
    if h == 0.0 {
        return;
    }
    for (m, &zq) in dst_coords.iter().enumerate() {
        if assigned[m] != 0 {
            continue;
        }
        if let Some(bh) = b_depth {
            let below = if positive_down {
                zq > bh
            } else {
                zq < if bh > 0.0 { -bh } else { bh }
            };
            if below {
                continue;
            }
        }
        if zq >= z_lo && zq <= z_hi {
            out[m] = eval_hermite(x0, x1, y0, y1, d0, d1, zq);
            assigned[m] = 1;
        }
    }
}

#[cfg(test)]
mod ppgeop_parity_tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn assert_ppgeop_streaming_matches_mono(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: &[f64],
        t: &[f64],
        q: &[f64],
        tgt_1d: &[f64],
        target_is_1d: bool,
        chunks: &[(usize, usize)],
        label: &str,
    ) {
        let nlev = ak.len() - 1;
        let ncol = ps.len();
        let tc = ThermodynamicConstants::default();
        let tgt_arg = if target_is_1d {
            tgt_1d.to_vec()
        } else {
            tgt_1d.repeat(ncol)
        };
        let mono = crate::pp_chain::pressure_ppgeop_with_constants(
            t,
            Some(q),
            ncol,
            nlev,
            ak,
            bk,
            ps,
            orog,
            tgt_1d,
            false,
            &tc,
        )
        .expect("ppgeop mono");

        let mut acc = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppgeop { extrapolate: true },
            ak,
            bk,
            ps,
            Some(orog),
            &tgt_arg,
            target_is_1d,
            tgt_1d.len(),
            tc,
            8,
        )
        .expect("ppgeop acc");

        for &(ks, ke) in chunks {
            let cl = ke - ks;
            let mut t_c = vec![0.0_f64; ncol * cl];
            let mut q_c = vec![0.0_f64; ncol * cl];
            for j in 0..ncol {
                t_c[j * cl..(j + 1) * cl].copy_from_slice(&t[j * nlev + ks..j * nlev + ke]);
                q_c[j * cl..(j + 1) * cl].copy_from_slice(&q[j * nlev + ks..j * nlev + ke]);
            }
            acc.update_chunk(ks, ke, &t_c, Some(&q_c), ncol, 1)
                .expect("update");
        }
        let (got, _) = acc.finalize_with_consume(true).expect("finalize");
        let max_abs = got
            .iter()
            .zip(mono.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let mono_scale = mono.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);
        let max_rel = max_abs / mono_scale.max(1.0);
        assert!(
            max_abs <= 1e-9 && max_rel <= 1e-13,
            "{label}: max_abs={max_abs}, max_rel={max_rel}"
        );
    }

    #[test]
    fn streaming_ppgeop_moist_and_below_surface_matches_pp_chain() {
        let nlev = 12usize;
        let ncol = 4usize;
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        for k in 0..=nlev {
            let frac = k as f64 / nlev as f64;
            ak[k] = 20_000.0 * frac * (1.0 - frac);
            bk[k] = frac * frac;
        }
        let ps = vec![101_325.0, 99_500.0, 100_200.0, 97_800.0];
        let orog = vec![0.0, 1200.0, 500.0, 3200.0];
        let tgt_p = vec![500.0, 20_000.0, 50_000.0, 85_000.0, 102_500.0];
        let mut t = vec![0.0_f64; ncol * nlev];
        let mut q = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                let frac = k as f64 / (nlev - 1) as f64;
                t[j * nlev + k] = 215.0 + 78.0 * frac + (j as f64) * 1.5;
                q[j * nlev + k] = 1.0e-5 + 0.016 * frac.powi(2) * (1.0 + 0.1 * j as f64);
            }
        }
        assert_ppgeop_streaming_matches_mono(
            &ak,
            &bk,
            &ps,
            &orog,
            &t,
            &q,
            &tgt_p,
            true,
            &[(9usize, 12usize), (6, 9), (3, 6), (0, 3)],
            "ppgeop moist+below",
        );
    }

    #[test]
    fn streaming_ppgeop_exact_full_level_pressure_matches_pp_chain() {
        let nlev = 12usize;
        let ncol = 3usize;
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        for k in 0..=nlev {
            if k <= 4 {
                ak[k] = 2_000.0 * (k as f64);
                bk[k] = 0.0;
            } else {
                let s = (k - 4) as f64 / (nlev - 4) as f64;
                ak[k] = 8_000.0 * (1.0 - s);
                bk[k] = s;
            }
        }
        let ps = vec![101_325.0, 95_000.0, 88_000.0];
        let orog = vec![0.0, 450.0, 1800.0];
        let mut t = vec![0.0_f64; ncol * nlev];
        let mut q = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                let frac = k as f64 / (nlev - 1) as f64;
                t[j * nlev + k] = 212.0 + 80.0 * frac + 2.0 * (j as f64);
                q[j * nlev + k] = 1.0e-5 + 0.015 * frac.powi(2);
            }
        }
        let pf0_k0 = 0.5 * (ak[0] + ak[1]);
        let pf0_k2 = 0.5 * (ak[2] + ak[3]);
        let pf0_k3 = 0.5 * (ak[3] + ak[4]);
        let pf0_bot = 0.5 * ((ak[nlev - 1] + bk[nlev - 1] * ps[0]) + (ak[nlev] + bk[nlev] * ps[0]));
        let tgt_1d = vec![pf0_k0, pf0_k2, pf0_k3, pf0_bot];

        for target_is_1d in [true, false] {
            assert_ppgeop_streaming_matches_mono(
                &ak,
                &bk,
                &ps,
                &orog,
                &t,
                &q,
                &tgt_1d,
                target_is_1d,
                &[(8usize, 12usize), (4, 8), (0, 4)],
                &format!("exact full-level Ppgeop parity (target_is_1d={target_is_1d})"),
            );
        }
    }
}

//! Cross-chunk vertical remapping, interpolation, and ocean streaming accumulators:
//! - [`StreamingConservativeRemapAccumulator`]: 1st-order & 2nd/3rd-order PPM conservative
//!   pressure-thickness remapping across chunks `[k_start, k_stop)` using `ChunkSeamState`.
//! - [`StreamingVerticalInterpAccumulator`]: OpenIFS `PPQ`, `PPT`, `PPUV`, and `PPGEOP`
//!   cross-chunk interpolation using `ChunkSeamState` + `HydrostaticStreamState`.
//! - [`StreamingOceanVerticalAccumulator`]: ocean conservative depth, linear/PCHIP depth, and
//!   isopycnal cross-chunk streaming using `ChunkSeamState`.

use fullpos_core::constants::{RDTDZ1, TOPPRES};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::conservative_remap::{
    ConservativeRemapConfig, ConservativeRemapMethod, OutOfBoundsPolicy,
};
use crate::constants::{DefaultThermo, ThermoConstSource, ThermodynamicConstants};
use crate::ocean::{
    ocean_potential_density_point, IsopycnalInversionMode, OceanDepthMethod, OceanEos,
    OceanExtrapolateMode,
};
use crate::pp_chain::{ppsta_icao_point_with_tc, ppsta_point_with_tc};
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, reset_vec_with, ChunkSeamState,
    HydrostaticStreamState, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
    STREAM_TILE_COLS,
};

#[inline(always)]
fn fmin_fast(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn fclamp_fast(v: f64, lo: f64, hi: f64) -> f64 {
    fmin_fast(fmax_fast(v, lo), hi)
}

#[inline(always)]
fn ppm_sub_mean(ql: f64, dq: f64, q6: f64, xi0: f64, xi1: f64) -> f64 {
    ql + 0.5 * (xi0 + xi1) * (dq + q6) - (1.0 / 3.0) * q6 * (xi0 * xi0 + xi0 * xi1 + xi1 * xi1)
}

#[inline(always)]
fn ppm_cell_coeffs_local(
    is_seg_start: bool,
    is_seg_end: bool,
    q_c: f64,
    edge_l: f64,
    edge_r: f64,
    positive_definite: bool,
) -> (f64, f64, f64) {
    if is_seg_start || is_seg_end {
        return (q_c, 0.0, 0.0);
    }
    let mut ql = edge_l;
    let mut qr = edge_r;
    if positive_definite && q_c >= 0.0 {
        ql = fmax_fast(ql, 0.0);
        qr = fmax_fast(qr, 0.0);
    }
    let diff_r = qr - q_c;
    let diff_l = q_c - ql;
    if (diff_r > 0.0 && diff_l > 0.0) || (diff_r < 0.0 && diff_l < 0.0) {
        if diff_l.abs() > 2.0 * diff_r.abs() {
            ql = q_c - 2.0 * diff_r;
        } else if diff_r.abs() > 2.0 * diff_l.abs() {
            qr = q_c + 2.0 * diff_l;
        }
        if positive_definite && q_c >= 0.0 {
            ql = fmax_fast(ql, 0.0);
            qr = fmax_fast(qr, 0.0);
        }
        let dq = qr - ql;
        let q6 = 3.0 * ((q_c - ql) - (qr - q_c));
        (ql, dq, q6)
    } else {
        (q_c, 0.0, 0.0)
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

        let is_ppm = self.config.method == ConservativeRemapMethod::Ppm;
        let pos_def = self.config.positive_definite;
        let nout = self.nout;
        let nlev = self.nlev;

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if self.has_nan[j] != 0 {
                    continue;
                }
                let tgt_off = if self.tgt_is_1d { 0 } else { j * nout };
                let t_lo = &self.tgt_p_lo[tgt_off..tgt_off + nout];
                let t_hi = &self.tgt_p_hi[tgt_off..tgt_off + nout];
                let out_base = j * nout;

                for lk in 0..chunk_levels {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let qv = q_chunk[idx].to_f64();
                    if !qv.is_finite() {
                        self.has_nan[j] = 1;
                        break;
                    }
                    let (a, b) = if is_hybrid {
                        let ps_j = self.ps[j];
                        let p0 = self.src_ak[k_glob] + self.src_bk[k_glob] * ps_j;
                        let p1 = self.src_ak[k_glob + 1] + self.src_bk[k_glob + 1] * ps_j;
                        if p0 <= p1 {
                            (p0, p1)
                        } else {
                            (p1, p0)
                        }
                    } else if !self.src_p_half_1d.is_empty() {
                        let p0 = self.src_p_half_1d[k_glob];
                        let p1 = self.src_p_half_1d[k_glob + 1];
                        if p0 <= p1 {
                            (p0, p1)
                        } else {
                            (p1, p0)
                        }
                    } else {
                        let p_s = src_p_half_chunk.unwrap();
                        let (p0, p1) = if p_is_1d {
                            (p_s[lk].to_f64(), p_s[lk + 1].to_f64())
                        } else if n_inner == 1 {
                            let off = j * (chunk_levels + 1) + lk;
                            (p_s[off].to_f64(), p_s[off + 1].to_f64())
                        } else {
                            let off = (o * (chunk_levels + 1) + lk) * n_inner + ci;
                            (p_s[off].to_f64(), p_s[off + n_inner].to_f64())
                        };
                        if p0 <= p1 {
                            (p0, p1)
                        } else {
                            (p1, p0)
                        }
                    };

                    if a < self.p_top_col[j] {
                        self.p_top_col[j] = a;
                        self.q_top[j] = qv;
                    }
                    if b > self.p_bot_col[j] {
                        self.p_bot_col[j] = b;
                        self.q_bot[j] = qv;
                    }

                    if !is_ppm {
                        accumulate_pwc_cell(
                            a,
                            b,
                            qv,
                            t_lo,
                            t_hi,
                            &mut self.num[out_base..out_base + nout],
                            &mut self.den[out_base..out_base + nout],
                        );
                    } else {
                        // Push into 5-cell rolling window `[0..ring_len]` for column `j`.
                        let rbase = j * 5;
                        let mut rlen = self.ring_len[j] as usize;
                        if rlen == 5 {
                            for s in 0..4 {
                                self.ring_p_lo[rbase + s] = self.ring_p_lo[rbase + s + 1];
                                self.ring_p_hi[rbase + s] = self.ring_p_hi[rbase + s + 1];
                                self.ring_q[rbase + s] = self.ring_q[rbase + s + 1];
                            }
                            rlen = 4;
                        }
                        self.ring_p_lo[rbase + rlen] = a;
                        self.ring_p_hi[rbase + rlen] = b;
                        self.ring_q[rbase + rlen] = qv;
                        rlen += 1;
                        self.ring_len[j] = rlen as u8;

                        // Emit cells whose 5-point right-lookahead (`k + 2`) is now ready.
                        if k_glob == 2 && nlev >= 3 {
                            // Emit k=0 (needs 0,1,2) when k=2 arrives
                            emit_ppm_from_window(
                                &self.ring_p_lo[rbase..rbase + rlen],
                                &self.ring_p_hi[rbase..rbase + rlen],
                                &self.ring_q[rbase..rbase + rlen],
                                0,
                                true,
                                false,
                                pos_def,
                                t_lo,
                                t_hi,
                                &mut self.num[out_base..out_base + nout],
                                &mut self.den[out_base..out_base + nout],
                            );
                        }
                        if k_glob == 3 && nlev >= 4 {
                            // Emit k=1 (needs 0,1,2,3)
                            emit_ppm_from_window(
                                &self.ring_p_lo[rbase..rbase + rlen],
                                &self.ring_p_hi[rbase..rbase + rlen],
                                &self.ring_q[rbase..rbase + rlen],
                                1,
                                false,
                                false,
                                pos_def,
                                t_lo,
                                t_hi,
                                &mut self.num[out_base..out_base + nout],
                                &mut self.den[out_base..out_base + nout],
                            );
                        }
                        if k_glob >= 4 {
                            // Emit center cell index 2 (needs 0,1,2,3,4)
                            emit_ppm_from_window(
                                &self.ring_p_lo[rbase..rbase + rlen],
                                &self.ring_p_hi[rbase..rbase + rlen],
                                &self.ring_q[rbase..rbase + rlen],
                                2,
                                false,
                                false,
                                pos_def,
                                t_lo,
                                t_hi,
                                &mut self.num[out_base..out_base + nout],
                                &mut self.den[out_base..out_base + nout],
                            );
                        }
                    }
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
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 32;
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
        let nout = self.nout;
        let nlev = self.nlev;
        let is_ppm = self.config.method == ConservativeRemapMethod::Ppm;
        let pos_def = self.config.positive_definite;

        for j in 0..self.ncol {
            let out_base = j * nout;
            if self.has_nan[j] != 0 {
                num[out_base..out_base + nout].fill(f64::NAN);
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
                        &mut num[out_base..out_base + nout],
                        &mut den[out_base..out_base + nout],
                    );
                } else if nlev == 2 {
                    for idx in 0..2 {
                        accumulate_pwc_cell(
                            plo[idx],
                            phi[idx],
                            rq[idx],
                            t_lo,
                            t_hi,
                            &mut num[out_base..out_base + nout],
                            &mut den[out_base..out_base + nout],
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
                        &mut num[out_base..out_base + nout],
                        &mut den[out_base..out_base + nout],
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
                        &mut num[out_base..out_base + nout],
                        &mut den[out_base..out_base + nout],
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
                        &mut num[out_base..out_base + nout],
                        &mut den[out_base..out_base + nout],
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
                        &mut num[out_base..out_base + nout],
                        &mut den[out_base..out_base + nout],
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
                let ov_den = den[out_base + m];
                let val = match self.config.out_of_bounds {
                    OutOfBoundsPolicy::Nan => {
                        if ta < p_top - tol || tb > p_bot + tol || ov_den <= 0.0 {
                            f64::NAN
                        } else {
                            num[out_base + m] / ov_den
                        }
                    }
                    OutOfBoundsPolicy::Renormalize => {
                        if ov_den > 0.0 {
                            num[out_base + m] / ov_den
                        } else {
                            f64::NAN
                        }
                    }
                    OutOfBoundsPolicy::Clamp => {
                        let top_part = fmax_fast(fmin_fast(tb, p_top) - ta, 0.0) * self.q_top[j];
                        let bot_part = fmax_fast(tb - fmax_fast(ta, p_bot), 0.0) * self.q_bot[j];
                        (num[out_base + m] + top_part + bot_part) / tdp
                    }
                };
                num[out_base + m] = if pos_def && val.is_finite() {
                    fmax_fast(val, 0.0)
                } else {
                    val
                };
            }
            if self.tgt_reversed {
                num[out_base..out_base + nout].reverse();
            }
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

#[inline]
fn cw_slope_at(dp: &[f64], q: &[f64], k: usize) -> f64 {
    if k == 0 || k + 1 >= dp.len() {
        return 0.0;
    }
    let hm = dp[k - 1];
    let hc = dp[k];
    let hp = dp[k + 1];
    let dq_p = q[k + 1] - q[k];
    let dq_m = q[k] - q[k - 1];
    let same_sign = (dq_p > 0.0 && dq_m > 0.0) || (dq_p < 0.0 && dq_m < 0.0);
    if !same_sign {
        return 0.0;
    }
    let dq = (hc / (hm + hc + hp))
        * (((2.0 * hm + hc) / (hc + hp)) * dq_p + ((hc + 2.0 * hp) / (hm + hc)) * dq_m);
    let limit = 2.0 * fmin_fast(dq_m.abs(), dq_p.abs());
    fmin_fast(dq.abs(), limit).copysign(dq)
}

#[inline]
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
        // Near-top interface edge[1]
        let h0 = dp[0];
        let h1 = dp[1];
        let lin01 = (h1 / (h0 + h1)) * q[0] + (h0 / (h0 + h1)) * q[1];
        let dm1 = cw_slope_at(dp, q, 1);
        let e1_raw =
            (h1 / (2.0 * h0 + h1)) * lin01 + ((2.0 * h0) / (2.0 * h0 + h1)) * (q[1] - 0.5 * dm1);
        return fclamp_fast(e1_raw, fmin_fast(q[0], q[1]), fmax_fast(q[0], q[1]));
    }
    if k + 2 == n {
        // Near-bottom interface edge[n - 1]
        let hm2 = dp[k];
        let hm1 = dp[k + 1];
        let lin_last = (hm1 / (hm2 + hm1)) * q[k] + (hm2 / (hm2 + hm1)) * q[k + 1];
        let dm_k = cw_slope_at(dp, q, k);
        let e_last = (hm2 / (hm2 + 2.0 * hm1)) * lin_last
            + ((2.0 * hm1) / (hm2 + 2.0 * hm1)) * (q[k] + 0.5 * dm_k);
        return fclamp_fast(e_last, fmin_fast(q[k], q[k + 1]), fmax_fast(q[k], q[k + 1]));
    }
    // Interior 4-cell cubic interface edge[k + 1]
    let h_k = dp[k];
    let h_kp1 = dp[k + 1];
    let h_left = dp[k - 1] + h_k;
    let h_mid = h_k + h_kp1;
    let h_right = h_kp1 + dp[k + 2];
    let h4 = h_left + h_right;
    let ratio_k = h_k / h_mid;
    let a_l = h_left / (2.0 * h_k + h_kp1);
    let a_r = h_right / (2.0 * h_kp1 + h_k);
    let u_l = a_l * (h_kp1 / h4);
    let u_r = a_r * (h_kp1 / h4);
    let v_l = a_l * (h_k / h4);
    let dm_k = cw_slope_at(dp, q, k);
    let dm_kp1 = cw_slope_at(dp, q, k + 1);
    let qk = q[k];
    let qkp1 = q[k + 1];
    let dq = qkp1 - qk;
    let val = qk + (ratio_k + 2.0 * ratio_k * (u_l - u_r)) * dq - v_l * dm_kp1 + u_r * dm_k;
    fclamp_fast(val, fmin_fast(qk, qkp1), fmax_fast(qk, qkp1))
}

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
        ppm_cell_coeffs_local(false, false, q[idx], edge_l, edge_r, positive_definite)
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
    target_is_1d: bool,
    hydro: Option<HydrostaticStreamState>,
    seam: ChunkSeamState,
    constants: ThermodynamicConstants,
    out0: Vec<f64>,
    out1: Vec<f64>,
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
        let orog_vec = match orog {
            Some(o) => {
                if o.len() != ncol {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("orog len {ncol}"),
                        actual: o.len().to_string(),
                    });
                }
                o.to_vec()
            }
            None => vec![0.0_f64; ncol],
        };
        let dir = match mode {
            VerticalStreamInterpMode::Ppgeop { .. } => StreamDirection::BottomUp,
            _ => StreamDirection::BottomUp,
        };
        let hydro = if matches!(mode, VerticalStreamInterpMode::Ppgeop { .. }) {
            Some(HydrostaticStreamState::new_hybrid(
                ak,
                bk,
                ps,
                Some(&orog_vec),
                constants,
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
        let seam = ChunkSeamState::new(ncol, nlev, 3, n_fields, dir, false)?.with_half_seam();
        let out_len = ncol * nout;
        let need_out1 = matches!(mode, VerticalStreamInterpMode::Ppuv);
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
            target_is_1d,
            hydro,
            seam,
            constants,
            out0: vec![f64::NAN; out_len],
            out1: if need_out1 {
                vec![f64::NAN; out_len]
            } else {
                Vec::new()
            },
            assigned: vec![0; out_len],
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
        if self.constants.is_default() {
            self.update_chunk_impl(
                k_start,
                k_stop,
                f0_chunk,
                f1_chunk,
                n_outer,
                n_inner,
                DefaultThermo,
            )
        } else {
            let custom = self.constants.into_custom()?;
            self.update_chunk_impl(
                k_start, k_stop, f0_chunk, f1_chunk, n_outer, n_inner, custom,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_impl<T: FullposFloat, C: ThermoConstSource>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        f0_chunk: &[T],
        f1_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
        thermo: C,
    ) -> Result<()> {
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let ncol = self.ncol;
        let nlev = self.nlev;
        let nout = self.nout;
        let has_prev = self.seam.populated_levels > 0;
        let has_hydro = self.hydro.is_some();

        let Self {
            mode,
            ak,
            bk,
            ps,
            orog,
            target_p,
            target_lnp,
            target_is_1d,
            hydro,
            seam,
            out0,
            out1,
            assigned,
            ..
        } = self;

        if let Some(ref mut h) = hydro {
            h.validate_chunk_range(k_start, k_stop)?;
        }
        let mut empty_phi: [f64; 0] = [];
        let phi_half_slice: &mut [f64] = match hydro {
            Some(ref mut h) => h.update_parts_mut().phi_half,
            None => &mut empty_phi,
        };

        let sm = seam.split_mut();
        let (prev_pf, rest_c) = sm.coord_seam.split_at_mut(ncol);
        let (top_pf_1, top_pf_2) = rest_c.split_at_mut(ncol);
        let (prev_ph, rest_h) = sm.half_seam.split_at_mut(ncol);
        let (prev_zfldf, zfldh) = rest_h.split_at_mut(ncol);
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

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                let ps_j = ps[j];
                let orog_j = orog[j];
                let tgt_base = if *target_is_1d { 0 } else { j * nout };
                let out_base = j * nout;

                // Bottom-up lk = chunk_levels - 1 down to 0
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let p_t = ak[k_glob] + bk[k_glob] * ps_j;
                    let p_b = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                    let pf_k = 0.5 * (p_t + p_b);
                    let v0_k = f0_chunk[idx].to_f64();
                    let v1_k = f1_chunk.map_or(0.0, |s| s[idx].to_f64());

                    let (phi_k, dev_k, zfldf_k) = if has_hydro {
                        let (lnpr, alph) = eval_gphpre_layer_fast(
                            p_t,
                            p_b,
                            k_glob == 0,
                            ak[0] + bk[0] * ps_j <= TOPPRES,
                        );
                        let r_moist = if f1_chunk.is_some() {
                            thermo.r_moist(v1_k)
                        } else {
                            thermo.rd()
                        };
                        let rt = r_moist * v0_k;
                        let pk = phi_half_slice[j] + alph * rt;
                        phi_half_slice[j] += rt * lnpr;
                        let lnp_k = pf_k.max(0.1).ln();
                        let (st_t_k, _) = ppsta_icao_point_with_tc(pf_k.max(0.1), lnp_k, thermo);
                        let dk = v0_k - st_t_k;
                        let rt_dep = thermo.rd() * dk;
                        let zfk = zfldh[j] + alph * rt_dep;
                        zfldh[j] += lnpr * rt_dep;
                        (pk, dk, zfk)
                    } else {
                        (0.0, 0.0, 0.0)
                    };

                    if k_glob == 1 {
                        top_pf_1[j] = pf_k;
                        top_v0_1[j] = v0_k;
                        if !top_v1_1.is_empty() {
                            top_v1_1[j] = v1_k;
                        }
                    } else if k_glob == 2 {
                        top_pf_2[j] = pf_k;
                        top_v0_2[j] = v0_k;
                        if !top_v1_2.is_empty() {
                            top_v1_2[j] = v1_k;
                        }
                    }

                    // Bottom boundary (below lowest model full level k = nlev - 1)
                    if k_glob == nlev - 1 {
                        let pf_bot = pf_k.max(0.1);
                        let psurf = ps_j.max(0.1);
                        let ln_psurf = psurf.ln();
                        let ln_pbot = pf_bot.ln();
                        for lev in 0..nout {
                            let pt = target_p[tgt_base + lev];
                            let lnp = target_lnp[tgt_base + lev];
                            if pt > pf_bot {
                                let (val0, val1) = match *mode {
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
                                        let (_, zstzh) =
                                            ppsta_icao_point_with_tc(psurf, ln_psurf, thermo);
                                        let v = if pt <= psurf {
                                            let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
                                            let (_, zstzp) =
                                                ppsta_icao_point_with_tc(pt, lnp, thermo);
                                            orog_j - zstzh + zstzp + zxx * zfldf_k
                                        } else if extrapolate {
                                            let ztx = 290.5;
                                            let zty = 255.0;
                                            let zdtdzsg = -RDTDZ1 / thermo.g();
                                            let ztstar = if v0_k < zty {
                                                0.5 * (zty + v0_k)
                                            } else if v0_k < ztx {
                                                v0_k
                                            } else {
                                                0.5 * (ztx + v0_k)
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
                                            orog_j
                                                - thermo.rd()
                                                    * ztstar
                                                    * zlnprt
                                                    * (1.0 + zalflpr * (0.5 + zalflpr / 6.0))
                                        } else {
                                            phi_k
                                        };
                                        (v, 0.0)
                                    }
                                };
                                out0[out_base + lev] = val0;
                                if !out1.is_empty() {
                                    out1[out_base + lev] = val1;
                                }
                                assigned[out_base + lev] = 1;
                            }
                        }
                    }

                    // Interior bracket [k_glob, k_glob + 1] (between current level and `prev` below)
                    if k_glob < nlev - 1 && (has_prev || lk < chunk_levels - 1) {
                        let p_lo = pf_k.max(0.1);
                        let p_hi = prev_pf[j].max(0.1);
                        let lnp_lo = p_lo.ln();
                        let lnp_hi = p_hi.ln();
                        for lev in 0..nout {
                            if assigned[out_base + lev] != 0 {
                                continue;
                            }
                            let pt = target_p[tgt_base + lev];
                            let lnp = target_lnp[tgt_base + lev];
                            if pt >= p_lo && pt <= p_hi {
                                let (val0, val1) = match *mode {
                                    VerticalStreamInterpMode::Ppq => {
                                        let w = (pt - p_hi) / (p_lo - p_hi);
                                        (prev_v0[j] + w * (v0_k - prev_v0[j]), 0.0)
                                    }
                                    VerticalStreamInterpMode::Ppuv => {
                                        let w = (lnp - lnp_hi) / (lnp_lo - lnp_hi);
                                        (
                                            prev_v0[j] + w * (v0_k - prev_v0[j]),
                                            prev_v1[j] + w * (v1_k - prev_v1[j]),
                                        )
                                    }
                                    VerticalStreamInterpMode::Ppt { .. } => {
                                        let (st_hi, _) = ppsta_point_with_tc(p_hi, lnp_hi, thermo);
                                        let (st_lo, _) = ppsta_point_with_tc(p_lo, lnp_lo, thermo);
                                        let (st_t, _) = ppsta_point_with_tc(pt, lnp, thermo);
                                        let dev_hi = prev_v0[j] - st_hi;
                                        let dev_lo = v0_k - st_lo;
                                        let lnh = p_b.max(0.1).ln();
                                        let denom = lnp_hi - lnp_lo;
                                        let zxx = (lnp_hi - lnp) / denom;
                                        let zgam = (lnp_lo + lnp_hi - 2.0 * lnh) / denom;
                                        let t_val = st_t
                                            + dev_hi
                                            + (dev_lo - dev_hi)
                                                * (zxx + 3.0 * zgam * zxx * (zxx - 1.0));
                                        (t_val, 0.0)
                                    }
                                    VerticalStreamInterpMode::Ppgeop { .. } => {
                                        let psurf = ps_j.max(0.1);
                                        let (_, zstzh) =
                                            ppsta_icao_point_with_tc(psurf, psurf.ln(), thermo);
                                        let lnh = p_b.max(0.1).ln();
                                        let denom = lnp_hi - lnp_lo;
                                        let zxx = if denom == 0.0 {
                                            0.0
                                        } else {
                                            (lnp_hi - lnp) / denom
                                        };
                                        let zgam = if denom == 0.0 {
                                            0.0
                                        } else {
                                            (lnp_lo + lnp_hi - 2.0 * lnh) / denom
                                        };
                                        let zval = (0.5 + zgam * (zxx - 1.5)) * zxx;
                                        let sttf_hi = thermo.rd() * prev_v1[j];
                                        let sttf_lo = thermo.rd() * dev_k;
                                        let dep = prev_zfldf[j]
                                            + (lnp_hi - lnp)
                                                * (sttf_hi + (sttf_lo - sttf_hi) * zval);
                                        let (_, zstzp) = ppsta_icao_point_with_tc(pt, lnp, thermo);
                                        (orog_j - zstzh + zstzp + dep, 0.0)
                                    }
                                };
                                out0[out_base + lev] = val0;
                                if !out1.is_empty() {
                                    out1[out_base + lev] = val1;
                                }
                                assigned[out_base + lev] = 1;
                            }
                        }
                    }

                    // Top extrapolation / PPITPQ quadratic when reaching k = 0
                    if k_glob == 0 {
                        let p_top0 = pf_k.max(0.1);
                        let lnp0 = p_top0.ln();
                        for lev in 0..nout {
                            let pt = target_p[tgt_base + lev];
                            let lnp = target_lnp[tgt_base + lev];
                            if pt < p_top0 {
                                let (val0, val1) = match *mode {
                                    VerticalStreamInterpMode::Ppq => (v0_k, 0.0),
                                    VerticalStreamInterpMode::Ppuv => (v0_k, v1_k),
                                    VerticalStreamInterpMode::Ppt { .. } => {
                                        let (st_t, _) = ppsta_point_with_tc(pt, lnp, thermo);
                                        let (st_0, _) = ppsta_point_with_tc(p_top0, lnp0, thermo);
                                        (st_t + (v0_k - st_0), 0.0)
                                    }
                                    VerticalStreamInterpMode::Ppgeop { .. } => {
                                        let psurf = ps_j.max(0.1);
                                        let (_, zstzh) =
                                            ppsta_icao_point_with_tc(psurf, psurf.ln(), thermo);
                                        let (_, zstzp) = ppsta_icao_point_with_tc(pt, lnp, thermo);
                                        let dep = zfldf_k + (lnp0 - lnp) * thermo.rd() * dev_k;
                                        (orog_j - zstzh + zstzp + dep, 0.0)
                                    }
                                };
                                out0[out_base + lev] = val0;
                                if !out1.is_empty() {
                                    out1[out_base + lev] = val1;
                                }
                                assigned[out_base + lev] = 1;
                            }
                            if matches!(*mode, VerticalStreamInterpMode::Ppuv)
                                && nlev >= 2
                                && pt < top_pf_1[j].max(0.1)
                            {
                                let x1 = pf_k.max(0.1).ln();
                                let x2 = top_pf_1[j].max(0.1).ln();
                                let x3 = if nlev >= 3 {
                                    top_pf_2[j].max(0.1).ln()
                                } else {
                                    x2
                                };
                                if nlev >= 3 && x2 > x1 && x3 > x2 {
                                    let zden1 = (x2 - x1) * (x1 - x3);
                                    let zden2 = (x2 - x3) * (x1 - x3);
                                    let u2 = top_v0_1[j];
                                    let v2 = top_v1_1[j];
                                    out0[out_base + lev] = u2
                                        + (u2 - v0_k) * (lnp - x2) * (lnp - x3) / zden1
                                        - (u2 - top_v0_2[j]) * (lnp - x1) * (lnp - x2) / zden2;
                                    out1[out_base + lev] = v2
                                        + (v2 - v1_k) * (lnp - x2) * (lnp - x3) / zden1
                                        - (v2 - top_v1_2[j]) * (lnp - x1) * (lnp - x2) / zden2;
                                }
                            }
                        }
                    }

                    prev_pf[j] = pf_k;
                    prev_v0[j] = v0_k;
                    if !prev_v1.is_empty() {
                        prev_v1[j] = if matches!(*mode, VerticalStreamInterpMode::Ppgeop { .. }) {
                            dev_k
                        } else {
                            v1_k
                        };
                    }
                    prev_ph[j] = p_t;
                    prev_zfldf[j] = zfldf_k;
                }
            }
        }

        if let Some(ref mut h) = hydro {
            h.commit_chunk_range(k_start, k_stop)?;
        }
        seam.commit_chunk_range(k_start, k_stop, 3)?;
        Ok(())
    }
}

impl StreamingAccumulator for StreamingVerticalInterpAccumulator {
    type Output = (Vec<f64>, Option<Vec<f64>>);

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let mut state_bytes = ((self.out0.len()
            + self.out1.len()
            + self.target_p.len()
            + self.target_lnp.len()
            + self.ps.len()
            + self.orog.len()) as u64)
            * 8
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
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 32;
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
        reset_vec_with(&mut self.out0, out_len, f64::NAN);
        reset_vec_with(
            &mut self.out1,
            if need_out1 { out_len } else { 0 },
            f64::NAN,
        );
        reset_vec_with(&mut self.assigned, out_len, 0);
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
            Some(self.out1.clone())
        };
        Ok((self.out0.clone(), opt1))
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
        let out0 = std::mem::take(&mut self.out0);
        let opt1 = if self.out1.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.out1))
        };
        drop(std::mem::take(&mut self.assigned));
        if let Some(ref mut h) = self.hydro {
            h.release_working_buffers();
        }
        self.consumed = true;
        Ok((out0, opt1))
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

        let ncol = self.ncol;
        let nout = self.nout;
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

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                let b_depth = bottom_depth.as_ref().map(|b| b[j]);
                if let Some(h) = b_depth {
                    if !h.is_finite() || (*positive_down && h <= 0.0) {
                        continue;
                    }
                }
                let out_base = j * nout;
                let dst_off = if *dst_is_1d { 0 } else { j * nout };

                for lk in 0..chunk_levels {
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let val = values_chunk[idx].to_f64();

                    match *mode {
                        OceanStreamMode::ConservativeDepth => {
                            let (e0, e1) = if coord_is_1d {
                                (coord_chunk[lk].to_f64(), coord_chunk[lk + 1].to_f64())
                            } else if n_inner == 1 {
                                let off = j * (chunk_levels + 1) + lk;
                                (coord_chunk[off].to_f64(), coord_chunk[off + 1].to_f64())
                            } else {
                                let off = (o * (chunk_levels + 1) + lk) * n_inner + ci;
                                (
                                    coord_chunk[off].to_f64(),
                                    coord_chunk[off + n_inner].to_f64(),
                                )
                            };
                            if !val.is_finite() || !e0.is_finite() || !e1.is_finite() {
                                continue;
                            }
                            let (mut a, mut b) = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
                            if let Some(h) = b_depth {
                                if *positive_down {
                                    b = fmin_fast(b, h);
                                } else {
                                    let floor_z = if h > 0.0 { -h } else { h };
                                    a = fmax_fast(a, floor_z);
                                }
                            }
                            if b <= a {
                                continue;
                            }
                            let d_base = if *dst_is_1d { 0 } else { j * (nout + 1) };
                            for m in 0..nout {
                                let d0 = dst_coords[d_base + m];
                                let d1 = dst_coords[d_base + m + 1];
                                let (mut da, mut db) = if d0 <= d1 { (d0, d1) } else { (d1, d0) };
                                if let Some(h) = b_depth {
                                    if *positive_down {
                                        db = fmin_fast(db, h);
                                    } else {
                                        let floor_z = if h > 0.0 { -h } else { h };
                                        da = fmax_fast(da, floor_z);
                                    }
                                }
                                let ov = fmin_fast(b, db) - fmax_fast(a, da);
                                if ov > 0.0 {
                                    num[out_base + m] += val * ov;
                                    den[out_base + m] += ov;
                                }
                            }
                        }
                        OceanStreamMode::Depth { method, .. } => {
                            let zk = if coord_is_1d {
                                coord_chunk[lk].to_f64()
                            } else if n_inner == 1 {
                                coord_chunk[j * chunk_levels + lk].to_f64()
                            } else {
                                coord_chunk[(o * chunk_levels + lk) * n_inner + ci].to_f64()
                            };
                            let wet = zk.is_finite()
                                && val.is_finite()
                                && b_depth.map_or(true, |h| {
                                    if *positive_down {
                                        zk <= h
                                    } else {
                                        zk >= if h > 0.0 { -h } else { h }
                                    }
                                });
                            if !wet {
                                continue;
                            }
                            if has_wet[j] == 0 {
                                first_val[j] = val;
                                has_wet[j] = 1;
                            }
                            last_val[j] = val;

                            if method == OceanDepthMethod::Linear {
                                let pz = prev_z[j];
                                let pv = prev_v[j];
                                if pz.is_finite() && pv.is_finite() {
                                    let (z_lo, z_hi) = if pz <= zk { (pz, zk) } else { (zk, pz) };
                                    for m in 0..nout {
                                        let zq = dst_coords[dst_off + m];
                                        if let Some(h) = b_depth {
                                            let below = if *positive_down {
                                                zq > h
                                            } else {
                                                zq < if h > 0.0 { -h } else { h }
                                            };
                                            if below {
                                                continue;
                                            }
                                        }
                                        if zq >= z_lo && zq <= z_hi && assigned[out_base + m] == 0 {
                                            let w = (zq - pz) / (zk - pz);
                                            out[out_base + m] = (1.0 - w) * pv + w * val;
                                            assigned[out_base + m] = 1;
                                        }
                                    }
                                }
                            } else {
                                // PCHIP: 4-point rolling window `[0, 1, 2, 3]` emitting interior/edge Hermite segments
                                let pbase = j * 4;
                                let mut plen = pchip_len[j] as usize;
                                if plen == 4 {
                                    for s in 0..3 {
                                        pchip_z[pbase + s] = pchip_z[pbase + s + 1];
                                        pchip_v[pbase + s] = pchip_v[pbase + s + 1];
                                    }
                                    plen = 3;
                                }
                                pchip_z[pbase + plen] = zk;
                                pchip_v[pbase + plen] = val;
                                plen += 1;
                                pchip_len[j] = plen as u8;

                                if plen == 3
                                    && (assigned[out_base..out_base + nout].iter().all(|&a| a == 0)
                                        || pchip_z[pbase].is_finite())
                                {
                                    // When 3rd point arrives (first segment [0, 1] ready with d0 and d1)
                                    let x = &pchip_z[pbase..pbase + 3];
                                    let y = &pchip_v[pbase..pbase + 3];
                                    if !pchip_d_prev[j].is_finite()
                                        || pchip_d_prev[j] == 0.0 && k_start + lk <= 2
                                    {
                                        let h0 = x[1] - x[0];
                                        let h1 = x[2] - x[1];
                                        let m0 = (y[1] - y[0]) / h0;
                                        let m1 = (y[2] - y[1]) / h1;
                                        let d0 = pchip_edge_slope_local(h0, h1, m0, m1);
                                        let d1 = pchip_interior_slope_local(h0, h1, m0, m1);
                                        emit_hermite_segment(
                                            x[0],
                                            x[1],
                                            y[0],
                                            y[1],
                                            d0,
                                            d1,
                                            &dst_coords[dst_off..dst_off + nout],
                                            b_depth,
                                            *positive_down,
                                            &mut out[out_base..out_base + nout],
                                            &mut assigned[out_base..out_base + nout],
                                        );
                                        pchip_d_prev[j] = d1;
                                    }
                                } else if plen == 4 {
                                    // Emit segment [1, 2] using d1 (cached or computed) and d2
                                    let x = &pchip_z[pbase..pbase + 4];
                                    let y = &pchip_v[pbase..pbase + 4];
                                    let h0 = x[1] - x[0];
                                    let h1 = x[2] - x[1];
                                    let h2 = x[3] - x[2];
                                    let m0 = (y[1] - y[0]) / h0;
                                    let m1 = (y[2] - y[1]) / h1;
                                    let m2 = (y[3] - y[2]) / h2;
                                    let d1 = pchip_interior_slope_local(h0, h1, m0, m1);
                                    let d2 = pchip_interior_slope_local(h1, h2, m1, m2);
                                    emit_hermite_segment(
                                        x[1],
                                        x[2],
                                        y[1],
                                        y[2],
                                        d1,
                                        d2,
                                        &dst_coords[dst_off..dst_off + nout],
                                        b_depth,
                                        *positive_down,
                                        &mut out[out_base..out_base + nout],
                                        &mut assigned[out_base..out_base + nout],
                                    );
                                    pchip_d_prev[j] = d2;
                                }
                            }
                            prev_z[j] = zk;
                            prev_v[j] = val;
                        }
                        OceanStreamMode::Isopycnal {
                            eos,
                            p_ref,
                            inversion_mode,
                            ..
                        } => {
                            let zk = if coord_is_1d {
                                coord_chunk[lk].to_f64()
                            } else if n_inner == 1 {
                                coord_chunk[j * chunk_levels + lk].to_f64()
                            } else {
                                coord_chunk[(o * chunk_levels + lk) * n_inner + ci].to_f64()
                            };
                            let (Some(ts), Some(ss)) = (temp_chunk, sal_chunk) else {
                                return Err(FullposError::InvalidArgument(
                                    "Isopycnal streaming requires temperature and salinity chunks"
                                        .to_string(),
                                ));
                            };
                            let tk = ts[idx].to_f64();
                            let sk = ss[idx].to_f64();
                            let wet = zk.is_finite()
                                && val.is_finite()
                                && tk.is_finite()
                                && sk.is_finite()
                                && b_depth.map_or(true, |h| {
                                    if *positive_down {
                                        zk <= h
                                    } else {
                                        zk >= if h > 0.0 { -h } else { h }
                                    }
                                });
                            if !wet {
                                continue;
                            }
                            let sig_raw = ocean_potential_density_point(tk, sk, p_ref, eos, true);
                            let sig_k =
                                if inversion_mode == IsopycnalInversionMode::MonotoneEnvelope {
                                    let env = fmax_fast(sigma_env[j], sig_raw);
                                    sigma_env[j] = env;
                                    env
                                } else {
                                    sig_raw
                                };
                            if has_wet[j] == 0 {
                                first_val[j] = val;
                                has_wet[j] = 1;
                            }
                            last_val[j] = val;

                            let ps = prev_s[j];
                            let pv = prev_v[j];
                            if ps.is_finite() && pv.is_finite() {
                                let (s_lo, s_hi) = if ps <= sig_k {
                                    (ps, sig_k)
                                } else {
                                    (sig_k, ps)
                                };
                                for m in 0..nout {
                                    let sq = dst_coords[dst_off + m];
                                    if sq >= s_lo && sq <= s_hi {
                                        let write = match inversion_mode {
                                            IsopycnalInversionMode::FirstCrossing
                                            | IsopycnalInversionMode::MonotoneEnvelope => {
                                                assigned[out_base + m] == 0
                                            }
                                            IsopycnalInversionMode::DeepestCrossing => true,
                                        };
                                        if write {
                                            let w = if (sig_k - ps).abs() > 0.0 {
                                                (sq - ps) / (sig_k - ps)
                                            } else {
                                                0.0
                                            };
                                            out[out_base + m] = (1.0 - w) * pv + w * val;
                                            assigned[out_base + m] = 1;
                                        }
                                    }
                                }
                            }
                            prev_z[j] = zk;
                            prev_v[j] = val;
                            prev_s[j] = sig_k;
                        }
                    }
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
            + self.last_val.len()) as u64)
            * 8
            + (self.assigned.len() + self.has_wet.len()) as u64
            + self.seam.memory_bytes();
        let n_in = match self.mode {
            OceanStreamMode::Isopycnal { .. } => 3_u64,
            _ => 1_u64,
        };
        let per_level_input_bytes = n_in
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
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
        let nout = self.nout;
        if let OceanStreamMode::Depth {
            method: OceanDepthMethod::Pchip,
            ..
        } = self.mode
        {
            for j in 0..self.ncol {
                let plen = self.pchip_len[j] as usize;
                let pbase = j * 4;
                let out_base = j * nout;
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
                        &mut out[out_base..out_base + nout],
                        &mut assigned[out_base..out_base + nout],
                    );
                } else if plen >= 3 {
                    let x = &self.pchip_z[pbase..pbase + plen];
                    let y = &self.pchip_v[pbase..pbase + plen];
                    let h_last = x[plen - 1] - x[plen - 2];
                    let m_last = (y[plen - 1] - y[plen - 2]) / h_last;
                    let h_pen = x[plen - 2] - x[plen - 3];
                    let m_pen = (y[plen - 2] - y[plen - 3]) / h_pen;
                    let d_pen = pchip_interior_slope_local(h_pen, h_last, m_pen, m_last);
                    let d_last = pchip_edge_slope_local(h_last, h_pen, m_last, m_pen);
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
                        &mut out[out_base..out_base + nout],
                        &mut assigned[out_base..out_base + nout],
                    );
                }
            }
        }
        match self.mode {
            OceanStreamMode::ConservativeDepth => {
                for j in 0..self.ncol {
                    let base = j * nout;
                    for m in 0..nout {
                        let d = den[base + m];
                        out[base + m] = if d > 0.0 { out[base + m] / d } else { f64::NAN };
                    }
                }
            }
            OceanStreamMode::Depth { extrapolate, .. }
            | OceanStreamMode::Isopycnal { extrapolate, .. } => {
                if extrapolate == OceanExtrapolateMode::Clamp {
                    for j in 0..self.ncol {
                        if self.has_wet[j] == 0 {
                            continue;
                        }
                        let base = j * nout;
                        let first_z = self.seam.coord_seam_slice(0)?[j];
                        for m in 0..nout {
                            if assigned[base + m] == 0 {
                                let target =
                                    self.dst_coords[if self.dst_is_1d { m } else { base + m }];
                                out[base + m] = if self.positive_down && target <= first_z {
                                    self.first_val[j]
                                } else {
                                    self.last_val[j]
                                };
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn pchip_edge_slope_local(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    if m0 == 0.0 {
        return 0.0;
    }
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if d.signum() != m0.signum() {
        d = 0.0;
    } else if m0.signum() != m1.signum() && d.abs() > 3.0 * m0.abs() {
        d = 3.0 * m0;
    }
    d
}

#[inline]
fn pchip_interior_slope_local(h_prev: f64, h_curr: f64, m_prev: f64, m_curr: f64) -> f64 {
    if m_prev == 0.0 || m_curr == 0.0 || (m_prev > 0.0) != (m_curr > 0.0) {
        0.0
    } else {
        let w1 = 2.0 * h_curr + h_prev;
        let w2 = h_curr + 2.0 * h_prev;
        (w1 + w2) / (w1 / m_prev + w2 / m_curr)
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
            let t = (zq - x0) / h;
            let u = 1.0 - t;
            let u2 = u * u;
            let t2 = t * t;
            let h00 = (1.0 + 2.0 * t) * u2;
            let h10 = t * u2;
            let h01 = t2 * (3.0 - 2.0 * t);
            let h11 = t2 * (t - 1.0);
            out[m] = h00 * y0 + h10 * (h * d0) + h01 * y1 + h11 * (h * d1);
            assigned[m] = 1;
        }
    }
}

//! Cross-chunk vertical remapping, interpolation, and ocean streaming accumulators:
//! - [`StreamingConservativeRemapAccumulator`]: 1st-order & 2nd/3rd-order PPM conservative
//!   pressure-thickness remapping across chunks `[k_start, k_stop)` using `ChunkSeamState`.
//! - [`StreamingVerticalInterpAccumulator`]: OpenIFS `PPQ`, `PPT`, `PPUV`, and `PPGEOP`
//!   cross-chunk interpolation using `ChunkSeamState` + `HydrostaticStreamState`.
//! - [`StreamingOceanVerticalAccumulator`]: ocean conservative depth, linear/PCHIP depth, and
//!   isopycnal cross-chunk streaming using `ChunkSeamState`.

use fullpos_core::runtime_config::stream_tile_cols;
use fullpos_core::streaming::{
    balanced_chunk_size, eval_gphpre_layer_fast, par_chunks_mut, par_chunks_mut_2,
    par_for_each_vec, try_par_for_each_range_dyn,
};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::conservative_remap::{
    cw_edge_right, fclamp_fast, ppm_cell_coeffs_flags, ppm_sub_mean, ConservativeRemapConfig,
    ConservativeRemapMethod, OutOfBoundsPolicy,
};
use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::hydrostatic::{LN_TOP_FLOOR, PP_PRESSURE_FLOOR};
use crate::ocean::{
    eval_hermite, is_land_bathymetry, ocean_potential_density_point, pchip_edge_slope,
    pchip_interior_slope, IsopycnalInversionMode, OceanDepthMethod, OceanEos, OceanExtrapolateMode,
};
use crate::pp_chain::{
    ctstar_point_with_tc, pp_lnp_zgam, ppgeop_below_full_dep, ppgeop_extrap_below_surface,
    ppgeop_extrap_coeffs_with_config, ppgeop_from_dep, ppgeop_interior_dep, ppgeop_top_dep,
    ppitpq_dens, ppitpq_eval_with_weights, ppitpq_weights, ppq_linear_point,
    ppsta_icao_point_with_tc, ppsta_icao_zp_with_tc, ppsta_t_fast, ppt_below_full_point,
    ppt_extrap_alpha_with_config, ppt_extrap_below_surface, ppt_interior_quad_shape,
    ppuv_linear_point, should_parallelize, PpExtrapConfig,
};
use crate::stream_state::{
    ensure_not_consumed, fmax_fast, fmin_fast, reset_vec_with, validate_hybrid_stream_grid,
    ChunkSeamState, FloatSlice, FloatSliceIn, HydrostaticStreamState, RowBuf, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate,
};

#[inline]
fn next_opt_chunk<'a, T>(it: &mut Option<std::slice::ChunksMut<'a, T>>) -> &'a mut [T] {
    match it {
        Some(iter) => iter.next().unwrap_or(&mut []),
        None => &mut [],
    }
}

#[inline]
fn next_row_chunks<'a, T>(
    rows: &mut Option<std::slice::ChunksExactMut<'a, T>>,
    tile_chunk_size: usize,
) -> Option<std::slice::ChunksMut<'a, T>> {
    rows.as_mut()
        .and_then(|r| r.next().map(|row| row.chunks_mut(tile_chunk_size)))
}

#[derive(Clone, Copy)]
enum SrcHalfPressure<'a> {
    NotNeeded,
    Chunked1d(&'a [f64]),
    ChunkedNd(FloatSlice<'a>),
}

#[inline]
fn dispatch_tiles<T: Send>(tiles: Vec<T>, use_par: bool, f: impl Fn(T) + Sync + Send) {
    par_for_each_vec(tiles, use_par, f);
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
    tgt_ak: Vec<f64>,
    tgt_bk: Vec<f64>,
    tgt_ps: Vec<f64>,
    tgt_hybrid_rev: bool,
    tgt_p_lo: Vec<f64>,
    tgt_p_hi: Vec<f64>,
    tgt_is_1d: bool,
    tgt_reversed: Vec<u8>,
    seam: ChunkSeamState,
    /// Per-column ring of up to 5 source cells `(p_lo, p_hi, q)` for online 5-point CW84 PPM:
    /// `ring_len[j]` in `0..=5`, stored in `(ncol, 5)` slots.
    ring_p_lo: Vec<f64>,
    ring_p_hi: Vec<f64>,
    ring_q: Vec<f64>,
    ring_len: Vec<u8>,
    src_desc: Vec<u8>,
    q_top: Vec<f64>,
    q_bot: Vec<f64>,
    p_top_col: Vec<f64>,
    p_bot_col: Vec<f64>,
    p_all_top: Vec<f64>,
    p_all_bot: Vec<f64>,
    num: Vec<f64>,
    den: Vec<f64>,
    input_itemsize: usize,
    consumed: bool,
}

fn validate_monotonic_src_half_levels(vals: &[f64], label: &str) -> Result<bool> {
    if vals.len() < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: half-level pressures require at least 2 levels"
        )));
    }
    let first = vals[0];
    let last = vals[vals.len() - 1];
    if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: half-level pressures must be finite and non-negative"
        )));
    }
    if last > first {
        let mut prev = first;
        for (k, &v) in vals.iter().enumerate().skip(1) {
            if !v.is_finite() || v <= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: half-level pressures must be strictly monotonic (failed at index {k}: {prev} -> {v})"
                )));
            }
            prev = v;
        }
        Ok(false)
    } else if last < first {
        let mut prev = first;
        for (k, &v) in vals.iter().enumerate().skip(1) {
            if !v.is_finite() || v < 0.0 || v >= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: half-level pressures must be strictly monotonic (failed at index {k}: {prev} -> {v})"
                )));
            }
            prev = v;
        }
        Ok(true)
    } else {
        Err(FullposError::InvalidArgument(format!(
            "{label}: half-level pressures must be strictly monotonic (endpoints equal: {first})"
        )))
    }
}

fn parse_src_p_half_1d<P: FullposFloat>(
    src_p_half_1d: Option<&[P]>,
    nlev: usize,
) -> Result<Vec<f64>> {
    match src_p_half_1d {
        Some(s) => {
            if s.len() != nlev + 1 {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("src_p_half_1d len {}", nlev + 1),
                    actual: s.len().to_string(),
                });
            }
            let out: Vec<f64> = s.iter().map(|v| v.to_f64()).collect();
            validate_monotonic_src_half_levels(&out, "p_half_src")?;
            Ok(out)
        }
        None => Ok(Vec::new()),
    }
}

#[inline(always)]
fn fill_hybrid_target_col(
    ak: &[f64],
    bk: &[f64],
    nout: usize,
    rev: bool,
    ps_j: f64,
    t_lo: &mut [f64],
    t_hi: &mut [f64],
) {
    if !rev {
        for m in 0..nout {
            t_lo[m] = ak[m] + bk[m] * ps_j;
            t_hi[m] = ak[m + 1] + bk[m + 1] * ps_j;
        }
    } else {
        for m in 0..nout {
            let idx = nout - 1 - m;
            t_lo[m] = ak[idx + 1] + bk[idx + 1] * ps_j;
            t_hi[m] = ak[idx] + bk[idx] * ps_j;
        }
    }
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
        let grid = validate_hybrid_stream_grid(ak, bk, ps, 1, false, true)?;
        let nlev = grid.nlev;
        let ncol = grid.ncol;
        Self::new_inner(
            ncol,
            nlev,
            nout,
            ak.to_vec(),
            bk.to_vec(),
            ps.to_vec(),
            Vec::new(),
            Some((tgt_p_half, tgt_is_1d)),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
            config,
            input_itemsize,
        )
    }

    /// Create a hybrid-source to hybrid-target [`StreamingConservativeRemapAccumulator`] without
    /// materializing a 2-D target pressure array.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_to_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        tgt_ak: &[f64],
        tgt_bk: &[f64],
        tgt_ps: Option<&[f64]>,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        let src_grid = validate_hybrid_stream_grid(ak, bk, ps, 1, false, true)?;
        let nlev = src_grid.nlev;
        let ncol = src_grid.ncol;
        if let Some(tps) = tgt_ps {
            if tps.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("tgt_ps len {ncol}"),
                    actual: tps.len().to_string(),
                });
            }
        }
        let eff_tgt_ps = tgt_ps.unwrap_or(ps);
        let tgt_grid = validate_hybrid_stream_grid(tgt_ak, tgt_bk, eff_tgt_ps, 1, false, true)?;
        let nout = tgt_grid.nlev;
        Self::new_inner::<f64>(
            ncol,
            nlev,
            nout,
            ak.to_vec(),
            bk.to_vec(),
            ps.to_vec(),
            Vec::new(),
            None,
            tgt_ak.to_vec(),
            tgt_bk.to_vec(),
            tgt_ps.map(|s| s.to_vec()).unwrap_or_default(),
            tgt_grid.reversed,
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
        let src_1d = parse_src_p_half_1d(src_p_half_1d, nlev)?;
        Self::new_inner(
            ncol,
            nlev,
            nout,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            src_1d,
            Some((tgt_p_half, tgt_is_1d)),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
            config,
            input_itemsize,
        )
    }

    /// Create a pressure-source to hybrid-target [`StreamingConservativeRemapAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_pressures_to_hybrid<P: FullposFloat>(
        ncol: usize,
        nlev: usize,
        src_p_half_1d: Option<&[P]>,
        tgt_ak: &[f64],
        tgt_bk: &[f64],
        tgt_ps: &[f64],
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        let src_1d = parse_src_p_half_1d(src_p_half_1d, nlev)?;
        if tgt_ps.len() != ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("tgt_ps len {ncol}"),
                actual: tgt_ps.len().to_string(),
            });
        }
        let tgt_grid = validate_hybrid_stream_grid(tgt_ak, tgt_bk, tgt_ps, 1, false, true)?;
        let nout = tgt_grid.nlev;
        let tgt_rev = tgt_grid.reversed;
        Self::new_inner::<f64>(
            ncol,
            nlev,
            nout,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            src_1d,
            None,
            tgt_ak.to_vec(),
            tgt_bk.to_vec(),
            tgt_ps.to_vec(),
            tgt_rev,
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
        tgt_p: Option<(&[P], bool)>,
        tgt_ak: Vec<f64>,
        tgt_bk: Vec<f64>,
        tgt_ps: Vec<f64>,
        tgt_hybrid_rev: bool,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        if nlev == 0 || nout == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev and nout must be positive".to_string(),
            ));
        }
        let (tgt_is_1d, tgt_p_lo, tgt_p_hi, tgt_reversed) = if let Some((tgt_p_half, is_1d)) = tgt_p
        {
            let expected_tgt = if is_1d { nout + 1 } else { ncol * (nout + 1) };
            if tgt_p_half.len() != expected_tgt {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("tgt_p_half len {expected_tgt}"),
                    actual: tgt_p_half.len().to_string(),
                });
            }
            let tgt_cols = if is_1d { 1 } else { ncol.max(1) };
            let mut p_lo = vec![0.0_f64; tgt_cols * nout];
            let mut p_hi = vec![0.0_f64; tgt_cols * nout];
            let mut rev_v = vec![0_u8; tgt_cols];
            for j in 0..tgt_cols {
                if is_1d || ncol > 0 {
                    let slice = &tgt_p_half[j * (nout + 1)..(j + 1) * (nout + 1)];
                    let rev = slice[nout].to_f64() < slice[0].to_f64();
                    rev_v[j] = u8::from(rev);
                    for m in 0..nout {
                        let a = slice[m].to_f64();
                        let b = slice[m + 1].to_f64();
                        let (lo, hi) = if !rev { (a, b) } else { (b, a) };
                        if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || hi <= lo {
                            return Err(FullposError::InvalidArgument(format!(
                                "target half-level pressures must be finite, non-negative, and strictly monotonic at col {j}, level {m}"
                            )));
                        }
                        let out_m = if !rev { m } else { nout - 1 - m };
                        p_lo[j * nout + out_m] = lo;
                        p_hi[j * nout + out_m] = hi;
                    }
                }
            }
            (is_1d, p_lo, p_hi, rev_v)
        } else {
            (false, Vec::new(), Vec::new(), Vec::new())
        };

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
            tgt_ak,
            tgt_bk,
            tgt_ps,
            tgt_hybrid_rev,
            tgt_p_lo,
            tgt_p_hi,
            tgt_is_1d,
            tgt_reversed,
            seam,
            ring_p_lo: vec![0.0; ncol * 5],
            ring_p_hi: vec![0.0; ncol * 5],
            ring_q: vec![0.0; ncol * 5],
            ring_len: vec![0; ncol],
            src_desc: vec![0; ncol],
            q_top: vec![f64::NAN; ncol],
            q_bot: vec![f64::NAN; ncol],
            p_top_col: vec![f64::INFINITY; ncol],
            p_bot_col: vec![0.0; ncol],
            p_all_top: vec![f64::INFINITY; ncol],
            p_all_bot: vec![0.0; ncol],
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
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(q_chunk),
            src_p_half_chunk.map(P::as_float_slice),
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    /// Ingest contiguous top-down source chunk `[k_start, k_stop)` using per-field borrowed
    /// `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        q_chunk: FloatSliceIn<'_>,
        src_p_half_chunk: Option<FloatSliceIn<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let q_s = FloatSlice::from(q_chunk);
        let p_opt = src_p_half_chunk.map(FloatSlice::from);
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: (n_outer * n_inner).to_string(),
            });
        }
        if q_s.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("q_chunk len {}", self.ncol * chunk_levels),
                actual: q_s.len().to_string(),
            });
        }

        let is_hybrid = !self.src_ak.is_empty();
        if !is_hybrid && self.src_p_half_1d.is_empty() {
            let p_s = p_opt.ok_or_else(|| {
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

        self.update_chunk_inner(k_start, k_stop, q_s, p_opt, p_is_1d, n_outer, n_inner)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_inner(
        &mut self,
        k_start: usize,
        k_stop: usize,
        q_chunk: FloatSlice<'_>,
        src_p_half_chunk: Option<FloatSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let chunk_levels = k_stop - k_start;
        let is_hybrid = !self.src_ak.is_empty();
        let tile_w = stream_tile_cols().max(1);
        let use_par = should_parallelize(self.ncol * chunk_levels);
        let mut p_1d_scratch = RowBuf::new();
        let src_half_p = if !is_hybrid && self.src_p_half_1d.is_empty() {
            let chunk = src_p_half_chunk.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "src_p_half_chunk is required for chunked pressure remapping".to_string(),
                )
            })?;
            if p_is_1d {
                SrcHalfPressure::Chunked1d(chunk.read_slice_f64(
                    0,
                    chunk_levels + 1,
                    &mut p_1d_scratch,
                ))
            } else {
                SrcHalfPressure::ChunkedNd(chunk)
            }
        } else {
            SrcHalfPressure::NotNeeded
        };
        self.validate_remap_chunk_pressures(
            k_start,
            chunk_levels,
            src_half_p,
            n_outer,
            n_inner,
            tile_w,
        )?;

        let ctx = RemapCtx {
            nout: self.nout,
            is_ppm: self.config.method == ConservativeRemapMethod::Ppm,
            oob: self.config.out_of_bounds,
            pos_def: self.config.positive_definite,
            is_hybrid,
            has_src_1d: !self.src_p_half_1d.is_empty(),
            tgt_is_1d: self.tgt_is_1d,
            tgt_is_hybrid: !self.tgt_ak.is_empty(),
            tgt_hybrid_rev: self.tgt_hybrid_rev,
            src_ak: &self.src_ak,
            src_bk: &self.src_bk,
            ps: &self.ps,
            src_p_half_1d: &self.src_p_half_1d,
            tgt_ak: &self.tgt_ak,
            tgt_bk: &self.tgt_bk,
            tgt_ps: if self.tgt_ps.is_empty() {
                &self.ps
            } else {
                &self.tgt_ps
            },
            tgt_p_lo: &self.tgt_p_lo,
            tgt_p_hi: &self.tgt_p_hi,
        };

        let (eff_outer, eff_inner) = if n_inner == 1 {
            (1, self.ncol)
        } else {
            (n_outer, n_inner)
        };
        let tiles = collect_remap_tiles(
            &mut self.src_desc,
            &mut self.p_all_top,
            &mut self.p_all_bot,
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
            eff_outer,
            eff_inner,
            tile_w,
        );
        dispatch_tiles(tiles, use_par, |(o, ci_start, tile)| {
            if n_inner == 1 {
                process_remap_tile_1d(
                    ci_start,
                    tile,
                    k_start,
                    chunk_levels,
                    q_chunk,
                    src_half_p,
                    &ctx,
                );
            } else {
                process_remap_tile_strided(
                    o,
                    ci_start,
                    tile,
                    k_start,
                    chunk_levels,
                    n_inner,
                    q_chunk,
                    src_half_p,
                    &ctx,
                );
            }
        });

        self.seam
            .commit_chunk_range(k_start, k_stop, self.seam.overlap_levels)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_remap_chunk_pressures(
        &self,
        k_start: usize,
        chunk_levels: usize,
        src_half_p: SrcHalfPressure<'_>,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
    ) -> Result<()> {
        let use_par = should_parallelize(self.ncol.saturating_mul(chunk_levels));
        if !self.src_ak.is_empty() {
            // Hybrid half-level pressures are affine in ps and already validated
            // strictly finite, non-negative, and monotonic across [ps_min, ps_max]
            // at construction time.
            return Ok(());
        }
        if !self.src_p_half_1d.is_empty() {
            let mut desc = self.src_desc[0];
            let mut p_top = self.p_all_top[0];
            let mut p_bot = self.p_all_bot[0];
            for lk in 0..chunk_levels {
                let k_glob = k_start + lk;
                let (a, b, next_desc) = order_src_cell(
                    self.src_p_half_1d[k_glob],
                    self.src_p_half_1d[k_glob + 1],
                    desc,
                    p_top,
                    p_bot,
                    k_glob > 0,
                )?;
                desc = next_desc;
                if a < p_top {
                    p_top = a;
                }
                if b > p_bot {
                    p_bot = b;
                }
            }
            return Ok(());
        }
        match src_half_p {
            SrcHalfPressure::Chunked1d(buf) => {
                if k_start > 0 {
                    try_par_for_each_range_dyn(self.ncol, tile_w, use_par, &|j0, j1| {
                        for j in j0..j1 {
                            order_src_cell(
                                buf[0],
                                buf[1],
                                self.src_desc[j],
                                self.p_all_top[j],
                                self.p_all_bot[j],
                                true,
                            )?;
                        }
                        Ok(())
                    })?;
                }
                let mut desc = self.src_desc[0];
                let mut p_top = self.p_all_top[0];
                let mut p_bot = self.p_all_bot[0];
                for lk in 0..chunk_levels {
                    let k_glob = k_start + lk;
                    let (a, b, next_desc) =
                        order_src_cell(buf[lk], buf[lk + 1], desc, p_top, p_bot, k_glob > 0)?;
                    desc = next_desc;
                    if a < p_top {
                        p_top = a;
                    }
                    if b > p_bot {
                        p_bot = b;
                    }
                }
                Ok(())
            }
            SrcHalfPressure::ChunkedNd(chunk) => {
                if n_inner == 1 {
                    try_par_for_each_range_dyn(self.ncol, tile_w, use_par, &|j0, j1| {
                        let mut p_buf = RowBuf::new();
                        for j in j0..j1 {
                            let p_col = chunk.read_slice_f64(
                                j * (chunk_levels + 1),
                                chunk_levels + 1,
                                &mut p_buf,
                            );
                            let mut desc = self.src_desc[j];
                            let mut p_top = self.p_all_top[j];
                            let mut p_bot = self.p_all_bot[j];
                            for lk in 0..chunk_levels {
                                let k_glob = k_start + lk;
                                let (a, b, next_desc) = order_src_cell(
                                    p_col[lk],
                                    p_col[lk + 1],
                                    desc,
                                    p_top,
                                    p_bot,
                                    k_glob > 0,
                                )?;
                                desc = next_desc;
                                if a < p_top {
                                    p_top = a;
                                }
                                if b > p_bot {
                                    p_bot = b;
                                }
                            }
                        }
                        Ok(())
                    })
                } else {
                    let tiles_per_outer = n_inner.div_ceil(tile_w);
                    let total_tiles = n_outer.saturating_mul(tiles_per_outer);
                    try_par_for_each_range_dyn(total_tiles, 1, use_par, &|t0, t1| {
                        let mut p0_buf = RowBuf::new();
                        let mut p1_buf = RowBuf::new();
                        let mut desc_buf = Vec::with_capacity(tile_w);
                        let mut top_buf = Vec::with_capacity(tile_w);
                        let mut bot_buf = Vec::with_capacity(tile_w);
                        for t in t0..t1 {
                            let o = t / tiles_per_outer;
                            let ci_start = (t % tiles_per_outer) * tile_w;
                            let tile_cols = (n_inner - ci_start).min(tile_w);
                            let row_col_start = o * n_inner + ci_start;
                            desc_buf.clear();
                            desc_buf.extend_from_slice(
                                &self.src_desc[row_col_start..row_col_start + tile_cols],
                            );
                            top_buf.clear();
                            top_buf.extend_from_slice(
                                &self.p_all_top[row_col_start..row_col_start + tile_cols],
                            );
                            bot_buf.clear();
                            bot_buf.extend_from_slice(
                                &self.p_all_bot[row_col_start..row_col_start + tile_cols],
                            );
                            for lk in 0..chunk_levels {
                                let k_glob = k_start + lk;
                                let p0_off = (o * (chunk_levels + 1) + lk) * n_inner + ci_start;
                                let p1_off = p0_off + n_inner;
                                let p0_row = chunk.read_slice_f64(p0_off, tile_cols, &mut p0_buf);
                                let p1_row = chunk.read_slice_f64(p1_off, tile_cols, &mut p1_buf);
                                for lj in 0..tile_cols {
                                    let (a, b, next_desc) = order_src_cell(
                                        p0_row[lj],
                                        p1_row[lj],
                                        desc_buf[lj],
                                        top_buf[lj],
                                        bot_buf[lj],
                                        k_glob > 0,
                                    )?;
                                    desc_buf[lj] = next_desc;
                                    if a < top_buf[lj] {
                                        top_buf[lj] = a;
                                    }
                                    if b > bot_buf[lj] {
                                        bot_buf[lj] = b;
                                    }
                                }
                            }
                        }
                        Ok(())
                    })
                }
            }
            SrcHalfPressure::NotNeeded => Ok(()),
        }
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
            + self.p_all_top.len()
            + self.p_all_bot.len()
            + self.tgt_p_lo.len()
            + self.tgt_p_hi.len()
            + self.tgt_ps.len()
            + self.ps.len()) as u64)
            * 8
            + self.seam.memory_bytes()
            + (self.ring_len.len() + self.src_desc.len() + self.tgt_reversed.len()) as u64;
        let per_level_input_bytes = (self.ncol as u64).saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes = (fullpos_core::active_rayon_threads().max(1) as u64)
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
        reset_vec_with(&mut self.src_desc, self.ncol, 0);
        reset_vec_with(&mut self.q_top, self.ncol, f64::NAN);
        reset_vec_with(&mut self.q_bot, self.ncol, f64::NAN);
        reset_vec_with(&mut self.p_top_col, self.ncol, f64::INFINITY);
        reset_vec_with(&mut self.p_bot_col, self.ncol, 0.0);
        reset_vec_with(&mut self.p_all_top, self.ncol, f64::INFINITY);
        reset_vec_with(&mut self.p_all_bot, self.ncol, 0.0);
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
        drop(std::mem::take(&mut self.src_desc));
        drop(std::mem::take(&mut self.q_top));
        drop(std::mem::take(&mut self.q_bot));
        drop(std::mem::take(&mut self.p_top_col));
        drop(std::mem::take(&mut self.p_bot_col));
        drop(std::mem::take(&mut self.p_all_top));
        drop(std::mem::take(&mut self.p_all_bot));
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

        par_chunks_mut_2(
            num,
            den,
            tile_out_elems,
            should_parallelize(self.ncol * self.nout),
            |start, num_tile, den_tile| {
                self.finalize_remap_tile(start / tile_out_elems, tile_w, num_tile, den_tile);
            },
        );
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
        let is_ppm = self.config.method == ConservativeRemapMethod::Ppm;
        let pos_def = self.config.positive_definite;
        let col_start = t_idx * tile_w;
        let tile_cols = num_tile.len() / nout;
        let tgt_is_hybrid = !self.tgt_ak.is_empty();
        let tgt_ps_s: &[f64] = if self.tgt_ps.is_empty() {
            &self.ps
        } else {
            &self.tgt_ps
        };
        let mut t_lo_buf = if tgt_is_hybrid {
            vec![0.0_f64; nout]
        } else {
            Vec::new()
        };
        let mut t_hi_buf = if tgt_is_hybrid {
            vec![0.0_f64; nout]
        } else {
            Vec::new()
        };
        for lj in 0..tile_cols {
            let j = col_start + lj;
            let out_base = lj * nout;
            if !self.p_top_col[j].is_finite() {
                num_tile[out_base..out_base + nout].fill(f64::NAN);
                continue;
            }
            let (t_lo, t_hi): (&[f64], &[f64]) = if tgt_is_hybrid {
                fill_hybrid_target_col(
                    &self.tgt_ak,
                    &self.tgt_bk,
                    nout,
                    self.tgt_hybrid_rev,
                    tgt_ps_s[j],
                    &mut t_lo_buf,
                    &mut t_hi_buf,
                );
                (&t_lo_buf, &t_hi_buf)
            } else {
                let tgt_off = if self.tgt_is_1d { 0 } else { j * nout };
                (
                    &self.tgt_p_lo[tgt_off..tgt_off + nout],
                    &self.tgt_p_hi[tgt_off..tgt_off + nout],
                )
            };
            let is_desc = self.src_desc[j] == 2;

            if is_ppm {
                let rbase = j * 5;
                let rlen = self.ring_len[j] as usize;
                flush_ppm_segment_tail(
                    rlen,
                    &self.ring_p_lo[rbase..rbase + rlen],
                    &self.ring_p_hi[rbase..rbase + rlen],
                    &self.ring_q[rbase..rbase + rlen],
                    is_desc,
                    pos_def,
                    t_lo,
                    t_hi,
                    &mut num_tile[out_base..out_base + nout],
                    &mut den_tile[out_base..out_base + nout],
                );
            }

            let p_valid_top = self.p_top_col[j];
            let p_valid_bot = self.p_bot_col[j];
            let p_col_top = self.p_all_top[j];
            let p_col_bot = self.p_all_bot[j];
            let tol = 1.0e-12 * (p_col_bot - p_col_top).max(1.0);
            for m in 0..nout {
                let ta = t_lo[m];
                let tb = t_hi[m];
                let ov_den = den_tile[out_base + m];
                let val = match self.config.out_of_bounds {
                    OutOfBoundsPolicy::Nan => {
                        if ta < p_col_top - tol || tb > p_col_bot + tol || ov_den <= 0.0 {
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
                        let above_w = fmax_fast(fmin_fast(p_valid_top, tb) - ta, 0.0);
                        let below_w = fmax_fast(tb - fmax_fast(p_valid_bot, ta), 0.0);
                        let total_w = above_w + ov_den + below_w;
                        if total_w > 0.0 {
                            (above_w * self.q_top[j]
                                + num_tile[out_base + m]
                                + below_w * self.q_bot[j])
                                / total_w
                        } else {
                            f64::NAN
                        }
                    }
                };
                num_tile[out_base + m] = if pos_def && val.is_finite() {
                    fmax_fast(val, 0.0)
                } else {
                    val
                };
            }
            let rev = if tgt_is_hybrid {
                self.tgt_hybrid_rev
            } else {
                let rev_idx = if self.tgt_is_1d { 0 } else { j };
                self.tgt_reversed[rev_idx] != 0
            };
            if rev {
                num_tile[out_base..out_base + nout].reverse();
            }
        }
    }
}

#[inline(always)]
fn order_src_cell(
    p0: f64,
    p1: f64,
    prev_desc: u8,
    prev_top: f64,
    prev_bot: f64,
    has_prev: bool,
) -> Result<(f64, f64, u8)> {
    if !p0.is_finite() || !p1.is_finite() || p0 < 0.0 || p1 < 0.0 {
        return Err(FullposError::InvalidArgument(
            "p_half_src: half-level pressures must be finite and non-negative".to_string(),
        ));
    }
    if p0 == p1 {
        return Err(FullposError::InvalidArgument(format!(
            "p_half_src: half-level pressures must be strictly monotonic (equal values {p0})"
        )));
    }
    let is_desc = p1 < p0;
    match prev_desc {
        0 => {}
        1 if is_desc => {
            return Err(FullposError::InvalidArgument(format!(
                "p_half_src: half-level pressures must be strictly monotonic ({p0} -> {p1})"
            )));
        }
        2 if !is_desc => {
            return Err(FullposError::InvalidArgument(format!(
                "p_half_src: half-level pressures must be strictly monotonic ({p0} -> {p1})"
            )));
        }
        _ => {}
    }
    if has_prev {
        if is_desc && p0 != prev_top {
            return Err(FullposError::InvalidArgument(format!(
                "p_half_src: half-level pressures must be strictly monotonic and contiguous ({prev_top} -> {p0})"
            )));
        }
        if !is_desc && p0 != prev_bot {
            return Err(FullposError::InvalidArgument(format!(
                "p_half_src: half-level pressures must be strictly monotonic and contiguous ({prev_bot} -> {p0})"
            )));
        }
    }
    if is_desc {
        Ok((p1, p0, 2))
    } else {
        Ok((p0, p1, 1))
    }
}

#[inline(always)]
fn order_src_cell_unchecked(p0: f64, p1: f64) -> (f64, f64, u8) {
    if p1 < p0 {
        (p1, p0, 2)
    } else {
        (p0, p1, 1)
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_remap_tile_1d(
    col_start: usize,
    mut tile: RemapTile<'_>,
    k_start: usize,
    chunk_levels: usize,
    q_chunk: FloatSlice<'_>,
    src_half_p: SrcHalfPressure<'_>,
    ctx: &RemapCtx<'_>,
) {
    let tile_cols = tile.src_desc.len();
    let mut q_buf = RowBuf::new();
    let mut p_buf = RowBuf::new();
    let mut t_lo_buf = if ctx.tgt_is_hybrid {
        vec![0.0_f64; ctx.nout]
    } else {
        Vec::new()
    };
    let mut t_hi_buf = if ctx.tgt_is_hybrid {
        vec![0.0_f64; ctx.nout]
    } else {
        Vec::new()
    };
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let (t_lo, t_hi): (&[f64], &[f64]) = if ctx.tgt_is_hybrid {
            fill_hybrid_target_col(
                ctx.tgt_ak,
                ctx.tgt_bk,
                ctx.nout,
                ctx.tgt_hybrid_rev,
                ctx.tgt_ps[j],
                &mut t_lo_buf,
                &mut t_hi_buf,
            );
            (&t_lo_buf, &t_hi_buf)
        } else {
            let tgt_off = if ctx.tgt_is_1d { 0 } else { j * ctx.nout };
            (
                &ctx.tgt_p_lo[tgt_off..tgt_off + ctx.nout],
                &ctx.tgt_p_hi[tgt_off..tgt_off + ctx.nout],
            )
        };
        let q_col = q_chunk.read_slice_f64(j * chunk_levels, chunk_levels, &mut q_buf);
        let p_col: &[f64] = match src_half_p {
            SrcHalfPressure::ChunkedNd(chunk) => {
                chunk.read_slice_f64(j * (chunk_levels + 1), chunk_levels + 1, &mut p_buf)
            }
            SrcHalfPressure::Chunked1d(_) | SrcHalfPressure::NotNeeded => &[],
        };
        let ps_j = if ctx.is_hybrid { ctx.ps[j] } else { 0.0 };
        for lk in 0..chunk_levels {
            let k_glob = k_start + lk;
            let qv = q_col[lk];
            let (p0, p1) = if ctx.is_hybrid {
                (
                    ctx.src_ak[k_glob] + ctx.src_bk[k_glob] * ps_j,
                    ctx.src_ak[k_glob + 1] + ctx.src_bk[k_glob + 1] * ps_j,
                )
            } else if ctx.has_src_1d {
                (ctx.src_p_half_1d[k_glob], ctx.src_p_half_1d[k_glob + 1])
            } else {
                match src_half_p {
                    SrcHalfPressure::Chunked1d(buf) => (buf[lk], buf[lk + 1]),
                    SrcHalfPressure::ChunkedNd(_) => (p_col[lk], p_col[lk + 1]),
                    SrcHalfPressure::NotNeeded => (0.0, 0.0),
                }
            };
            let (a, b, desc) = order_src_cell_unchecked(p0, p1);
            tile.src_desc[lj] = desc;
            process_remap_cell(&mut tile, lj, ctx, qv, a, b, t_lo, t_hi);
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
    q_chunk: FloatSlice<'_>,
    src_half_p: SrcHalfPressure<'_>,
    ctx: &RemapCtx<'_>,
) {
    let tile_cols = tile.src_desc.len();
    let row_col_start = o * n_inner + ci_start;
    let ps_tile = if ctx.is_hybrid {
        &ctx.ps[row_col_start..row_col_start + tile_cols]
    } else {
        &[]
    };
    let mut q_buf = RowBuf::new();
    let mut p0_buf = RowBuf::new();
    let mut p1_buf = RowBuf::new();
    let mut t_lo_tile = if ctx.tgt_is_hybrid {
        vec![0.0_f64; tile_cols * ctx.nout]
    } else {
        Vec::new()
    };
    let mut t_hi_tile = if ctx.tgt_is_hybrid {
        vec![0.0_f64; tile_cols * ctx.nout]
    } else {
        Vec::new()
    };
    if ctx.tgt_is_hybrid {
        for lj in 0..tile_cols {
            let ps_j = ctx.tgt_ps[row_col_start + lj];
            fill_hybrid_target_col(
                ctx.tgt_ak,
                ctx.tgt_bk,
                ctx.nout,
                ctx.tgt_hybrid_rev,
                ps_j,
                &mut t_lo_tile[lj * ctx.nout..(lj + 1) * ctx.nout],
                &mut t_hi_tile[lj * ctx.nout..(lj + 1) * ctx.nout],
            );
        }
    }

    for lk in 0..chunk_levels {
        let k_glob = k_start + lk;
        let q_off = (o * chunk_levels + lk) * n_inner + ci_start;
        let q_row = q_chunk.read_slice_f64(q_off, tile_cols, &mut q_buf);
        let (a_1d, b_1d, desc_1d) = if !ctx.is_hybrid && ctx.has_src_1d {
            order_src_cell_unchecked(ctx.src_p_half_1d[k_glob], ctx.src_p_half_1d[k_glob + 1])
        } else if !ctx.is_hybrid && !ctx.has_src_1d {
            match src_half_p {
                SrcHalfPressure::Chunked1d(p_1d_buf) => {
                    order_src_cell_unchecked(p_1d_buf[lk], p_1d_buf[lk + 1])
                }
                SrcHalfPressure::ChunkedNd(_) | SrcHalfPressure::NotNeeded => (0.0, 0.0, 0),
            }
        } else {
            (0.0, 0.0, 0)
        };
        let (p0_row, p1_row): (&[f64], &[f64]) = match src_half_p {
            SrcHalfPressure::ChunkedNd(p_s) if !ctx.is_hybrid && !ctx.has_src_1d => {
                let p0_off = (o * (chunk_levels + 1) + lk) * n_inner + ci_start;
                let p1_off = p0_off + n_inner;
                (
                    p_s.read_slice_f64(p0_off, tile_cols, &mut p0_buf),
                    p_s.read_slice_f64(p1_off, tile_cols, &mut p1_buf),
                )
            }
            _ => (&[], &[]),
        };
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
            let j = row_col_start + lj;
            let (t_lo, t_hi): (&[f64], &[f64]) = if ctx.tgt_is_hybrid {
                (
                    &t_lo_tile[lj * ctx.nout..(lj + 1) * ctx.nout],
                    &t_hi_tile[lj * ctx.nout..(lj + 1) * ctx.nout],
                )
            } else {
                let tgt_off = if ctx.tgt_is_1d { 0 } else { j * ctx.nout };
                (
                    &ctx.tgt_p_lo[tgt_off..tgt_off + ctx.nout],
                    &ctx.tgt_p_hi[tgt_off..tgt_off + ctx.nout],
                )
            };
            let qv = q_row[lj];
            let (a, b, desc) = if ctx.is_hybrid {
                let ps_j = ps_tile[lj];
                order_src_cell_unchecked(a_k0 + b_k0 * ps_j, a_k1 + b_k1 * ps_j)
            } else if matches!(src_half_p, SrcHalfPressure::ChunkedNd(_)) && !ctx.has_src_1d {
                order_src_cell_unchecked(p0_row[lj], p1_row[lj])
            } else {
                (a_1d, b_1d, desc_1d)
            };
            tile.src_desc[lj] = desc;
            process_remap_cell(&mut tile, lj, ctx, qv, a, b, t_lo, t_hi);
        }
    }
}

struct RemapCtx<'a> {
    nout: usize,
    is_ppm: bool,
    oob: OutOfBoundsPolicy,
    pos_def: bool,
    is_hybrid: bool,
    has_src_1d: bool,
    tgt_is_1d: bool,
    tgt_is_hybrid: bool,
    tgt_hybrid_rev: bool,
    src_ak: &'a [f64],
    src_bk: &'a [f64],
    ps: &'a [f64],
    src_p_half_1d: &'a [f64],
    tgt_ak: &'a [f64],
    tgt_bk: &'a [f64],
    tgt_ps: &'a [f64],
    tgt_p_lo: &'a [f64],
    tgt_p_hi: &'a [f64],
}

struct RemapTile<'a> {
    src_desc: &'a mut [u8],
    p_all_top: &'a mut [f64],
    p_all_bot: &'a mut [f64],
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
fn collect_remap_tiles<'a>(
    src_desc: &'a mut [u8],
    p_all_top: &'a mut [f64],
    p_all_bot: &'a mut [f64],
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
    if n_outer == 0 || n_inner == 0 {
        return Vec::new();
    }
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut out = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_sd = src_desc.chunks_exact_mut(n_inner);
    let mut r_at = p_all_top.chunks_exact_mut(n_inner);
    let mut r_ab = p_all_bot.chunks_exact_mut(n_inner);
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

    let mut o = 0usize;
    while let (
        Some(row_sd),
        Some(row_at),
        Some(row_ab),
        Some(row_pt),
        Some(row_qt),
        Some(row_pb),
        Some(row_qb),
        Some(row_rl),
        Some(row_rlo),
        Some(row_rhi),
        Some(row_rq),
        Some(row_num),
        Some(row_den),
    ) = (
        r_sd.next(),
        r_at.next(),
        r_ab.next(),
        r_pt.next(),
        r_qt.next(),
        r_pb.next(),
        r_qb.next(),
        r_rl.next(),
        r_rlo.next(),
        r_rhi.next(),
        r_rq.next(),
        r_num.next(),
        r_den.next(),
    ) {
        if o >= n_outer {
            break;
        }
        let mut it_sd = row_sd.chunks_mut(tile_w);
        let mut it_at = row_at.chunks_mut(tile_w);
        let mut it_ab = row_ab.chunks_mut(tile_w);
        let mut it_pt = row_pt.chunks_mut(tile_w);
        let mut it_qt = row_qt.chunks_mut(tile_w);
        let mut it_pb = row_pb.chunks_mut(tile_w);
        let mut it_qb = row_qb.chunks_mut(tile_w);
        let mut it_rl = row_rl.chunks_mut(tile_w);
        let mut it_rlo = row_rlo.chunks_mut(tile_w * 5);
        let mut it_rhi = row_rhi.chunks_mut(tile_w * 5);
        let mut it_rq = row_rq.chunks_mut(tile_w * 5);
        let mut it_num = row_num.chunks_mut(tile_w * nout);
        let mut it_den = row_den.chunks_mut(tile_w * nout);

        let mut t_idx = 0usize;
        while let (
            Some(sd),
            Some(at),
            Some(ab),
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
            it_sd.next(),
            it_at.next(),
            it_ab.next(),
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
            out.push((
                o,
                t_idx * tile_w,
                RemapTile {
                    src_desc: sd,
                    p_all_top: at,
                    p_all_bot: ab,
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
                },
            ));
            t_idx += 1;
        }
        o += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn flush_ppm_segment_tail(
    rlen: usize,
    plo: &[f64],
    phi: &[f64],
    rq: &[f64],
    is_desc: bool,
    pos_def: bool,
    t_lo: &[f64],
    t_hi: &[f64],
    num: &mut [f64],
    den: &mut [f64],
) {
    if rlen == 0 {
        return;
    }
    if rlen <= 2 {
        for idx in 0..rlen {
            accumulate_pwc_cell(plo[idx], phi[idx], rq[idx], t_lo, t_hi, num, den);
        }
    } else {
        emit_ppm_from_window(
            plo,
            phi,
            rq,
            rlen - 2,
            false,
            false,
            is_desc,
            pos_def,
            t_lo,
            t_hi,
            num,
            den,
        );
        emit_ppm_from_window(
            plo,
            phi,
            rq,
            rlen - 1,
            false,
            true,
            is_desc,
            pos_def,
            t_lo,
            t_hi,
            num,
            den,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn process_remap_cell(
    tile: &mut RemapTile<'_>,
    lj: usize,
    ctx: &RemapCtx<'_>,
    qv: f64,
    a: f64,
    b: f64,
    t_lo: &[f64],
    t_hi: &[f64],
) {
    let coords_finite = a.is_finite() && b.is_finite();
    if coords_finite {
        if a < tile.p_all_top[lj] {
            tile.p_all_top[lj] = a;
        }
        if b > tile.p_all_bot[lj] {
            tile.p_all_bot[lj] = b;
        }
    }
    let out_base = lj * ctx.nout;
    let is_desc = tile.src_desc[lj] == 2;
    if !qv.is_finite() {
        if ctx.is_ppm {
            let rbase = lj * 5;
            let rlen = tile.ring_len[lj] as usize;
            flush_ppm_segment_tail(
                rlen,
                &tile.ring_p_lo[rbase..rbase + rlen],
                &tile.ring_p_hi[rbase..rbase + rlen],
                &tile.ring_q[rbase..rbase + rlen],
                is_desc,
                ctx.pos_def,
                t_lo,
                t_hi,
                &mut tile.num[out_base..out_base + ctx.nout],
                &mut tile.den[out_base..out_base + ctx.nout],
            );
            tile.ring_len[lj] = 0;
        }
        if ctx.oob == OutOfBoundsPolicy::Nan && coords_finite {
            for m in 0..ctx.nout {
                if fmin_fast(b, t_hi[m]) - fmax_fast(a, t_lo[m]) > 0.0 {
                    tile.num[out_base + m] = f64::NAN;
                }
            }
        }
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

        // Emit cells whose right-lookahead within the current finite segment is ready.
        if rlen >= 3 {
            let emit_idx = rlen - 3;
            emit_ppm_from_window(
                &tile.ring_p_lo[rbase..rbase + rlen],
                &tile.ring_p_hi[rbase..rbase + rlen],
                &tile.ring_q[rbase..rbase + rlen],
                emit_idx,
                rlen == 3,
                false,
                is_desc,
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

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_ppm_from_window(
    plo: &[f64],
    phi: &[f64],
    q: &[f64],
    idx: usize,
    is_seg_start: bool,
    is_seg_end: bool,
    is_desc: bool,
    positive_definite: bool,
    t_lo: &[f64],
    t_hi: &[f64],
    num: &mut [f64],
    den: &mut [f64],
) {
    let a = plo[idx];
    let b = phi[idx];
    if b <= a {
        return;
    }
    let n = plo.len();
    let mut dp = [0.0_f64; 5];
    for i in 0..n {
        dp[i] = phi[i] - plo[i];
    }
    let inv_h = 1.0 / dp[idx];
    let (ql, dq, q6) = if is_seg_start || is_seg_end {
        (q[idx], 0.0, 0.0)
    } else {
        let edge_l = cw_edge_right(&dp[..n], q, idx - 1, idx == 1, false);
        let edge_r = cw_edge_right(&dp[..n], q, idx, false, false);
        let (q_lo, q_hi) = if is_desc {
            (edge_r, edge_l)
        } else {
            (edge_l, edge_r)
        };
        ppm_cell_coeffs_flags(false, false, q[idx], q_lo, q_hi, positive_definite)
    };

    for m in 0..t_lo.len() {
        let ov = fmin_fast(b, t_hi[m]) - fmax_fast(a, t_lo[m]);
        if ov > 0.0 {
            let mut val = if a >= t_lo[m] && b <= t_hi[m] {
                q[idx]
            } else {
                let xi0 = fclamp_fast((fmax_fast(a, t_lo[m]) - a) * inv_h, 0.0, 1.0);
                let xi1 = fclamp_fast((fmin_fast(b, t_hi[m]) - a) * inv_h, 0.0, 1.0);
                ppm_sub_mean(ql, dq, q6, xi0, xi1)
            };
            if positive_definite && q[idx] >= 0.0 {
                val = fmax_fast(val, 0.0);
            }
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
    extrap: PpExtrapConfig,
    out0: Vec<f64>,
    out1: Vec<f64>,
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
        Self::new_hybrid_with_extrap(
            mode,
            ak,
            bk,
            ps,
            orog,
            target_pressures,
            target_is_1d,
            nout,
            constants,
            PpExtrapConfig::default(),
            input_itemsize,
        )
    }

    /// Construct a hybrid-level [`StreamingVerticalInterpAccumulator`] with explicit [`PpExtrapConfig`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_with_extrap<P: FullposFloat>(
        mode: VerticalStreamInterpMode,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: Option<&[f64]>,
        target_pressures: &[P],
        target_is_1d: bool,
        nout: usize,
        constants: ThermodynamicConstants,
        extrap: PpExtrapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        extrap.validate()?;
        let grid = validate_hybrid_stream_grid(ak, bk, ps, 2, true, false)?;
        let nlev = grid.nlev;
        let ncol = grid.ncol;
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
            let invalid = if target_is_1d {
                !p.is_finite() || p <= 0.0
            } else {
                p.is_infinite() || p <= 0.0
            };
            if invalid {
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
                    for (j, &v) in o.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(FullposError::InvalidArgument(format!(
                                "ppgeop: orography_geopotential must be finite at col {j}, got {v}"
                            )));
                        }
                    }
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
            Some(HydrostaticStreamState::new_hybrid_tolerant(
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
        let out0 = vec![f64::NAN; out_len];
        let out1 = if need_out1 {
            vec![f64::NAN; out_len]
        } else {
            Vec::new()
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
            extrap,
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
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(f0_chunk),
            f1_chunk.map(T::as_float_slice),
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
        f0_chunk: FloatSliceIn<'_>,
        f1_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let f0_s = FloatSlice::from(f0_chunk);
        let f1_s = f1_chunk.map(FloatSlice::from);
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: (n_outer * n_inner).to_string(),
            });
        }
        if f0_s.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("f0_chunk len {}", self.ncol * chunk_levels),
                actual: f0_s.len().to_string(),
            });
        }
        if matches!(self.mode, VerticalStreamInterpMode::Ppuv) && f1_s.is_none() {
            return Err(FullposError::InvalidArgument(
                "Ppuv streaming update requires both u (f0) and v (f1) chunks".to_string(),
            ));
        }
        if let Some(f1) = f1_s {
            if f1.len() != self.ncol * chunk_levels {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("f1_chunk len {}", self.ncol * chunk_levels),
                    actual: f1.len().to_string(),
                });
            }
        }
        let thermo = self.constants.into_effective_custom()?;
        if f0_s.is_f64() || f1_s.is_some_and(FloatSlice::is_f64) {
            self.input_itemsize = self.input_itemsize.max(std::mem::size_of::<f64>());
        }
        self.update_chunk_impl(k_start, k_stop, f0_s, f1_s, n_outer, n_inner, thermo)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_impl(
        &mut self,
        k_start: usize,
        k_stop: usize,
        f0_chunk: FloatSlice<'_>,
        f1_chunk: Option<FloatSlice<'_>>,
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
            extrap: self.extrap,
        };

        let (eff_outer, eff_inner) = if n_inner == 1 {
            (1, ncol)
        } else {
            (n_outer, n_inner)
        };
        let tiles = collect_interp_tiles(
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
            eff_outer,
            eff_inner,
            tile_w,
        );
        dispatch_tiles(tiles, use_par, |(o, ci_start, tile)| {
            if n_inner == 1 {
                process_interp_tile_1d(ci_start, tile, chunk_levels, f0_chunk, f1_chunk, &ctx);
            } else {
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
        });

        if let Some(ref mut h) = hydro {
            h.commit_chunk_range(k_start, k_stop)?;
        }
        seam.commit_chunk_range(k_start, k_stop, 3)?;
        Ok(())
    }

    fn ensure_finalizable(&self) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        if !self.seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all vertical levels were ingested".to_string(),
            ));
        }
        Ok(())
    }

    fn consume_raw_buffers(&mut self) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        self.ensure_finalizable()?;
        let is_ppuv = matches!(self.mode, VerticalStreamInterpMode::Ppuv);
        let out0_raw = std::mem::take(&mut self.out0);
        let out1_raw = std::mem::take(&mut self.out1);
        drop(std::mem::take(&mut self.cursor));
        drop(std::mem::take(&mut self.assigned));
        if let Some(ref mut h) = self.hydro {
            h.release_working_buffers();
        }
        self.consumed = true;
        let opt1 = if is_ppuv {
            Some(out1_raw)
        } else {
            drop(out1_raw);
            None
        };
        Ok((out0_raw, opt1))
    }

    /// Finalize accumulated state, preserving native precision (`F32` when `input_itemsize == 4`,
    /// `F64` otherwise) and optionally consuming internal buffers for zero-copy transfer.
    pub fn finalize_typed_with_consume(
        &mut self,
        consume: bool,
    ) -> Result<(InterpOutBuf, Option<InterpOutBuf>)> {
        let downcast_f32 = self.input_itemsize == 4;
        if !consume {
            if downcast_f32 {
                self.ensure_finalizable()?;
                let opt1 = if matches!(self.mode, VerticalStreamInterpMode::Ppuv) {
                    Some(InterpOutBuf::F32(
                        self.out1.iter().map(|&x| x as f32).collect(),
                    ))
                } else {
                    None
                };
                return Ok((
                    InterpOutBuf::F32(self.out0.iter().map(|&x| x as f32).collect()),
                    opt1,
                ));
            }
            let (out0, opt1) = self.finalize()?;
            return Ok((InterpOutBuf::F64(out0), opt1.map(InterpOutBuf::F64)));
        }
        let (out0_raw, opt1_raw) = self.consume_raw_buffers()?;
        if downcast_f32 {
            Ok((
                InterpOutBuf::F32(out0_raw.into_iter().map(|x| x as f32).collect()),
                opt1_raw.map(|v| InterpOutBuf::F32(v.into_iter().map(|x| x as f32).collect())),
            ))
        } else {
            Ok((InterpOutBuf::F64(out0_raw), opt1_raw.map(InterpOutBuf::F64)))
        }
    }
}

impl StreamingAccumulator for StreamingVerticalInterpAccumulator {
    type Output = (Vec<f64>, Option<Vec<f64>>);

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let mut state_bytes = ((self.out0.len()
            + self.out1.len()
            + self.target_p.len()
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
            (fullpos_core::active_rayon_threads().max(1) as u64) * (stream_tile_cols() as u64) * 32;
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
        if self.target_is_1d {
            reset_vec_with(&mut self.cursor, self.ncol, 0);
        } else {
            reset_vec_with(&mut self.assigned, out_len, 0);
        }
        self.consumed = false;
    }

    fn finalize(&self) -> Result<Self::Output> {
        self.ensure_finalizable()?;
        let opt1 = if matches!(self.mode, VerticalStreamInterpMode::Ppuv) {
            Some(self.out1.clone())
        } else {
            None
        };
        Ok((self.out0.clone(), opt1))
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        if !consume {
            return self.finalize();
        }
        self.consume_raw_buffers()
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
    extrap: PpExtrapConfig,
}

struct InterpTile<'a> {
    out0: &'a mut [f64],
    out1: Option<&'a mut [f64]>,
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
fn collect_interp_tiles<'a>(
    out0: &'a mut [f64],
    out1: &'a mut [f64],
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
    if n_outer == 0 || n_inner == 0 {
        return Vec::new();
    }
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

    let mut o = 0usize;
    while let (
        Some(row_o0),
        Some(row_ppf),
        Some(row_tp1),
        Some(row_tp2),
        Some(row_pv0),
        Some(row_tv01),
        Some(row_tv02),
    ) = (
        r_o0.next(),
        r_ppf.next(),
        r_tp1.next(),
        r_tp2.next(),
        r_pv0.next(),
        r_tv01.next(),
        r_tv02.next(),
    ) {
        if o >= n_outer {
            break;
        }
        let mut it_o0 = row_o0.chunks_mut(tile_w * nout);
        let mut it_o1 = next_row_chunks(&mut r_o1, tile_w * nout);
        let mut it_cur = next_row_chunks(&mut r_cur, tile_w);
        let mut it_ass = next_row_chunks(&mut r_ass, tile_w * nout);
        let mut it_phi = next_row_chunks(&mut r_phi, tile_w);
        let mut it_ppf = row_ppf.chunks_mut(tile_w);
        let mut it_tp1 = row_tp1.chunks_mut(tile_w);
        let mut it_tp2 = row_tp2.chunks_mut(tile_w);
        let mut it_pzf = next_row_chunks(&mut r_pzf, tile_w);
        let mut it_zh = next_row_chunks(&mut r_zh, tile_w);
        let mut it_pv0 = row_pv0.chunks_mut(tile_w);
        let mut it_tv01 = row_tv01.chunks_mut(tile_w);
        let mut it_tv02 = row_tv02.chunks_mut(tile_w);
        let mut it_pv1 = next_row_chunks(&mut r_pv1, tile_w);
        let mut it_tv11 = next_row_chunks(&mut r_tv11, tile_w);
        let mut it_tv12 = next_row_chunks(&mut r_tv12, tile_w);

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
        o += 1;
    }
    out
}

#[inline(never)]
fn process_interp_tile_1d(
    col_start: usize,
    mut tile: InterpTile<'_>,
    chunk_levels: usize,
    f0_chunk: FloatSlice<'_>,
    f1_chunk: Option<FloatSlice<'_>>,
    ctx: &InterpCtx<'_>,
) {
    let tile_cols = tile.prev_pf.len();
    let mut f0_buf = RowBuf::new();
    let mut f1_buf = RowBuf::new();
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let ps_j = ctx.ps[j];
        if !ps_j.is_finite() || ps_j <= 0.0 {
            continue;
        }
        let orog_j = if ctx.orog.is_empty() {
            0.0
        } else {
            ctx.orog[j]
        };
        let off = j * chunk_levels;
        let f0_col = f0_chunk.read_slice_f64(off, chunk_levels, &mut f0_buf);
        let f1_col: &[f64] = match f1_chunk {
            Some(f1) => f1.read_slice_f64(off, chunk_levels, &mut f1_buf),
            None => &[],
        };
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
    f0_chunk: FloatSlice<'_>,
    f1_chunk: Option<FloatSlice<'_>>,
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
    let mut f0_buf = RowBuf::new();
    let mut f1_buf = RowBuf::new();
    for lk in (0..chunk_levels).rev() {
        let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
        let f0_row = f0_chunk.read_slice_f64(row_off, tile_cols, &mut f0_buf);
        let f1_row: &[f64] = match f1_chunk {
            Some(f1) => f1.read_slice_f64(row_off, tile_cols, &mut f1_buf),
            None => &[],
        };
        for lj in 0..tile_cols {
            let j = row_col_start + lj;
            let ps_j = ps_row[lj];
            if !ps_j.is_finite() || ps_j <= 0.0 {
                continue;
            }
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
    out0: &mut [f64],
    out1: &mut Option<&mut [f64]>,
    idx: usize,
    val0: f64,
    val1: f64,
) {
    out0[idx] = val0;
    if let Some(o1) = out1.as_deref_mut() {
        o1[idx] = val1;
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
    extrap: &PpExtrapConfig,
) -> (f64, f64) {
    match mode {
        VerticalStreamInterpMode::Ppq => (v0_k, 0.0),
        VerticalStreamInterpMode::Ppuv => (v0_k, v1_k),
        VerticalStreamInterpMode::Ppt { extrapolate } => {
            let tstar = v0_k;
            let v = if pt <= psurf {
                ppt_below_full_point(tstar, v0_k, lnp, ln_psurf, ln_pbot)
            } else if extrapolate {
                let zalpha =
                    ppt_extrap_alpha_with_config(0.0, v0_k, thermo.rd(), thermo.g(), extrap);
                ppt_extrap_below_surface(tstar, zalpha, lnp, ln_psurf)
            } else {
                v0_k
            };
            (v, 0.0)
        }
        VerticalStreamInterpMode::Ppgeop { extrapolate } => {
            let v = if pt <= psurf {
                let dep = ppgeop_below_full_dep(lnp, ln_psurf, ln_pbot, zfldf_k);
                ppgeop_from_dep(
                    orog_j,
                    zstzh,
                    pt,
                    lnp,
                    dep,
                    icao_zp,
                    thermo.rd(),
                    thermo.g(),
                )
            } else if extrapolate {
                let (ptstar, _) = ctstar_point_with_tc(v0_k, psurf, pf_bot, orog_j, thermo);
                let (ztstar, zalpha) = ppgeop_extrap_coeffs_with_config(
                    ptstar,
                    orog_j,
                    thermo.rd(),
                    thermo.g(),
                    extrap,
                );
                ppgeop_extrap_below_surface(orog_j, thermo.rd(), ztstar, zalpha, lnp, ln_psurf)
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
    // Exact hit on the lower bracket node: return the node value without touching
    // the upper node (weight 0), matching the monolithic `ppintp` short-circuit.
    let exact_hit = pt == p_hi;
    match mode {
        VerticalStreamInterpMode::Ppq if exact_hit => (prev_v0, 0.0),
        VerticalStreamInterpMode::Ppuv if exact_hit => (prev_v0, prev_v1),
        VerticalStreamInterpMode::Ppq => (ppq_linear_point(pt, p_lo, p_hi, v0_k, prev_v0), 0.0),
        VerticalStreamInterpMode::Ppuv => {
            ppuv_linear_point(lnp, lnp_lo, lnp_hi, v0_k, prev_v0, v1_k, prev_v1)
        }
        VerticalStreamInterpMode::Ppt { .. } => {
            let st_t = ppsta_t_fast(pt, lnp, icao_zp, thermo.rd(), thermo.g());
            let dev_hi = prev_v0 - st_hi;
            let t_val = if exact_hit || lnp == lnp_hi {
                st_t + dev_hi
            } else {
                let dev_lo = v0_k - st_lo;
                let zxx = if denom == 0.0 {
                    0.0
                } else {
                    (lnp_hi - lnp) / denom
                };
                st_t + dev_hi + (dev_lo - dev_hi) * ppt_interior_quad_shape(zxx, zgam)
            };
            (t_val, 0.0)
        }
        VerticalStreamInterpMode::Ppgeop { .. } => {
            let dep = if exact_hit {
                prev_zfldf
            } else {
                ppgeop_interior_dep(prev_zfldf, prev_v1, dev_k, lnp, lnp_hi, denom, zgam)
            };
            (
                ppgeop_from_dep(
                    orog_j,
                    st_hi,
                    pt,
                    lnp,
                    dep,
                    icao_zp,
                    thermo.rd(),
                    thermo.g(),
                ),
                0.0,
            )
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_top_point(
    mode: VerticalStreamInterpMode,
    nlev: usize,
    pt: f64,
    lnp: f64,
    lnp0: f64,
    st_0: f64,
    zstzh: f64,
    v0_k: f64,
    v1_k: f64,
    top_pf_1: f64,
    top_v0_1: f64,
    top_v1_1: f64,
    dev_k: f64,
    zfldf_k: f64,
    orog_j: f64,
    icao_zp: &[f64; 9],
    thermo: CustomThermo,
) -> (f64, f64) {
    match mode {
        VerticalStreamInterpMode::Ppq => (v0_k, 0.0),
        VerticalStreamInterpMode::Ppuv => {
            if nlev >= 2 {
                let ln_pf1 = top_pf_1.max(PP_PRESSURE_FLOOR).ln();
                let dlnp_top = lnp0 - LN_TOP_FLOOR;
                if ln_pf1 > lnp0 && dlnp_top > 0.0 && lnp != lnp0 {
                    let factor = ln_pf1 / (ln_pf1 - lnp0);
                    let u_syn0 = top_v0_1 + factor * (v0_k - top_v0_1);
                    let v_syn0 = top_v1_1 + factor * (v1_k - top_v1_1);
                    let dx = lnp - lnp0;
                    let inv_dlnp0 = 1.0 / dlnp_top;
                    let u_val = if v0_k == u_syn0 {
                        v0_k
                    } else {
                        v0_k + (v0_k - u_syn0) * dx * inv_dlnp0
                    };
                    let v_val = if v1_k == v_syn0 {
                        v1_k
                    } else {
                        v1_k + (v1_k - v_syn0) * dx * inv_dlnp0
                    };
                    (u_val, v_val)
                } else {
                    (v0_k, v1_k)
                }
            } else {
                (v0_k, v1_k)
            }
        }
        VerticalStreamInterpMode::Ppt { .. } => {
            let st_t = ppsta_t_fast(pt, lnp, icao_zp, thermo.rd(), thermo.g());
            (st_t + (v0_k - st_0), 0.0)
        }
        VerticalStreamInterpMode::Ppgeop { .. } => {
            let dep = ppgeop_top_dep(zfldf_k, dev_k, lnp, lnp0);
            (
                ppgeop_from_dep(
                    orog_j,
                    zstzh,
                    pt,
                    lnp,
                    dep,
                    icao_zp,
                    thermo.rd(),
                    thermo.g(),
                ),
                0.0,
            )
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
                pp_lnp_zgam(lnp_lo, lnp_hi, lnh, denom),
            ),
            VerticalStreamInterpMode::Ppgeop { .. } => {
                let psurf = ps_j.max(0.1);
                let zstzh = ppsta_icao_point_with_tc(psurf, psurf.ln(), ctx.icao_zp, ctx.thermo).1;
                (zstzh, 0.0, pp_lnp_zgam(lnp_lo, lnp_hi, lnh, denom))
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
    let p_t_raw = ctx.ak[k_glob] + ctx.bk[k_glob] * ps_j;
    let p_b_raw = ctx.ak[k_glob + 1] + ctx.bk[k_glob + 1] * ps_j;
    let (p_t, p_b) = if ctx.has_hydro {
        (p_t_raw, p_b_raw)
    } else {
        (
            if p_t_raw <= 0.0 {
                PP_PRESSURE_FLOOR
            } else {
                p_t_raw
            },
            if p_b_raw <= 0.0 {
                PP_PRESSURE_FLOOR
            } else {
                p_b_raw
            },
        )
    };
    let top_p = ctx.thermo.top_pressure();
    let pf_k = 0.5 * (p_t + p_b);
    let nout = ctx.nout;
    let out_base = lj * nout;

    let (phi_k, dev_k, zfldf_k) = if ctx.has_hydro {
        let (lnpr, alph) = eval_gphpre_layer_fast(p_t, p_b, k_glob == 0, p_t <= top_p, top_p);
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
                        &ctx.extrap,
                    );
                    let lev = order[cur];
                    write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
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
                        write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    }
                    cur += 1;
                }
            }
        }

        // Top extrapolation / PPITPQ quadratic when reaching k = 0
        if k_glob == 0 {
            let p_top0 = pf_k.max(PP_PRESSURE_FLOOR);
            if cur < nout && tp[cur] <= p_top0 {
                let (lnp0, st_0, zstzh) = prep_top_extrap(p_top0, ps_j, ctx);
                let top_v1_1 = if tile.top_v1_1.is_empty() {
                    0.0
                } else {
                    tile.top_v1_1[lj]
                };
                while cur < nout {
                    let pt = tp[cur];
                    if pt <= p_top0 {
                        let lnp = tlnp[cur];
                        let (val0, val1) = eval_top_point(
                            ctx.mode,
                            ctx.nlev,
                            pt,
                            lnp,
                            lnp0,
                            st_0,
                            zstzh,
                            v0_k,
                            v1_k,
                            tile.top_pf_1[lj],
                            tile.top_v0_1[lj],
                            top_v1_1,
                            dev_k,
                            zfldf_k,
                            orog_j,
                            ctx.icao_zp,
                            ctx.thermo,
                        );
                        let lev = order[cur];
                        write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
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
                            write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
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
                        &ctx.extrap,
                    );
                    write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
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
                    write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    tile.assigned[out_base + lev] = 1;
                }
            }
        }

        // Top extrapolation / PPITPQ quadratic when reaching k = 0
        if k_glob == 0 {
            let p_top0 = pf_k.max(PP_PRESSURE_FLOOR);
            let (lnp0, st_0, zstzh) = prep_top_extrap(p_top0, ps_j, ctx);
            let top_v1_1 = if tile.top_v1_1.is_empty() {
                0.0
            } else {
                tile.top_v1_1[lj]
            };
            let ppuv_itpq = if matches!(ctx.mode, VerticalStreamInterpMode::Ppuv) && ctx.nlev >= 3 {
                PpuvItpqParams::from_tile(tile, lj, p_top0)
            } else {
                None
            };

            for lev in 0..nout {
                let pt = tp[lev];
                if !pt.is_finite() {
                    if tile.assigned[out_base + lev] == 0 {
                        write_interp_out(
                            tile.out0,
                            &mut tile.out1,
                            out_base + lev,
                            f64::NAN,
                            f64::NAN,
                        );
                        tile.assigned[out_base + lev] = 1;
                    }
                    continue;
                }
                let lnp = tlnp[lev];
                if tile.assigned[out_base + lev] == 0 && pt <= p_top0 {
                    let (val0, val1) = eval_top_point(
                        ctx.mode,
                        ctx.nlev,
                        pt,
                        lnp,
                        lnp0,
                        st_0,
                        zstzh,
                        v0_k,
                        v1_k,
                        tile.top_pf_1[lj],
                        tile.top_v0_1[lj],
                        top_v1_1,
                        dev_k,
                        zfldf_k,
                        orog_j,
                        ctx.icao_zp,
                        ctx.thermo,
                    );
                    write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
                    tile.assigned[out_base + lev] = 1;
                }
                if let Some(ref p) = ppuv_itpq {
                    if pt < p.top_pf1 {
                        let (val0, val1) = p.eval(lnp, v0_k, v1_k);
                        write_interp_out(tile.out0, &mut tile.out1, out_base + lev, val0, val1);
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
            let (zden1, zden2) = ppitpq_dens(x1, x2, x3);
            Some(Self {
                top_pf1,
                x1,
                x2,
                x3,
                zden1,
                zden2,
                u2: tile.top_v0_1[lj],
                v2: tile.top_v1_1[lj],
                u3: tile.top_v0_2[lj],
                v3: tile.top_v1_2[lj],
            })
        } else {
            None
        }
    }

    #[inline(always)]
    fn eval(&self, lnp: f64, v0_k: f64, v1_k: f64) -> (f64, f64) {
        if lnp == self.x1 {
            return (v0_k, v1_k);
        }
        let (w1, w2) = ppitpq_weights(lnp, self.x1, self.x2, self.x3, self.zden1, self.zden2);
        let val0 = ppitpq_eval_with_weights(v0_k, self.u2, self.u3, w1, w2);
        let val1 = ppitpq_eval_with_weights(v1_k, self.v2, self.v3, w1, w2);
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

/// Monotonicity of 1D `dst_coords` for `O(log n)` segment range lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DstCoordOrder {
    Asc,
    Desc,
    General,
}

#[inline(always)]
fn seafloor_valid_range(b_depth: Option<f64>, positive_down: bool) -> (f64, f64) {
    match b_depth {
        None => (f64::NEG_INFINITY, f64::INFINITY),
        Some(h) if positive_down => {
            let tol = 4.0 * f64::EPSILON * h.abs();
            (f64::NEG_INFINITY, h + tol)
        }
        Some(h) => {
            let floor_z = if h > 0.0 { -h } else { h };
            let tol = 4.0 * f64::EPSILON * floor_z.abs();
            (floor_z - tol, f64::INFINITY)
        }
    }
}

#[inline]
fn dst_range_closed(dst: &[f64], order: DstCoordOrder, lo: f64, hi: f64) -> std::ops::Range<usize> {
    if lo > hi {
        return 0..0;
    }
    match order {
        DstCoordOrder::Asc => {
            let m_lo = dst.partition_point(|&z| z < lo);
            let m_hi = dst.partition_point(|&z| z <= hi);
            m_lo..m_hi
        }
        DstCoordOrder::Desc => {
            let m_lo = dst.partition_point(|&z| z > hi);
            let m_hi = dst.partition_point(|&z| z >= lo);
            m_lo..m_hi
        }
        DstCoordOrder::General => 0..dst.len(),
    }
}

#[inline]
fn dst_range_cells(
    dst_edges: &[f64],
    nout: usize,
    order: DstCoordOrder,
    a: f64,
    b: f64,
) -> std::ops::Range<usize> {
    match order {
        DstCoordOrder::Asc => {
            let m_lo = dst_edges.partition_point(|&z| z <= a).saturating_sub(1);
            let m_hi = dst_edges[..nout].partition_point(|&z| z < b);
            if m_lo < m_hi {
                m_lo..m_hi
            } else {
                0..0
            }
        }
        DstCoordOrder::Desc => {
            let m_lo = dst_edges.partition_point(|&z| z >= b).saturating_sub(1);
            let m_hi = dst_edges[..nout].partition_point(|&z| z > a);
            if m_lo < m_hi {
                m_lo..m_hi
            } else {
                0..0
            }
        }
        DstCoordOrder::General => 0..nout,
    }
}

/// Cross-chunk ocean vertical interpolation and conservative depth remapping accumulator.
///
/// In `OceanStreamMode::Isopycnal`, input depth coordinates (`src_z`) must be strictly
/// monotonic in the surface-to-bottom direction defined by `positive_down` (strictly
/// increasing when `positive_down == true`, strictly decreasing when `positive_down == false`),
/// both within each chunk and across chunk boundaries. For 3D depth arrays, land columns
/// (`is_land_bathymetry`) and non-finite or below-seafloor coordinates are masked.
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
    dst_order: DstCoordOrder,
    seam: ChunkSeamState,
    num: Vec<f64>,
    den: Vec<f64>,
    out: Vec<f64>,
    assigned: Vec<u8>,
    /// Running surface-downward density envelope for `IsopycnalInversionMode::MonotoneEnvelope`
    /// and extreme wet boundary tracking for `Clamp` extrapolation.
    sigma_env: Vec<f64>,
    first_coord: Vec<f64>,
    last_coord: Vec<f64>,
    last_mono_z: Vec<f64>,
    last_1d_z: f64,
    sign_1d: i8,
    first_val: Vec<f64>,
    last_val: Vec<f64>,
    has_wet: Vec<u8>,
    src_sign: Vec<i8>,
    /// Per-column 4-level rolling window `(z, v)` for exact online PCHIP derivatives
    /// (and `pchip_len` also tracks active wet-run length for 1-point exact hits).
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
        let is_cons = matches!(mode, OceanStreamMode::ConservativeDepth);
        let is_pchip = matches!(
            mode,
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Pchip,
                ..
            }
        );
        let dst_coords_f64: Vec<f64> = dst_coords.iter().map(|v| v.to_f64()).collect();
        if is_cons {
            if dst_is_1d {
                validate_ocean_edge_grid(&dst_coords_f64, nout, "target cell edges")?;
            } else {
                let stride = nout + 1;
                for j in 0..ncol {
                    validate_ocean_edge_grid(
                        &dst_coords_f64[j * stride..(j + 1) * stride],
                        nout,
                        "target cell edges",
                    )?;
                }
            }
        }
        let dst_order = if dst_is_1d && dst_coords_f64.iter().all(|v| v.is_finite()) {
            if dst_coords_f64.windows(2).all(|w| w[1] >= w[0]) {
                DstCoordOrder::Asc
            } else if dst_coords_f64.windows(2).all(|w| w[1] <= w[0]) {
                DstCoordOrder::Desc
            } else {
                DstCoordOrder::General
            }
        } else {
            DstCoordOrder::General
        };
        Ok(Self {
            ncol,
            nlev,
            nout,
            mode,
            positive_down,
            bottom_depth: bottom_depth.map(|b| b.to_vec()),
            dst_coords: dst_coords_f64,
            dst_is_1d,
            dst_order,
            seam,
            num: if is_cons {
                vec![0.0; out_elems]
            } else {
                Vec::new()
            },
            den: if is_cons {
                vec![0.0; out_elems]
            } else {
                Vec::new()
            },
            out: vec![f64::NAN; out_elems],
            assigned: vec![0; out_elems],
            sigma_env: vec![f64::NEG_INFINITY; ncol],
            first_coord: vec![f64::NAN; ncol],
            last_coord: vec![f64::NAN; ncol],
            last_mono_z: vec![f64::NAN; ncol],
            last_1d_z: f64::NAN,
            sign_1d: 0,
            first_val: vec![f64::NAN; ncol],
            last_val: vec![f64::NAN; ncol],
            has_wet: vec![0; ncol],
            src_sign: vec![0; ncol],
            pchip_z: if is_pchip {
                vec![0.0; ncol * 4]
            } else {
                Vec::new()
            },
            pchip_v: if is_pchip {
                vec![0.0; ncol * 4]
            } else {
                Vec::new()
            },
            pchip_len: if !is_cons { vec![0; ncol] } else { Vec::new() },
            pchip_d_prev: if is_pchip {
                vec![f64::NAN; ncol]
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
    ///
    /// In `OceanStreamMode::Isopycnal`, `coord_chunk` must be strictly ordered surface-to-bottom
    /// according to `positive_down` (`zk > prev` when `positive_down == true`, `zk < prev` when
    /// `positive_down == false`); violating chunks return `FullposError::InvalidArgument` without
    /// mutating accumulator state.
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
        self.update_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(values_chunk),
            P::as_float_slice(coord_chunk),
            coord_is_1d,
            temp_chunk.map(T::as_float_slice),
            sal_chunk.map(T::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Ingest top-down chunk `[k_start, k_stop)` using per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: FloatSliceIn<'_>,
        coord_chunk: FloatSliceIn<'_>,
        coord_is_1d: bool,
        temp_chunk: Option<FloatSliceIn<'_>>,
        sal_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let values_s = FloatSlice::from(values_chunk);
        let coord_s = FloatSlice::from(coord_chunk);
        let temp_s = temp_chunk.map(FloatSlice::from);
        let sal_s = sal_chunk.map(FloatSlice::from);
        ensure_not_consumed(self.consumed)?;
        self.seam.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        if n_outer * n_inner != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: (n_outer * n_inner).to_string(),
            });
        }
        if values_s.len() != self.ncol * chunk_levels {
            return Err(FullposError::DimensionMismatch {
                expected: format!("values_chunk len {}", self.ncol * chunk_levels),
                actual: values_s.len().to_string(),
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
        if coord_s.len() != exp_c_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("coord_chunk len {exp_c_len}"),
                actual: coord_s.len().to_string(),
            });
        }

        if matches!(self.mode, OceanStreamMode::Isopycnal { .. }) {
            let (Some(ts), Some(ss)) = (temp_s, sal_s) else {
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
            values_s,
            coord_s,
            coord_is_1d,
            temp_s,
            sal_s,
            n_outer,
            n_inner,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_inner(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: FloatSlice<'_>,
        coord_chunk: FloatSlice<'_>,
        coord_is_1d: bool,
        temp_chunk: Option<FloatSlice<'_>>,
        sal_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let chunk_levels = k_stop - k_start;
        let ncol = self.ncol;
        let nout = self.nout;
        let tile_w = stream_tile_cols().max(1);
        let use_par = should_parallelize(ncol * chunk_levels);
        let is_cons = matches!(self.mode, OceanStreamMode::ConservativeDepth);
        let mut coord_1d_scratch = RowBuf::new();
        let coord_1d_buf: &[f64] = if coord_is_1d {
            coord_chunk.read_slice_f64(
                0,
                if is_cons {
                    chunk_levels + 1
                } else {
                    chunk_levels
                },
                &mut coord_1d_scratch,
            )
        } else {
            &[]
        };
        if coord_is_1d
            && matches!(
                self.mode,
                OceanStreamMode::Depth { .. } | OceanStreamMode::Isopycnal { .. }
            )
        {
            let is_iso = matches!(self.mode, OceanStreamMode::Isopycnal { .. });
            let mut prev = self.last_1d_z;
            let mut sign = if is_iso {
                if self.positive_down {
                    1
                } else {
                    -1
                }
            } else {
                self.sign_1d
            };
            for (lk, &zk) in coord_1d_buf.iter().enumerate() {
                let k = k_start + lk;
                if !zk.is_finite() {
                    return Err(FullposError::InvalidArgument(format!(
                        "src_z[{k}] must be finite, got {zk}"
                    )));
                }
                if prev.is_finite() {
                    if is_iso {
                        let ordered = if self.positive_down {
                            zk > prev
                        } else {
                            zk < prev
                        };
                        if !ordered {
                            let dir = if self.positive_down {
                                "strictly increasing"
                            } else {
                                "strictly decreasing"
                            };
                            return Err(FullposError::InvalidArgument(format!(
                                "isopycnal streaming requires src_z to be {dir} surface-to-bottom when positive_down={} (got {prev}, {zk} at index {k})",
                                self.positive_down
                            )));
                        }
                    } else if sign == 0 {
                        if zk > prev {
                            sign = 1;
                        } else if zk < prev {
                            sign = -1;
                        } else {
                            return Err(FullposError::InvalidArgument(format!(
                                "src_z must be finite and strictly monotonic (got {prev}, {zk})"
                            )));
                        }
                    } else if (sign as f64) * zk <= (sign as f64) * prev {
                        return Err(FullposError::InvalidArgument(format!(
                            "src_z must be strictly monotonic at index {k}"
                        )));
                    }
                }
                prev = zk;
            }
            self.last_1d_z = prev;
            self.sign_1d = sign;
        }

        self.validate_ocean_chunk_coords(
            chunk_levels,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            n_outer,
            n_inner,
            tile_w,
        )?;

        let Self {
            mode,
            positive_down,
            bottom_depth,
            dst_coords,
            dst_is_1d,
            dst_order,
            seam,
            num,
            den,
            out,
            assigned,
            sigma_env,
            first_coord,
            last_coord,
            last_mono_z,
            first_val,
            last_val,
            has_wet,
            src_sign,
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
            mode: *mode,
            positive_down: *positive_down,
            bottom_depth: bottom_depth.as_deref(),
            dst_coords,
            dst_is_1d: *dst_is_1d,
            dst_order: *dst_order,
            coord_is_1d,
        };

        let (eff_outer, eff_inner) = if n_inner == 1 {
            (1, ncol)
        } else {
            (n_outer, n_inner)
        };
        let tiles = collect_ocean_tiles(
            num,
            den,
            out,
            assigned,
            sigma_env,
            first_coord,
            last_coord,
            last_mono_z,
            first_val,
            last_val,
            has_wet,
            src_sign,
            pchip_z,
            pchip_v,
            pchip_len,
            pchip_d_prev,
            prev_z,
            prev_v,
            prev_s,
            nout,
            eff_outer,
            eff_inner,
            tile_w,
        );
        dispatch_tiles(tiles, use_par, |(o, ci_start, tile)| {
            if n_inner == 1 {
                process_ocean_tile_1d(
                    ci_start,
                    tile,
                    chunk_levels,
                    is_cons,
                    coord_is_1d,
                    coord_1d_buf,
                    values_chunk,
                    coord_chunk,
                    temp_chunk,
                    sal_chunk,
                    &ctx,
                );
            } else {
                process_ocean_tile_strided(
                    o,
                    ci_start,
                    tile,
                    chunk_levels,
                    n_inner,
                    is_cons,
                    coord_is_1d,
                    coord_1d_buf,
                    values_chunk,
                    coord_chunk,
                    temp_chunk,
                    sal_chunk,
                    &ctx,
                );
            }
        });

        seam.commit_chunk_range(k_start, k_stop, 1)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_ocean_chunk_coords(
        &self,
        chunk_levels: usize,
        is_cons: bool,
        coord_is_1d: bool,
        coord_1d_buf: &[f64],
        values_chunk: FloatSlice<'_>,
        coord_chunk: FloatSlice<'_>,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
    ) -> Result<()> {
        if coord_is_1d && !is_cons {
            return Ok(());
        }
        let is_iso = matches!(self.mode, OceanStreamMode::Isopycnal { .. });
        let iso_sign: i8 = if self.positive_down { 1 } else { -1 };
        let use_par = should_parallelize(self.ncol.saturating_mul(chunk_levels));
        let bottom_depth = self.bottom_depth.as_deref();
        if n_inner == 1 {
            let range_w = balanced_chunk_size(self.ncol, tile_w, 4_096);
            if is_cons {
                try_par_for_each_range_dyn(self.ncol, range_w, use_par, &|j0, j1| {
                    let mut v_buf = RowBuf::new();
                    let mut c_buf = RowBuf::new();
                    for j in j0..j1 {
                        if bottom_depth
                            .is_some_and(|b| is_land_bathymetry(b[j], self.positive_down))
                        {
                            continue;
                        }
                        let v_col =
                            values_chunk.read_slice_f64(j * chunk_levels, chunk_levels, &mut v_buf);
                        let c_src = if coord_is_1d {
                            coord_1d_buf
                        } else {
                            let c_len = chunk_levels + 1;
                            coord_chunk.read_slice_f64(j * c_len, c_len, &mut c_buf)
                        };
                        let mut hw = self.has_wet[j];
                        let mut ss = self.src_sign[j];
                        let mut lc = self.last_coord[j];
                        for lk in 0..chunk_levels {
                            if !validate_ocean_cons_step(
                                v_col[lk],
                                c_src[lk],
                                c_src[lk + 1],
                                &mut hw,
                                &mut ss,
                                &mut lc,
                            ) {
                                return Err(ocean_mono_err());
                            }
                        }
                    }
                    Ok(())
                })
            } else if bottom_depth.is_none() {
                try_par_for_each_range_dyn(self.ncol, range_w, use_par, &|j0, j1| {
                    let mut c_buf = RowBuf::new();
                    for j in j0..j1 {
                        let c_src =
                            coord_chunk.read_slice_f64(j * chunk_levels, chunk_levels, &mut c_buf);
                        let mut ss = if is_iso { iso_sign } else { self.src_sign[j] };
                        let mut lc = self.last_mono_z[j];
                        let mut idx = 0usize;
                        while (ss == 0 || !lc.is_finite()) && idx < c_src.len() {
                            if !validate_ocean_depth_step_range(
                                f64::NEG_INFINITY,
                                f64::INFINITY,
                                c_src[idx],
                                &mut ss,
                                &mut lc,
                            ) {
                                return Err(ocean_coord_mono_err(is_iso, self.positive_down));
                            }
                            idx += 1;
                        }
                        let tail = &c_src[idx..];
                        if ss > 0 {
                            for &zk in tail {
                                if zk > lc {
                                    if zk.is_finite() {
                                        lc = zk;
                                    }
                                } else if zk.is_finite() {
                                    return Err(ocean_coord_mono_err(is_iso, self.positive_down));
                                }
                            }
                        } else if ss < 0 {
                            for &zk in tail {
                                if zk < lc {
                                    if zk.is_finite() {
                                        lc = zk;
                                    }
                                } else if zk.is_finite() {
                                    return Err(ocean_coord_mono_err(is_iso, self.positive_down));
                                }
                            }
                        }
                    }
                    Ok(())
                })
            } else {
                try_par_for_each_range_dyn(self.ncol, range_w, use_par, &|j0, j1| {
                    let mut c_buf = RowBuf::new();
                    for j in j0..j1 {
                        let b_depth = bottom_depth.map(|b| b[j]);
                        if let Some(h) = b_depth {
                            if is_land_bathymetry(h, self.positive_down) {
                                continue;
                            }
                        }
                        let (floor_min, floor_max) =
                            seafloor_valid_range(b_depth, self.positive_down);
                        let c_src =
                            coord_chunk.read_slice_f64(j * chunk_levels, chunk_levels, &mut c_buf);
                        let mut ss = if is_iso { iso_sign } else { self.src_sign[j] };
                        let mut lc = self.last_mono_z[j];
                        for &zk in c_src {
                            if !validate_ocean_depth_step_range(
                                floor_min, floor_max, zk, &mut ss, &mut lc,
                            ) {
                                return Err(ocean_coord_mono_err(is_iso, self.positive_down));
                            }
                        }
                    }
                    Ok(())
                })
            }
        } else {
            let tiles_per_outer = n_inner.div_ceil(tile_w);
            let total_tiles = n_outer.saturating_mul(tiles_per_outer);
            if is_cons {
                try_par_for_each_range_dyn(total_tiles, 1, use_par, &|t0, t1| {
                    let mut v_buf = RowBuf::new();
                    let mut e0_buf = RowBuf::new();
                    let mut e1_buf = RowBuf::new();
                    let mut hw_buf = Vec::with_capacity(tile_w);
                    let mut ss_buf = Vec::with_capacity(tile_w);
                    let mut lc_buf = Vec::with_capacity(tile_w);
                    let mut land_buf = Vec::with_capacity(tile_w);
                    for t in t0..t1 {
                        let o = t / tiles_per_outer;
                        let ci_start = (t % tiles_per_outer) * tile_w;
                        let tile_cols = (n_inner - ci_start).min(tile_w);
                        let row_col_start = o * n_inner + ci_start;
                        hw_buf.clear();
                        hw_buf.extend_from_slice(
                            &self.has_wet[row_col_start..row_col_start + tile_cols],
                        );
                        ss_buf.clear();
                        ss_buf.extend_from_slice(
                            &self.src_sign[row_col_start..row_col_start + tile_cols],
                        );
                        lc_buf.clear();
                        lc_buf.extend_from_slice(
                            &self.last_coord[row_col_start..row_col_start + tile_cols],
                        );
                        let has_bathy = bottom_depth.is_some();
                        if let Some(bd) = bottom_depth {
                            land_buf.clear();
                            for &h in &bd[row_col_start..row_col_start + tile_cols] {
                                land_buf.push(is_land_bathymetry(h, self.positive_down) as u8);
                            }
                        }
                        if coord_is_1d {
                            for lk in 0..chunk_levels {
                                let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
                                let v_row =
                                    values_chunk.read_slice_f64(row_off, tile_cols, &mut v_buf);
                                let e0 = coord_1d_buf[lk];
                                let e1 = coord_1d_buf[lk + 1];
                                for lj in 0..tile_cols {
                                    if has_bathy && land_buf[lj] != 0 {
                                        continue;
                                    }
                                    if !validate_ocean_cons_step(
                                        v_row[lj],
                                        e0,
                                        e1,
                                        &mut hw_buf[lj],
                                        &mut ss_buf[lj],
                                        &mut lc_buf[lj],
                                    ) {
                                        return Err(ocean_mono_err());
                                    }
                                }
                            }
                        } else {
                            for lk in 0..chunk_levels {
                                let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
                                let v_row =
                                    values_chunk.read_slice_f64(row_off, tile_cols, &mut v_buf);
                                let c0_off = (o * (chunk_levels + 1) + lk) * n_inner + ci_start;
                                let e0_row =
                                    coord_chunk.read_slice_f64(c0_off, tile_cols, &mut e0_buf);
                                let e1_row = coord_chunk.read_slice_f64(
                                    c0_off + n_inner,
                                    tile_cols,
                                    &mut e1_buf,
                                );
                                if has_bathy {
                                    for lj in 0..tile_cols {
                                        if land_buf[lj] != 0 {
                                            continue;
                                        }
                                        if !validate_ocean_cons_step(
                                            v_row[lj],
                                            e0_row[lj],
                                            e1_row[lj],
                                            &mut hw_buf[lj],
                                            &mut ss_buf[lj],
                                            &mut lc_buf[lj],
                                        ) {
                                            return Err(ocean_mono_err());
                                        }
                                    }
                                } else {
                                    for lj in 0..tile_cols {
                                        if !validate_ocean_cons_step(
                                            v_row[lj],
                                            e0_row[lj],
                                            e1_row[lj],
                                            &mut hw_buf[lj],
                                            &mut ss_buf[lj],
                                            &mut lc_buf[lj],
                                        ) {
                                            return Err(ocean_mono_err());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })
            } else {
                try_par_for_each_range_dyn(total_tiles, 1, use_par, &|t0, t1| {
                    let mut z_buf = RowBuf::new();
                    let mut ss_buf = Vec::with_capacity(tile_w);
                    let mut lc_buf = Vec::with_capacity(tile_w);
                    let mut lo_buf = Vec::with_capacity(tile_w);
                    let mut hi_buf = Vec::with_capacity(tile_w);
                    let mut land_buf = Vec::with_capacity(tile_w);
                    for t in t0..t1 {
                        let o = t / tiles_per_outer;
                        let ci_start = (t % tiles_per_outer) * tile_w;
                        let tile_cols = (n_inner - ci_start).min(tile_w);
                        let row_col_start = o * n_inner + ci_start;
                        ss_buf.clear();
                        if is_iso {
                            ss_buf.resize(tile_cols, iso_sign);
                        } else {
                            ss_buf.extend_from_slice(
                                &self.src_sign[row_col_start..row_col_start + tile_cols],
                            );
                        }
                        lc_buf.clear();
                        lc_buf.extend_from_slice(
                            &self.last_mono_z[row_col_start..row_col_start + tile_cols],
                        );
                        if let Some(bd) = bottom_depth {
                            lo_buf.clear();
                            hi_buf.clear();
                            land_buf.clear();
                            for &h in &bd[row_col_start..row_col_start + tile_cols] {
                                let is_land = is_land_bathymetry(h, self.positive_down);
                                land_buf.push(is_land as u8);
                                let (lo, hi) = seafloor_valid_range(Some(h), self.positive_down);
                                lo_buf.push(lo);
                                hi_buf.push(hi);
                            }
                            for lk in 0..chunk_levels {
                                let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
                                let z_row =
                                    coord_chunk.read_slice_f64(row_off, tile_cols, &mut z_buf);
                                for lj in 0..tile_cols {
                                    if land_buf[lj] != 0 {
                                        continue;
                                    }
                                    if !validate_ocean_depth_step_range(
                                        lo_buf[lj],
                                        hi_buf[lj],
                                        z_row[lj],
                                        &mut ss_buf[lj],
                                        &mut lc_buf[lj],
                                    ) {
                                        return Err(ocean_coord_mono_err(
                                            is_iso,
                                            self.positive_down,
                                        ));
                                    }
                                }
                            }
                        } else {
                            for lk in 0..chunk_levels {
                                let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
                                let z_row =
                                    coord_chunk.read_slice_f64(row_off, tile_cols, &mut z_buf);
                                for lj in 0..tile_cols {
                                    if !validate_ocean_depth_step_range(
                                        f64::NEG_INFINITY,
                                        f64::INFINITY,
                                        z_row[lj],
                                        &mut ss_buf[lj],
                                        &mut lc_buf[lj],
                                    ) {
                                        return Err(ocean_coord_mono_err(
                                            is_iso,
                                            self.positive_down,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })
            }
        }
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
            + self.first_coord.len()
            + self.last_coord.len()
            + self.last_mono_z.len()
            + self.first_val.len()
            + self.last_val.len()
            + self.pchip_z.len()
            + self.pchip_v.len()
            + self.pchip_d_prev.len()
            + self.bottom_depth.as_ref().map_or(0, Vec::len)) as u64)
            * 8
            + (self.assigned.len()
                + self.has_wet.len()
                + self.src_sign.len()
                + self.pchip_len.len()) as u64
            + self.seam.memory_bytes();
        let n_in = match self.mode {
            OceanStreamMode::Isopycnal { .. } => 3_u64,
            _ => 1_u64,
        };
        let per_level_input_bytes = n_in
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
        let tile_scratch_bytes =
            (fullpos_core::active_rayon_threads().max(1) as u64) * (stream_tile_cols() as u64) * 16;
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
        reset_vec_with(&mut self.first_coord, self.ncol, f64::NAN);
        reset_vec_with(&mut self.last_coord, self.ncol, f64::NAN);
        reset_vec_with(&mut self.last_mono_z, self.ncol, f64::NAN);
        self.last_1d_z = f64::NAN;
        self.sign_1d = 0;
        reset_vec_with(&mut self.first_val, self.ncol, f64::NAN);
        reset_vec_with(&mut self.last_val, self.ncol, f64::NAN);
        reset_vec_with(&mut self.has_wet, self.ncol, 0);
        reset_vec_with(&mut self.src_sign, self.ncol, 0);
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
        reset_vec_with(&mut self.pchip_len, if !is_cons { self.ncol } else { 0 }, 0);
        reset_vec_with(
            &mut self.pchip_d_prev,
            if is_pchip { self.ncol } else { 0 },
            f64::NAN,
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
        drop(std::mem::take(&mut self.first_coord));
        drop(std::mem::take(&mut self.last_coord));
        drop(std::mem::take(&mut self.last_mono_z));
        drop(std::mem::take(&mut self.first_val));
        drop(std::mem::take(&mut self.last_val));
        drop(std::mem::take(&mut self.has_wet));
        drop(std::mem::take(&mut self.src_sign));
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

        match self.mode {
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Pchip,
                ..
            } => {
                par_chunks_mut_2(
                    out,
                    assigned,
                    tile_out_elems,
                    use_par,
                    |start, out_tile, ass_tile| {
                        self.finalize_ocean_pchip_tile(
                            start / tile_out_elems,
                            tile_w,
                            out_tile,
                            ass_tile,
                        );
                    },
                );
            }
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Linear,
                ..
            }
            | OceanStreamMode::Isopycnal { .. } => {
                let is_iso = matches!(self.mode, OceanStreamMode::Isopycnal { .. });
                let prev_coord = if is_iso {
                    self.seam.field_seam_slice(1, 0)?
                } else {
                    self.seam.coord_seam_slice(0)?
                };
                let prev_v = self.seam.field_seam_slice(0, 0)?;
                par_chunks_mut_2(
                    out,
                    assigned,
                    tile_out_elems,
                    use_par,
                    |start, out_tile, ass_tile| {
                        self.finalize_ocean_single_point_tile(
                            start / tile_out_elems,
                            tile_w,
                            is_iso,
                            prev_coord,
                            prev_v,
                            out_tile,
                            ass_tile,
                        );
                    },
                );
            }
            OceanStreamMode::ConservativeDepth => {}
        }
        match self.mode {
            OceanStreamMode::ConservativeDepth => {
                par_chunks_mut(out, tile_out_elems, use_par, |start, out_tile| {
                    finalize_ocean_cons_tile(out_tile, &den[start..start + out_tile.len()]);
                });
            }
            OceanStreamMode::Depth { extrapolate, .. }
            | OceanStreamMode::Isopycnal { extrapolate, .. } => {
                if extrapolate == OceanExtrapolateMode::Clamp {
                    par_chunks_mut(out, tile_out_elems, use_par, |start, out_tile| {
                        let t_idx = start / tile_out_elems;
                        self.finalize_ocean_clamp_tile(
                            t_idx,
                            tile_w,
                            out_tile,
                            &assigned[start..start + out_tile.len()],
                        );
                    });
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
            if plen == 0 {
                continue;
            }
            let pbase = j * 4;
            let out_base = lj * nout;
            let dst_off = if self.dst_is_1d { 0 } else { j * nout };
            let b_depth = self.bottom_depth.as_ref().map(|b| b[j]);
            flush_ocean_pchip_tail(
                plen,
                &self.pchip_z[pbase..pbase + plen],
                &self.pchip_v[pbase..pbase + plen],
                &self.dst_coords[dst_off..dst_off + nout],
                self.dst_order,
                b_depth,
                self.positive_down,
                &mut out_tile[out_base..out_base + nout],
                &mut ass_tile[out_base..out_base + nout],
            );
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn finalize_ocean_single_point_tile(
        &self,
        t_idx: usize,
        tile_w: usize,
        is_iso: bool,
        prev_coord: &[f64],
        prev_v: &[f64],
        out_tile: &mut [f64],
        ass_tile: &mut [u8],
    ) {
        let nout = self.nout;
        let col_start = t_idx * tile_w;
        let tile_cols = out_tile.len() / nout;
        let overwrite = matches!(
            self.mode,
            OceanStreamMode::Isopycnal {
                inversion_mode: IsopycnalInversionMode::DeepestCrossing,
                ..
            }
        );
        for lj in 0..tile_cols {
            let j = col_start + lj;
            if self.pchip_len[j] != 1 {
                continue;
            }
            let c0 = prev_coord[j];
            let v0 = prev_v[j];
            if !c0.is_finite() || !v0.is_finite() {
                continue;
            }
            let out_base = lj * nout;
            let dst_off = if self.dst_is_1d { 0 } else { j * nout };
            let b_depth = if is_iso {
                None
            } else {
                self.bottom_depth.as_ref().map(|b| b[j])
            };
            emit_single_point_match(
                c0,
                v0,
                &self.dst_coords[dst_off..dst_off + nout],
                self.dst_order,
                b_depth,
                self.positive_down,
                &mut out_tile[out_base..out_base + nout],
                &mut ass_tile[out_base..out_base + nout],
                overwrite,
            );
        }
    }

    #[inline(never)]
    fn finalize_ocean_clamp_tile(
        &self,
        t_idx: usize,
        tile_w: usize,
        out_tile: &mut [f64],
        ass_tile: &[u8],
    ) {
        let nout = self.nout;
        let col_start = t_idx * tile_w;
        let tile_cols = out_tile.len() / nout;
        let is_iso = matches!(self.mode, OceanStreamMode::Isopycnal { .. });
        for lj in 0..tile_cols {
            let j = col_start + lj;
            if self.has_wet[j] == 0 {
                continue;
            }
            let local_base = lj * nout;
            let global_base = j * nout;
            let fz = self.first_coord[j];
            let lz = self.last_coord[j];
            let asc = lz >= fz;
            let b_depth = self.bottom_depth.as_ref().map(|b| b[j]);
            let (floor_min, floor_max) = if !is_iso {
                seafloor_valid_range(b_depth, self.positive_down)
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            };
            for m in 0..nout {
                if ass_tile[local_base + m] != 0 {
                    continue;
                }
                let target = self.dst_coords[if self.dst_is_1d { m } else { global_base + m }];
                if !target.is_finite() || target < floor_min || target > floor_max {
                    continue;
                }
                if asc {
                    if target <= fz {
                        out_tile[local_base + m] = self.first_val[j];
                    } else if target >= lz {
                        out_tile[local_base + m] = self.last_val[j];
                    }
                } else if target >= fz {
                    out_tile[local_base + m] = self.first_val[j];
                } else if target <= lz {
                    out_tile[local_base + m] = self.last_val[j];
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

#[allow(clippy::too_many_arguments)]
fn run_ocean_tile_1d_with<F>(
    col_start: usize,
    tile: &mut OceanTile<'_>,
    chunk_levels: usize,
    is_cons: bool,
    coord_is_1d: bool,
    coord_1d_buf: &[f64],
    values_chunk: FloatSlice<'_>,
    coord_chunk: FloatSlice<'_>,
    temp_chunk: Option<FloatSlice<'_>>,
    sal_chunk: Option<FloatSlice<'_>>,
    ctx: &OceanCtx<'_>,
    mut step_fn: F,
) where
    F: FnMut(
        &mut OceanTile<'_>,
        usize,
        usize,
        Option<f64>,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        &OceanCtx<'_>,
    ),
{
    let tile_cols = tile.has_wet.len();
    let mut v_buf = RowBuf::new();
    let mut c_buf = RowBuf::new();
    let mut t_buf = RowBuf::new();
    let mut s_buf = RowBuf::new();

    for lj in 0..tile_cols {
        let j = col_start + lj;
        let b_depth = ctx.bottom_depth.map(|b| b[j]);
        if let Some(h) = b_depth {
            if is_land_bathymetry(h, ctx.positive_down) {
                continue;
            }
        }
        let v_off = j * chunk_levels;
        let v_col = values_chunk.read_slice_f64(v_off, chunk_levels, &mut v_buf);
        let c_col: &[f64] = if !coord_is_1d {
            let (c_off, c_len) = if is_cons {
                (j * (chunk_levels + 1), chunk_levels + 1)
            } else {
                (v_off, chunk_levels)
            };
            coord_chunk.read_slice_f64(c_off, c_len, &mut c_buf)
        } else {
            &[]
        };
        let t_col: &[f64] = match temp_chunk {
            Some(tc) => tc.read_slice_f64(v_off, chunk_levels, &mut t_buf),
            None => &[],
        };
        let s_col: &[f64] = match sal_chunk {
            Some(sc) => sc.read_slice_f64(v_off, chunk_levels, &mut s_buf),
            None => &[],
        };
        let c_src = if coord_is_1d { coord_1d_buf } else { c_col };
        for lk in 0..chunk_levels {
            let val = v_col[lk];
            let (e0, e1, zk) = if is_cons {
                (c_src[lk], c_src[lk + 1], 0.0)
            } else {
                (0.0, 0.0, c_src[lk])
            };
            let tk = if t_col.is_empty() { 0.0 } else { t_col[lk] };
            let sk = if s_col.is_empty() { 0.0 } else { s_col[lk] };
            step_fn(tile, lj, j, b_depth, val, e0, e1, zk, tk, sk, ctx);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_ocean_tile_1d(
    col_start: usize,
    mut tile: OceanTile<'_>,
    chunk_levels: usize,
    is_cons: bool,
    coord_is_1d: bool,
    coord_1d_buf: &[f64],
    values_chunk: FloatSlice<'_>,
    coord_chunk: FloatSlice<'_>,
    temp_chunk: Option<FloatSlice<'_>>,
    sal_chunk: Option<FloatSlice<'_>>,
    ctx: &OceanCtx<'_>,
) {
    match ctx.mode {
        OceanStreamMode::ConservativeDepth => run_ocean_tile_1d_with(
            col_start,
            &mut tile,
            chunk_levels,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            None,
            None,
            ctx,
            |tile, lj, j, b_depth, val, e0, e1, _zk, _tk, _sk, ctx| {
                step_ocean_cons_level(tile, lj, j, b_depth, val, e0, e1, ctx);
            },
        ),
        OceanStreamMode::Depth {
            method: OceanDepthMethod::Linear,
            ..
        } => run_ocean_tile_1d_with(
            col_start,
            &mut tile,
            chunk_levels,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            None,
            None,
            ctx,
            |tile, lj, j, b_depth, val, _e0, _e1, zk, _tk, _sk, ctx| {
                step_ocean_depth_linear_level(tile, lj, j, b_depth, val, zk, ctx);
            },
        ),
        OceanStreamMode::Depth {
            method: OceanDepthMethod::Pchip,
            ..
        } => run_ocean_tile_1d_with(
            col_start,
            &mut tile,
            chunk_levels,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            None,
            None,
            ctx,
            |tile, lj, j, b_depth, val, _e0, _e1, zk, _tk, _sk, ctx| {
                step_ocean_depth_pchip_level(tile, lj, j, b_depth, val, zk, ctx);
            },
        ),
        OceanStreamMode::Isopycnal {
            eos,
            p_ref,
            inversion_mode,
            ..
        } => run_ocean_tile_1d_with(
            col_start,
            &mut tile,
            chunk_levels,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            temp_chunk,
            sal_chunk,
            ctx,
            |tile, lj, j, b_depth, val, _e0, _e1, zk, tk, sk, ctx| {
                step_ocean_isopycnal_level(
                    tile,
                    lj,
                    j,
                    b_depth,
                    val,
                    zk,
                    tk,
                    sk,
                    eos,
                    p_ref,
                    inversion_mode,
                    ctx,
                );
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ocean_tile_strided_with<F>(
    o: usize,
    ci_start: usize,
    tile: &mut OceanTile<'_>,
    chunk_levels: usize,
    n_inner: usize,
    is_cons: bool,
    coord_is_1d: bool,
    coord_1d_buf: &[f64],
    values_chunk: FloatSlice<'_>,
    coord_chunk: FloatSlice<'_>,
    temp_chunk: Option<FloatSlice<'_>>,
    sal_chunk: Option<FloatSlice<'_>>,
    ctx: &OceanCtx<'_>,
    mut step_fn: F,
) where
    F: FnMut(
        &mut OceanTile<'_>,
        usize,
        usize,
        Option<f64>,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        &OceanCtx<'_>,
    ),
{
    let tile_cols = tile.has_wet.len();
    let row_col_start = o * n_inner + ci_start;
    let mut v_buf = RowBuf::new();
    let mut t_buf = RowBuf::new();
    let mut s_buf = RowBuf::new();
    let mut e0_buf = RowBuf::new();
    let mut e1_buf = RowBuf::new();
    let mut z_buf = RowBuf::new();

    for lk in 0..chunk_levels {
        let row_off = (o * chunk_levels + lk) * n_inner + ci_start;
        let v_row = values_chunk.read_slice_f64(row_off, tile_cols, &mut v_buf);
        let t_row: &[f64] = match temp_chunk {
            Some(tc) => tc.read_slice_f64(row_off, tile_cols, &mut t_buf),
            None => &[],
        };
        let s_row: &[f64] = match sal_chunk {
            Some(sc) => sc.read_slice_f64(row_off, tile_cols, &mut s_buf),
            None => &[],
        };
        let (e0_1d, e1_1d, z_1d) = if coord_is_1d {
            if is_cons {
                (coord_1d_buf[lk], coord_1d_buf[lk + 1], 0.0)
            } else {
                (0.0, 0.0, coord_1d_buf[lk])
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        let (e0_row, e1_row, z_row): (&[f64], &[f64], &[f64]) = if !coord_is_1d {
            if is_cons {
                let c0_off = (o * (chunk_levels + 1) + lk) * n_inner + ci_start;
                let c1_off = c0_off + n_inner;
                (
                    coord_chunk.read_slice_f64(c0_off, tile_cols, &mut e0_buf),
                    coord_chunk.read_slice_f64(c1_off, tile_cols, &mut e1_buf),
                    &[],
                )
            } else {
                (
                    &[],
                    &[],
                    coord_chunk.read_slice_f64(row_off, tile_cols, &mut z_buf),
                )
            }
        } else {
            (&[], &[], &[])
        };

        for lj in 0..tile_cols {
            let j = row_col_start + lj;
            let b_depth = ctx.bottom_depth.map(|b| b[j]);
            if let Some(h) = b_depth {
                if is_land_bathymetry(h, ctx.positive_down) {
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
            step_fn(tile, lj, j, b_depth, val, e0, e1, zk, tk, sk, ctx);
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
    values_chunk: FloatSlice<'_>,
    coord_chunk: FloatSlice<'_>,
    temp_chunk: Option<FloatSlice<'_>>,
    sal_chunk: Option<FloatSlice<'_>>,
    ctx: &OceanCtx<'_>,
) {
    match ctx.mode {
        OceanStreamMode::ConservativeDepth => run_ocean_tile_strided_with(
            o,
            ci_start,
            &mut tile,
            chunk_levels,
            n_inner,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            None,
            None,
            ctx,
            |tile, lj, j, b_depth, val, e0, e1, _zk, _tk, _sk, ctx| {
                step_ocean_cons_level(tile, lj, j, b_depth, val, e0, e1, ctx);
            },
        ),
        OceanStreamMode::Depth {
            method: OceanDepthMethod::Linear,
            ..
        } => run_ocean_tile_strided_with(
            o,
            ci_start,
            &mut tile,
            chunk_levels,
            n_inner,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            None,
            None,
            ctx,
            |tile, lj, j, b_depth, val, _e0, _e1, zk, _tk, _sk, ctx| {
                step_ocean_depth_linear_level(tile, lj, j, b_depth, val, zk, ctx);
            },
        ),
        OceanStreamMode::Depth {
            method: OceanDepthMethod::Pchip,
            ..
        } => run_ocean_tile_strided_with(
            o,
            ci_start,
            &mut tile,
            chunk_levels,
            n_inner,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            None,
            None,
            ctx,
            |tile, lj, j, b_depth, val, _e0, _e1, zk, _tk, _sk, ctx| {
                step_ocean_depth_pchip_level(tile, lj, j, b_depth, val, zk, ctx);
            },
        ),
        OceanStreamMode::Isopycnal {
            eos,
            p_ref,
            inversion_mode,
            ..
        } => run_ocean_tile_strided_with(
            o,
            ci_start,
            &mut tile,
            chunk_levels,
            n_inner,
            is_cons,
            coord_is_1d,
            coord_1d_buf,
            values_chunk,
            coord_chunk,
            temp_chunk,
            sal_chunk,
            ctx,
            |tile, lj, j, b_depth, val, _e0, _e1, zk, tk, sk, ctx| {
                step_ocean_isopycnal_level(
                    tile,
                    lj,
                    j,
                    b_depth,
                    val,
                    zk,
                    tk,
                    sk,
                    eos,
                    p_ref,
                    inversion_mode,
                    ctx,
                );
            },
        ),
    }
}

const OCEAN_MONO_ERR_MSG: &str =
    "ocean source coordinates must be strictly monotonic and non-overlapping across wet levels";

#[cold]
#[inline(never)]
fn ocean_mono_err() -> FullposError {
    FullposError::InvalidArgument(OCEAN_MONO_ERR_MSG.to_string())
}

#[cold]
#[inline(never)]
fn ocean_coord_mono_err(is_iso: bool, positive_down: bool) -> FullposError {
    if !is_iso {
        return ocean_mono_err();
    }
    let dir = if positive_down {
        "strictly increasing"
    } else {
        "strictly decreasing"
    };
    FullposError::InvalidArgument(format!(
        "isopycnal streaming requires {dir} surface-to-bottom depth coordinates across wet levels when positive_down={positive_down}"
    ))
}

#[inline(always)]
fn validate_ocean_cons_step(
    val: f64,
    e0: f64,
    e1: f64,
    has_wet: &mut u8,
    src_sign: &mut i8,
    last_coord: &mut f64,
) -> bool {
    if !val.is_finite() || !e0.is_finite() || !e1.is_finite() {
        return true;
    }
    let sign = *src_sign;
    if *has_wet != 0 {
        let prev_edge = *last_coord;
        if sign > 0 {
            if e0 >= prev_edge && e1 >= e0 {
                *last_coord = e1;
                return true;
            }
        } else if sign < 0 && e0 <= prev_edge && e1 <= e0 {
            *last_coord = e1;
            return true;
        }
    }
    let (a_raw, b_raw) = if sign > 0 {
        (e0, e1)
    } else if sign < 0 {
        (e1, e0)
    } else if e1 > e0 {
        *src_sign = 1;
        (e0, e1)
    } else if e1 < e0 {
        *src_sign = -1;
        (e1, e0)
    } else {
        (e0, e1)
    };
    if b_raw < a_raw {
        return false;
    }
    let cur_sign = *src_sign;
    if *has_wet != 0 {
        let prev_edge = *last_coord;
        let tol = 1.0e-12 * prev_edge.abs().max(1.0);
        if (cur_sign >= 0 && a_raw < prev_edge - tol) || (cur_sign < 0 && b_raw > prev_edge + tol) {
            return false;
        }
    }
    if b_raw > a_raw || cur_sign != 0 {
        *has_wet = 1;
        *last_coord = if cur_sign < 0 { a_raw } else { b_raw };
    }
    true
}

#[inline(always)]
fn validate_ocean_depth_step_range(
    floor_min: f64,
    floor_max: f64,
    zk: f64,
    src_sign: &mut i8,
    last_mono_z: &mut f64,
) -> bool {
    if !zk.is_finite() || zk < floor_min || zk > floor_max {
        return true;
    }
    let prev = *last_mono_z;
    if prev.is_finite() {
        let sign = *src_sign;
        if sign == 0 {
            if zk > prev {
                *src_sign = 1;
            } else if zk < prev {
                *src_sign = -1;
            } else {
                return false;
            }
        } else if !((sign as f64) * zk > (sign as f64) * prev) {
            return false;
        }
    }
    *last_mono_z = zk;
    true
}

struct OceanCtx<'a> {
    nout: usize,
    mode: OceanStreamMode,
    positive_down: bool,
    bottom_depth: Option<&'a [f64]>,
    dst_coords: &'a [f64],
    dst_is_1d: bool,
    dst_order: DstCoordOrder,
    coord_is_1d: bool,
}

fn validate_ocean_edge_grid(edges: &[f64], ncells: usize, label: &str) -> Result<()> {
    let mut asc = true;
    for m in 0..ncells {
        let e0 = edges[m];
        let e1 = edges[m + 1];
        if e0.is_finite() && e1.is_finite() && e0 != e1 {
            asc = e1 > e0;
            break;
        }
    }
    let mut prev_d = f64::NEG_INFINITY;
    for step in 0..ncells {
        let m = if asc { step } else { ncells - 1 - step };
        let e0 = edges[m];
        let e1 = edges[m + 1];
        if !e0.is_finite() || !e1.is_finite() {
            continue;
        }
        let (c, d) = if asc { (e0, e1) } else { (e1, e0) };
        if d < c {
            return Err(FullposError::InvalidArgument(format!(
                "{label} must be monotonic (cell {m}: [{e0}, {e1}])"
            )));
        }
        if prev_d.is_finite() && c < prev_d - 1.0e-12 * prev_d.abs().max(1.0) {
            return Err(FullposError::InvalidArgument(format!(
                "overlapping or non-monotonic {label} near cell {m}"
            )));
        }
        prev_d = d;
    }
    Ok(())
}

#[inline(always)]
fn update_ocean_depth_mono_state(tile: &mut OceanTile<'_>, lj: usize, zk: f64) {
    let prev = tile.last_mono_z[lj];
    if prev.is_finite() && tile.src_sign[lj] == 0 {
        if zk > prev {
            tile.src_sign[lj] = 1;
        } else if zk < prev {
            tile.src_sign[lj] = -1;
        }
    }
    tile.last_mono_z[lj] = zk;
}

struct OceanTile<'a> {
    num: &'a mut [f64],
    den: &'a mut [f64],
    out: &'a mut [f64],
    assigned: &'a mut [u8],
    sigma_env: &'a mut [f64],
    first_coord: &'a mut [f64],
    last_coord: &'a mut [f64],
    last_mono_z: &'a mut [f64],
    first_val: &'a mut [f64],
    last_val: &'a mut [f64],
    has_wet: &'a mut [u8],
    src_sign: &'a mut [i8],
    pchip_z: &'a mut [f64],
    pchip_v: &'a mut [f64],
    pchip_len: &'a mut [u8],
    pchip_d_prev: &'a mut [f64],
    prev_z: &'a mut [f64],
    prev_v: &'a mut [f64],
    prev_s: &'a mut [f64],
}

#[allow(clippy::too_many_arguments)]
fn collect_ocean_tiles<'a>(
    num: &'a mut [f64],
    den: &'a mut [f64],
    out: &'a mut [f64],
    assigned: &'a mut [u8],
    sigma_env: &'a mut [f64],
    first_coord: &'a mut [f64],
    last_coord: &'a mut [f64],
    last_mono_z: &'a mut [f64],
    first_val: &'a mut [f64],
    last_val: &'a mut [f64],
    has_wet: &'a mut [u8],
    src_sign: &'a mut [i8],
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
    if n_outer == 0 || n_inner == 0 {
        return Vec::new();
    }
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut tiles = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_num = (!num.is_empty()).then(|| num.chunks_exact_mut(n_inner * nout));
    let mut r_den = (!den.is_empty()).then(|| den.chunks_exact_mut(n_inner * nout));
    let mut r_out = out.chunks_exact_mut(n_inner * nout);
    let mut r_ass = assigned.chunks_exact_mut(n_inner * nout);
    let mut r_sig = sigma_env.chunks_exact_mut(n_inner);
    let mut r_fc = first_coord.chunks_exact_mut(n_inner);
    let mut r_lc = last_coord.chunks_exact_mut(n_inner);
    let mut r_lmz = last_mono_z.chunks_exact_mut(n_inner);
    let mut r_fv = first_val.chunks_exact_mut(n_inner);
    let mut r_lv = last_val.chunks_exact_mut(n_inner);
    let mut r_hw = has_wet.chunks_exact_mut(n_inner);
    let mut r_ss = src_sign.chunks_exact_mut(n_inner);
    let mut r_pz = (!pchip_z.is_empty()).then(|| pchip_z.chunks_exact_mut(n_inner * 4));
    let mut r_pv = (!pchip_v.is_empty()).then(|| pchip_v.chunks_exact_mut(n_inner * 4));
    let mut r_pl = (!pchip_len.is_empty()).then(|| pchip_len.chunks_exact_mut(n_inner));
    let mut r_pd = (!pchip_d_prev.is_empty()).then(|| pchip_d_prev.chunks_exact_mut(n_inner));
    let mut r_prz = prev_z.chunks_exact_mut(n_inner);
    let mut r_prv = prev_v.chunks_exact_mut(n_inner);
    let mut r_prs = (!prev_s.is_empty()).then(|| prev_s.chunks_exact_mut(n_inner));

    let mut o = 0usize;
    while let (
        Some(row_out),
        Some(row_ass),
        Some(row_sig),
        Some(row_fc),
        Some(row_lc),
        Some(row_lmz),
        Some(row_fv),
        Some(row_lv),
        Some(row_hw),
        Some(row_ss),
        Some(row_prz),
        Some(row_prv),
    ) = (
        r_out.next(),
        r_ass.next(),
        r_sig.next(),
        r_fc.next(),
        r_lc.next(),
        r_lmz.next(),
        r_fv.next(),
        r_lv.next(),
        r_hw.next(),
        r_ss.next(),
        r_prz.next(),
        r_prv.next(),
    ) {
        if o >= n_outer {
            break;
        }
        let mut it_num = next_row_chunks(&mut r_num, tile_w * nout);
        let mut it_den = next_row_chunks(&mut r_den, tile_w * nout);
        let mut it_out = row_out.chunks_mut(tile_w * nout);
        let mut it_ass = row_ass.chunks_mut(tile_w * nout);
        let mut it_sig = row_sig.chunks_mut(tile_w);
        let mut it_fc = row_fc.chunks_mut(tile_w);
        let mut it_lc = row_lc.chunks_mut(tile_w);
        let mut it_lmz = row_lmz.chunks_mut(tile_w);
        let mut it_fv = row_fv.chunks_mut(tile_w);
        let mut it_lv = row_lv.chunks_mut(tile_w);
        let mut it_hw = row_hw.chunks_mut(tile_w);
        let mut it_ss = row_ss.chunks_mut(tile_w);
        let mut it_pz = next_row_chunks(&mut r_pz, tile_w * 4);
        let mut it_pv = next_row_chunks(&mut r_pv, tile_w * 4);
        let mut it_pl = next_row_chunks(&mut r_pl, tile_w);
        let mut it_pd = next_row_chunks(&mut r_pd, tile_w);
        let mut it_prz = row_prz.chunks_mut(tile_w);
        let mut it_prv = row_prv.chunks_mut(tile_w);
        let mut it_prs = next_row_chunks(&mut r_prs, tile_w);

        let mut t_idx = 0usize;
        while let (
            Some(out_c),
            Some(ass),
            Some(sig),
            Some(fc),
            Some(lc),
            Some(lmz),
            Some(fv),
            Some(lv),
            Some(hw),
            Some(ss),
            Some(prz),
            Some(prv),
        ) = (
            it_out.next(),
            it_ass.next(),
            it_sig.next(),
            it_fc.next(),
            it_lc.next(),
            it_lmz.next(),
            it_fv.next(),
            it_lv.next(),
            it_hw.next(),
            it_ss.next(),
            it_prz.next(),
            it_prv.next(),
        ) {
            tiles.push((
                o,
                t_idx * tile_w,
                OceanTile {
                    num: next_opt_chunk(&mut it_num),
                    den: next_opt_chunk(&mut it_den),
                    out: out_c,
                    assigned: ass,
                    sigma_env: sig,
                    first_coord: fc,
                    last_coord: lc,
                    last_mono_z: lmz,
                    first_val: fv,
                    last_val: lv,
                    has_wet: hw,
                    src_sign: ss,
                    pchip_z: next_opt_chunk(&mut it_pz),
                    pchip_v: next_opt_chunk(&mut it_pv),
                    pchip_len: next_opt_chunk(&mut it_pl),
                    pchip_d_prev: next_opt_chunk(&mut it_pd),
                    prev_z: prz,
                    prev_v: prv,
                    prev_s: next_opt_chunk(&mut it_prs),
                },
            ));
            t_idx += 1;
        }
        o += 1;
    }
    tiles
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_ocean_cons_level(
    tile: &mut OceanTile<'_>,
    lj: usize,
    j: usize,
    b_depth: Option<f64>,
    val: f64,
    e0: f64,
    e1: f64,
    ctx: &OceanCtx<'_>,
) {
    if !val.is_finite() || !e0.is_finite() || !e1.is_finite() {
        return;
    }
    let sign = tile.src_sign[lj];
    let (a_raw, b_raw) = if sign > 0 {
        (e0, e1)
    } else if sign < 0 {
        (e1, e0)
    } else if e1 > e0 {
        tile.src_sign[lj] = 1;
        (e0, e1)
    } else if e1 < e0 {
        tile.src_sign[lj] = -1;
        (e1, e0)
    } else {
        (e0, e1)
    };
    let cur_sign = tile.src_sign[lj];
    if b_raw > a_raw || cur_sign != 0 {
        tile.has_wet[lj] = 1;
        tile.last_coord[lj] = if cur_sign < 0 { a_raw } else { b_raw };
    }
    let (mut a, mut b) = (a_raw, b_raw);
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
    let nout = ctx.nout;
    let out_base = lj * nout;
    let d_base = if ctx.dst_is_1d { 0 } else { j * (nout + 1) };
    let dst_edges = &ctx.dst_coords[d_base..d_base + nout + 1];
    let range = dst_range_cells(dst_edges, nout, ctx.dst_order, a, b);
    if ctx.dst_order != DstCoordOrder::General {
        let asc = ctx.dst_order == DstCoordOrder::Asc;
        for m in range {
            let d0 = dst_edges[m];
            let d1 = dst_edges[m + 1];
            let (da, db) = if asc { (d0, d1) } else { (d1, d0) };
            let ov = fmin_fast(b, db) - fmax_fast(a, da);
            if ov > 0.0 {
                tile.num[out_base + m] += val * ov;
                tile.den[out_base + m] += ov;
            }
        }
    } else {
        for m in 0..nout {
            let d0 = dst_edges[m];
            let d1 = dst_edges[m + 1];
            if !d0.is_finite() || !d1.is_finite() {
                continue;
            }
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
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_ocean_depth_linear_level(
    tile: &mut OceanTile<'_>,
    lj: usize,
    j: usize,
    b_depth: Option<f64>,
    val: f64,
    zk: f64,
    ctx: &OceanCtx<'_>,
) {
    let nout = ctx.nout;
    let out_base = lj * nout;
    let dst_off = if ctx.dst_is_1d { 0 } else { j * nout };
    let dst_slice = &ctx.dst_coords[dst_off..dst_off + nout];
    let (floor_min, floor_max) = seafloor_valid_range(b_depth, ctx.positive_down);
    let coord_valid = zk.is_finite() && zk >= floor_min && zk <= floor_max;
    if !ctx.coord_is_1d && coord_valid {
        update_ocean_depth_mono_state(tile, lj, zk);
    }
    let wet = coord_valid && val.is_finite();
    if !wet {
        if tile.pchip_len[lj] == 1 && tile.prev_z[lj].is_finite() && tile.prev_v[lj].is_finite() {
            emit_single_point_match(
                tile.prev_z[lj],
                tile.prev_v[lj],
                dst_slice,
                ctx.dst_order,
                b_depth,
                ctx.positive_down,
                &mut tile.out[out_base..out_base + nout],
                &mut tile.assigned[out_base..out_base + nout],
                false,
            );
        }
        tile.pchip_len[lj] = 0;
        tile.prev_z[lj] = f64::NAN;
        tile.prev_v[lj] = f64::NAN;
        return;
    }
    if tile.has_wet[lj] == 0 {
        tile.first_coord[lj] = zk;
        tile.first_val[lj] = val;
        tile.has_wet[lj] = 1;
    }
    tile.last_coord[lj] = zk;
    tile.last_val[lj] = val;
    tile.pchip_len[lj] = tile.pchip_len[lj].saturating_add(1).min(2);

    let pz = tile.prev_z[lj];
    let pv = tile.prev_v[lj];
    if pz.is_finite() && pv.is_finite() {
        let (z_lo, z_hi) = if pz <= zk { (pz, zk) } else { (zk, pz) };
        if ctx.dst_order != DstCoordOrder::General {
            let eff_lo = fmax_fast(z_lo, floor_min);
            let eff_hi = fmin_fast(z_hi, floor_max);
            let range = dst_range_closed(dst_slice, ctx.dst_order, eff_lo, eff_hi);
            for m in range {
                if tile.assigned[out_base + m] == 0 {
                    let zq = dst_slice[m];
                    let w = (zq - pz) / (zk - pz);
                    tile.out[out_base + m] = (1.0 - w) * pv + w * val;
                    tile.assigned[out_base + m] = 1;
                }
            }
        } else {
            for m in 0..nout {
                let zq = dst_slice[m];
                if !zq.is_finite() || zq < floor_min || zq > floor_max {
                    continue;
                }
                if zq >= z_lo && zq <= z_hi && tile.assigned[out_base + m] == 0 {
                    let w = (zq - pz) / (zk - pz);
                    tile.out[out_base + m] = (1.0 - w) * pv + w * val;
                    tile.assigned[out_base + m] = 1;
                }
            }
        }
    }
    tile.prev_z[lj] = zk;
    tile.prev_v[lj] = val;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_ocean_depth_pchip_level(
    tile: &mut OceanTile<'_>,
    lj: usize,
    j: usize,
    b_depth: Option<f64>,
    val: f64,
    zk: f64,
    ctx: &OceanCtx<'_>,
) {
    let nout = ctx.nout;
    let out_base = lj * nout;
    let dst_off = if ctx.dst_is_1d { 0 } else { j * nout };
    let dst_slice = &ctx.dst_coords[dst_off..dst_off + nout];
    let (floor_min, floor_max) = seafloor_valid_range(b_depth, ctx.positive_down);
    let coord_valid = zk.is_finite() && zk >= floor_min && zk <= floor_max;
    if !ctx.coord_is_1d && coord_valid {
        update_ocean_depth_mono_state(tile, lj, zk);
    }
    let wet = coord_valid && val.is_finite();
    if !wet {
        let pbase = lj * 4;
        let plen = tile.pchip_len[lj] as usize;
        if plen > 0 {
            flush_ocean_pchip_tail(
                plen,
                &tile.pchip_z[pbase..pbase + plen],
                &tile.pchip_v[pbase..pbase + plen],
                dst_slice,
                ctx.dst_order,
                b_depth,
                ctx.positive_down,
                &mut tile.out[out_base..out_base + nout],
                &mut tile.assigned[out_base..out_base + nout],
            );
        }
        tile.pchip_d_prev[lj] = f64::NAN;
        tile.pchip_len[lj] = 0;
        tile.prev_z[lj] = f64::NAN;
        tile.prev_v[lj] = f64::NAN;
        return;
    }
    if tile.has_wet[lj] == 0 {
        tile.first_coord[lj] = zk;
        tile.first_val[lj] = val;
        tile.has_wet[lj] = 1;
    }
    tile.last_coord[lj] = zk;
    tile.last_val[lj] = val;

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

    if plen == 3 && !tile.pchip_d_prev[lj].is_finite() {
        let x = &tile.pchip_z[pbase..pbase + 3];
        let y = &tile.pchip_v[pbase..pbase + 3];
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
            dst_slice,
            ctx.dst_order,
            b_depth,
            ctx.positive_down,
            &mut tile.out[out_base..out_base + nout],
            &mut tile.assigned[out_base..out_base + nout],
        );
        tile.pchip_d_prev[lj] = d1;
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
            dst_slice,
            ctx.dst_order,
            b_depth,
            ctx.positive_down,
            &mut tile.out[out_base..out_base + nout],
            &mut tile.assigned[out_base..out_base + nout],
        );
        tile.pchip_d_prev[lj] = d2;
    }
    tile.prev_z[lj] = zk;
    tile.prev_v[lj] = val;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_ocean_isopycnal_level(
    tile: &mut OceanTile<'_>,
    lj: usize,
    j: usize,
    b_depth: Option<f64>,
    val: f64,
    zk: f64,
    tk: f64,
    sk: f64,
    eos: OceanEos,
    p_ref: f64,
    inversion_mode: IsopycnalInversionMode,
    ctx: &OceanCtx<'_>,
) {
    let nout = ctx.nout;
    let out_base = lj * nout;
    let dst_off = if ctx.dst_is_1d { 0 } else { j * nout };
    let dst_slice = &ctx.dst_coords[dst_off..dst_off + nout];
    let (floor_min, floor_max) = seafloor_valid_range(b_depth, ctx.positive_down);
    let coord_valid = zk.is_finite() && zk >= floor_min && zk <= floor_max;
    if !ctx.coord_is_1d && coord_valid {
        update_ocean_depth_mono_state(tile, lj, zk);
    }
    let wet = coord_valid && val.is_finite() && tk.is_finite() && sk.is_finite();
    let flush_and_reset = |tile: &mut OceanTile<'_>| {
        if tile.pchip_len[lj] == 1 && tile.prev_s[lj].is_finite() && tile.prev_v[lj].is_finite() {
            emit_single_point_match(
                tile.prev_s[lj],
                tile.prev_v[lj],
                dst_slice,
                ctx.dst_order,
                None,
                ctx.positive_down,
                &mut tile.out[out_base..out_base + nout],
                &mut tile.assigned[out_base..out_base + nout],
                inversion_mode == IsopycnalInversionMode::DeepestCrossing,
            );
        }
        tile.pchip_len[lj] = 0;
        tile.prev_z[lj] = f64::NAN;
        tile.prev_v[lj] = f64::NAN;
        tile.prev_s[lj] = f64::NAN;
    };
    if !wet {
        flush_and_reset(tile);
        return;
    }
    let sig_k = ocean_potential_density_point(tk, sk, p_ref, eos, true);
    if !sig_k.is_finite() {
        flush_and_reset(tile);
        return;
    }
    if inversion_mode == IsopycnalInversionMode::MonotoneEnvelope {
        if sig_k <= tile.sigma_env[lj] {
            return;
        }
        tile.sigma_env[lj] = sig_k;
        if tile.has_wet[lj] == 0 {
            tile.first_coord[lj] = sig_k;
            tile.first_val[lj] = val;
            tile.has_wet[lj] = 1;
        }
        tile.last_coord[lj] = sig_k;
        tile.last_val[lj] = val;
    } else if tile.has_wet[lj] == 0 {
        tile.first_coord[lj] = sig_k;
        tile.first_val[lj] = val;
        tile.last_coord[lj] = sig_k;
        tile.last_val[lj] = val;
        tile.has_wet[lj] = 1;
    } else {
        if sig_k < tile.first_coord[lj] {
            tile.first_coord[lj] = sig_k;
            tile.first_val[lj] = val;
        }
        if sig_k > tile.last_coord[lj] {
            tile.last_coord[lj] = sig_k;
            tile.last_val[lj] = val;
        }
    }
    tile.pchip_len[lj] = tile.pchip_len[lj].saturating_add(1).min(2);

    let ps = tile.prev_s[lj];
    let pv = tile.prev_v[lj];
    if ps.is_finite() && pv.is_finite() {
        let (s_lo, s_hi) = if ps <= sig_k {
            (ps, sig_k)
        } else {
            (sig_k, ps)
        };
        let ds = sig_k - ps;
        let deepest = inversion_mode == IsopycnalInversionMode::DeepestCrossing;
        let range = dst_range_closed(dst_slice, ctx.dst_order, s_lo, s_hi);
        for m in range {
            let sq = dst_slice[m];
            if sq >= s_lo && sq <= s_hi && (deepest || tile.assigned[out_base + m] == 0) {
                let w = if ds.abs() > 0.0 {
                    (sq - ps) / ds
                } else if deepest {
                    1.0
                } else {
                    0.0
                };
                tile.out[out_base + m] = (1.0 - w) * pv + w * val;
                tile.assigned[out_base + m] = 1;
            }
        }
    }
    tile.prev_z[lj] = zk;
    tile.prev_v[lj] = val;
    tile.prev_s[lj] = sig_k;
}

#[allow(clippy::too_many_arguments)]
fn emit_single_point_match(
    c0: f64,
    v0: f64,
    dst_coords: &[f64],
    dst_order: DstCoordOrder,
    b_depth: Option<f64>,
    positive_down: bool,
    out: &mut [f64],
    assigned: &mut [u8],
    overwrite: bool,
) {
    let tol = 1.0e-12 * c0.abs().max(1.0);
    let (floor_min, floor_max) = seafloor_valid_range(b_depth, positive_down);
    if dst_order != DstCoordOrder::General {
        let eff_lo = fmax_fast(c0 - tol, floor_min);
        let eff_hi = fmin_fast(c0 + tol, floor_max);
        let range = dst_range_closed(dst_coords, dst_order, eff_lo, eff_hi);
        for m in range {
            if overwrite || assigned[m] == 0 {
                out[m] = v0;
                assigned[m] = 1;
            }
        }
    } else {
        for (m, &zq) in dst_coords.iter().enumerate() {
            if (!overwrite && assigned[m] != 0)
                || !zq.is_finite()
                || zq < floor_min
                || zq > floor_max
            {
                continue;
            }
            if (zq - c0).abs() <= tol {
                out[m] = v0;
                assigned[m] = 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_ocean_pchip_tail(
    plen: usize,
    x: &[f64],
    y: &[f64],
    dst_coords: &[f64],
    dst_order: DstCoordOrder,
    b_depth: Option<f64>,
    positive_down: bool,
    out: &mut [f64],
    assigned: &mut [u8],
) {
    if plen == 1 {
        emit_single_point_match(
            x[0],
            y[0],
            dst_coords,
            dst_order,
            b_depth,
            positive_down,
            out,
            assigned,
            false,
        );
    } else if plen == 2 {
        let slope = (y[1] - y[0]) / (x[1] - x[0]);
        emit_hermite_segment(
            x[0],
            x[1],
            y[0],
            y[1],
            slope,
            slope,
            dst_coords,
            dst_order,
            b_depth,
            positive_down,
            out,
            assigned,
        );
    } else if plen >= 3 {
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
            dst_coords,
            dst_order,
            b_depth,
            positive_down,
            out,
            assigned,
        );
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
    dst_order: DstCoordOrder,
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
    let (floor_min, floor_max) = seafloor_valid_range(b_depth, positive_down);
    if dst_order != DstCoordOrder::General {
        let eff_lo = fmax_fast(z_lo, floor_min);
        let eff_hi = fmin_fast(z_hi, floor_max);
        let range = dst_range_closed(dst_coords, dst_order, eff_lo, eff_hi);
        for m in range {
            if assigned[m] == 0 {
                out[m] = eval_hermite(x0, x1, y0, y1, d0, d1, dst_coords[m]);
                assigned[m] = 1;
            }
        }
    } else {
        for (m, &zq) in dst_coords.iter().enumerate() {
            if assigned[m] != 0 || !zq.is_finite() || zq < floor_min || zq > floor_max {
                continue;
            }
            if zq >= z_lo && zq <= z_hi {
                out[m] = eval_hermite(x0, x1, y0, y1, d0, d1, zq);
                assigned[m] = 1;
            }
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

#[cfg(test)]
mod streaming_remap_parity_tests {
    use super::*;
    use crate::conservative_remap::{
        conservative_remap_hybrid_to_pressures_strided, conservative_remap_pressures_strided,
    };
    use crate::ocean::{
        ocean_vertical_interp_depth, ocean_vertical_interp_isopycnal, StridedLayout,
    };
    use crate::pp_chain::{pressure_ppgeop, pressure_ppq, pressure_ppt, pressure_ppuv};

    fn assert_slice_close_nan(got: &[f64], exp: &[f64], tol: f64, label: &str) {
        assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            } else {
                assert!(
                    (g - e).abs() <= tol * e.abs().max(1.0),
                    "{label}[{i}]: got={g}, exp={e}, diff={}",
                    (g - e).abs()
                );
            }
        }
    }

    #[test]
    fn ocean_clamp_positive_up_isopycnal_dry_top_pchip_and_nan_gap_parity() {
        // 1. Depth PCHIP + Clamp + bottom_depth + dry-top + interior NaN gap
        let z = vec![10.0, 20.0, 40.0, 70.0, 90.0, 110.0, 140.0, 170.0];
        let ncol = 3usize;
        let nlev = z.len();
        let vals = vec![
            // col 0: all wet
            20.0,
            18.0,
            15.0,
            12.0,
            10.0,
            8.0,
            6.0,
            5.0,
            // col 1: dry-top (k=0,1 NaN) + interior NaN at k=4
            f64::NAN,
            f64::NAN,
            16.0,
            13.0,
            f64::NAN,
            9.0,
            7.0,
            5.5,
            // col 2: isolated single wet point at k=3
            f64::NAN,
            f64::NAN,
            f64::NAN,
            11.5,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ];
        let bottom = vec![100.0, 180.0, 150.0];
        let dst = vec![2.0, 25.0, 55.0, 70.0, 95.0, 120.0, 185.0];

        for method in [OceanDepthMethod::Linear, OceanDepthMethod::Pchip] {
            for extrapolate in [OceanExtrapolateMode::Nan, OceanExtrapolateMode::Clamp] {
                let mono = ocean_vertical_interp_depth(
                    &vals,
                    ncol,
                    nlev,
                    StridedLayout::Uniform1D(&z),
                    StridedLayout::Uniform1D(&dst),
                    dst.len(),
                    method,
                    extrapolate,
                    Some(&bottom),
                )
                .expect("mono depth");
                let mut acc = StreamingOceanVerticalAccumulator::new(
                    OceanStreamMode::Depth {
                        method,
                        extrapolate,
                    },
                    ncol,
                    nlev,
                    &dst,
                    true,
                    dst.len(),
                    Some(&bottom),
                    true,
                    8,
                )
                .expect("acc depth");
                for (ks, ke) in [(0, 3), (3, 5), (5, 8)] {
                    let cl = ke - ks;
                    let mut vc = vec![0.0_f64; ncol * cl];
                    for j in 0..ncol {
                        vc[j * cl..(j + 1) * cl]
                            .copy_from_slice(&vals[j * nlev + ks..j * nlev + ke]);
                    }
                    acc.update_chunk(ks, ke, &vc, &z[ks..ke], true, None, None, ncol, 1)
                        .expect("update depth");
                }
                let streamed = acc.finalize_with_consume(true).expect("finalize depth");
                assert_slice_close_nan(
                    &streamed,
                    &mono,
                    1e-12,
                    &format!("ocean depth {method:?} {extrapolate:?}"),
                );
            }
        }

        // 2. Positive-upward elevation (descending top-to-bottom AND ascending bottom-to-top)
        let z_up_desc: Vec<f64> = z.iter().map(|&v| -v).collect();
        let dst_up: Vec<f64> = dst.iter().map(|&v| -v).collect();
        let mono_up = crate::ocean::ocean_vertical_interp_depth_strided(
            &vals,
            ncol,
            nlev,
            1,
            StridedLayout::Uniform1D(&z_up_desc),
            StridedLayout::Uniform1D(&dst_up),
            dst_up.len(),
            OceanDepthMethod::Pchip,
            OceanExtrapolateMode::Clamp,
            Some(crate::ocean::SurfaceLayout::Full2D(&bottom)),
            Some(false),
        )
        .expect("mono depth up");
        let mut acc_up = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Pchip,
                extrapolate: OceanExtrapolateMode::Clamp,
            },
            ncol,
            nlev,
            &dst_up,
            true,
            dst_up.len(),
            Some(&bottom),
            false,
            8,
        )
        .expect("acc up");
        for (ks, ke) in [(0, 4), (4, 8)] {
            let cl = ke - ks;
            let mut vc = vec![0.0_f64; ncol * cl];
            for j in 0..ncol {
                vc[j * cl..(j + 1) * cl].copy_from_slice(&vals[j * nlev + ks..j * nlev + ke]);
            }
            acc_up
                .update_chunk(ks, ke, &vc, &z_up_desc[ks..ke], true, None, None, ncol, 1)
                .expect("update up");
        }
        let streamed_up = acc_up.finalize_with_consume(true).expect("finalize up");
        assert_slice_close_nan(&streamed_up, &mono_up, 1e-12, "ocean positive_down=false");

        // 3. Isopycnal with Clamp + inversions + interior NaN gap
        let temp = vec![
            22.0,
            20.0,
            17.0,
            13.0,
            9.0,
            6.0, // col 0: stably stratified
            21.0,
            22.5,
            20.0,
            f64::NAN,
            12.0,
            8.0, // col 1: inversion + gap
        ];
        let sal = vec![35.0; 12];
        let z_iso = vec![0.0, 10.0, 30.0, 60.0, 100.0, 150.0];
        let rho =
            crate::ocean::ocean_potential_density(&temp, &sal, None, 0.0, OceanEos::Teos10, true)
                .expect("rho");
        let target_sig = vec![23.0, 25.0, 26.2, 29.0];
        for inv_mode in [
            IsopycnalInversionMode::MonotoneEnvelope,
            IsopycnalInversionMode::FirstCrossing,
            IsopycnalInversionMode::DeepestCrossing,
        ] {
            let mono_iso = ocean_vertical_interp_isopycnal(
                StridedLayout::Uniform1D(&z_iso),
                &rho,
                2,
                6,
                &target_sig,
                OceanDepthMethod::Linear,
                inv_mode,
                OceanExtrapolateMode::Clamp,
            )
            .expect("mono iso");
            let mut acc_iso = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Isopycnal {
                    eos: OceanEos::Teos10,
                    p_ref: 0.0,
                    inversion_mode: inv_mode,
                    extrapolate: OceanExtrapolateMode::Clamp,
                },
                2,
                6,
                &target_sig,
                true,
                target_sig.len(),
                Some(&[200.0, 200.0]),
                true,
                8,
            )
            .expect("acc iso");
            for (ks, ke) in [(0, 3), (3, 6)] {
                let cl = ke - ks;
                let mut vc = vec![0.0_f64; 2 * cl];
                let mut tc = vec![0.0_f64; 2 * cl];
                let mut sc = vec![0.0_f64; 2 * cl];
                for j in 0..2 {
                    vc[j * cl..(j + 1) * cl].copy_from_slice(&z_iso[ks..ke]);
                    tc[j * cl..(j + 1) * cl].copy_from_slice(&temp[j * 6 + ks..j * 6 + ke]);
                    sc[j * cl..(j + 1) * cl].copy_from_slice(&sal[j * 6 + ks..j * 6 + ke]);
                }
                acc_iso
                    .update_chunk(
                        ks,
                        ke,
                        &vc,
                        &z_iso[ks..ke],
                        true,
                        Some(&tc),
                        Some(&sc),
                        2,
                        1,
                    )
                    .expect("update iso");
            }
            let got_iso = acc_iso.finalize_with_consume(true).expect("finalize iso");
            assert_slice_close_nan(
                &got_iso,
                &mono_iso,
                1e-12,
                &format!("isopycnal {inv_mode:?}"),
            );
        }
    }

    #[test]
    fn conservative_remap_single_nan_isolation_and_descending_ppm_parity() {
        let p_src_asc = vec![
            0.0, 10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0, 60_000.0, 70_000.0, 80_000.0,
            90_000.0, 100_000.0,
        ];
        let p_src_desc: Vec<f64> = p_src_asc.iter().copied().rev().collect();
        let p_tgt = vec![
            0.0, 12_000.0, 25_000.0, 40_000.0, 55_000.0, 72_000.0, 90_000.0, 110_000.0,
        ];
        let ncol = 4usize;
        let nlev = 10usize;
        let nout = p_tgt.len() - 1;
        let q_asc = vec![
            // col 0: interior NaN at k=4
            210.0,
            220.0,
            230.0,
            240.0,
            f64::NAN,
            260.0,
            270.0,
            280.0,
            290.0,
            300.0,
            // col 1: all NaN
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            // col 2: bottom NaN + top NaN
            f64::NAN,
            220.0,
            235.0,
            250.0,
            265.0,
            280.0,
            295.0,
            310.0,
            f64::NAN,
            f64::NAN,
            // col 3: all finite affine profile
            105.0,
            115.0,
            125.0,
            135.0,
            145.0,
            155.0,
            165.0,
            175.0,
            185.0,
            195.0,
        ];
        let mut q_desc = vec![0.0_f64; q_asc.len()];
        for j in 0..ncol {
            for k in 0..nlev {
                q_desc[j * nlev + (nlev - 1 - k)] = q_asc[j * nlev + k];
            }
        }

        for (is_desc, p_src, q_in) in [(false, &p_src_asc, &q_asc), (true, &p_src_desc, &q_desc)] {
            for oob in [
                OutOfBoundsPolicy::Nan,
                OutOfBoundsPolicy::Renormalize,
                OutOfBoundsPolicy::Clamp,
            ] {
                for method in [
                    ConservativeRemapMethod::PiecewiseConstant,
                    ConservativeRemapMethod::Ppm,
                ] {
                    let cfg = ConservativeRemapConfig {
                        method,
                        out_of_bounds: oob,
                        positive_definite: false,
                    };
                    let mono = conservative_remap_pressures_strided(
                        q_in, ncol, nlev, 1, p_src, true, &p_tgt, nout, true, cfg,
                    )
                    .expect("mono remap");
                    let mut acc = StreamingConservativeRemapAccumulator::new_pressures(
                        ncol,
                        nlev,
                        Some(p_src.as_slice()),
                        &p_tgt,
                        true,
                        nout,
                        cfg,
                        8,
                    )
                    .expect("acc remap");
                    for (ks, ke) in [(0, 3), (3, 7), (7, 10)] {
                        let cl = ke - ks;
                        let mut qc = vec![0.0_f64; ncol * cl];
                        for j in 0..ncol {
                            qc[j * cl..(j + 1) * cl]
                                .copy_from_slice(&q_in[j * nlev + ks..j * nlev + ke]);
                        }
                        acc.update_chunk::<f64, f64>(ks, ke, &qc, None, true, ncol, 1)
                            .expect("update remap");
                    }
                    let streamed = acc.finalize_with_consume(true).expect("finalize remap");
                    assert_slice_close_nan(
                        &streamed,
                        &mono,
                        1e-12,
                        &format!("remap desc={is_desc} {method:?} {oob:?}"),
                    );
                }
            }
        }

        // Mixed per-column target ordering + reversed hybrid source
        let ak_rev = vec![0.0, 50_000.0, 30_000.0, 10_000.0, 0.0];
        let bk_rev = vec![1.0, 0.3, 0.1, 0.0, 0.0];
        let ps = vec![100_000.0, 95_000.0];
        let q_h = vec![90.0, 70.0, 40.0, 15.0, 85.0, 60.0, 30.0, 10.0];
        let tgt_2d = vec![
            0.0, 25_000.0, 60_000.0, 100_000.0, // col 0 ascending
            100_000.0, 60_000.0, 25_000.0, 0.0, // col 1 descending
        ];
        let cfg = ConservativeRemapConfig::default();
        let mono_h = conservative_remap_hybrid_to_pressures_strided(
            &q_h, 2, 4, 1, &ak_rev, &bk_rev, &ps, &tgt_2d, 3, false, cfg,
        )
        .expect("mono hybrid rev");
        let mut acc_h = StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
            &ak_rev, &bk_rev, &ps, &tgt_2d, false, 3, cfg, 8,
        )
        .expect("acc hybrid rev");
        for (ks, ke) in [(0, 2), (2, 4)] {
            let cl = ke - ks;
            let mut qc = vec![0.0_f64; 2 * cl];
            for j in 0..2 {
                qc[j * cl..(j + 1) * cl].copy_from_slice(&q_h[j * 4 + ks..j * 4 + ke]);
            }
            acc_h
                .update_chunk::<f64, f64>(ks, ke, &qc, None, true, 2, 1)
                .expect("update hybrid rev");
        }
        let got_h = acc_h
            .finalize_with_consume(true)
            .expect("finalize hybrid rev");
        assert_slice_close_nan(&got_h, &mono_h, 1e-12, "hybrid rev + mixed tgt order");
    }

    #[test]
    fn vertical_interp_ppuv_nlev2_missing_f1_and_validation_parity() {
        let tc = ThermodynamicConstants::default();
        let ak2 = vec![10_000.0, 50_000.0, 0.0];
        let bk2 = vec![0.0, 0.0, 1.0];
        let ps = vec![100_000.0, 96_000.0];
        let u2 = vec![10.0, 20.0, 12.0, 24.0];
        let v2 = vec![-5.0, 5.0, -3.0, 7.0];
        let t2 = vec![240.0, 285.0, 238.0, 282.0];
        let q2 = vec![1.0e-5, 1.0e-2, 2.0e-5, 8.0e-3];
        let orog = vec![0.0, 500.0];
        let targets = vec![5_000.0, 30_000.0, 55_000.0, 90_000.0, 102_000.0];

        // 1. Ppuv nlev == 2 parity against monolithic pressure_ppuv
        let (u_mono, v_mono) = pressure_ppuv(&u2, &v2, 2, 2, &ak2, &bk2, &ps, &targets).unwrap();
        let mut acc_uv = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppuv,
            &ak2,
            &bk2,
            &ps,
            None,
            &targets,
            true,
            targets.len(),
            tc,
            8,
        )
        .unwrap();
        for (ks, ke) in [(1usize, 2usize), (0, 1)] {
            let mut uc = vec![0.0_f64; 2];
            let mut vc = vec![0.0_f64; 2];
            for j in 0..2 {
                uc[j] = u2[j * 2 + ks];
                vc[j] = v2[j * 2 + ks];
            }
            acc_uv.update_chunk(ks, ke, &uc, Some(&vc), 2, 1).unwrap();
        }
        let (u_st, v_st_opt) = acc_uv.finalize_with_consume(true).unwrap();
        let v_st = v_st_opt.unwrap();
        assert_slice_close_nan(&u_st, &u_mono, 1e-12, "ppuv nlev=2 u");
        assert_slice_close_nan(&v_st, &v_mono, 1e-12, "ppuv nlev=2 v");

        // Also Ppq, Ppt, Ppgeop nlev == 2 parity
        let q_mono = pressure_ppq(&q2, 2, 2, &ak2, &bk2, &ps, &targets).unwrap();
        let t_mono = pressure_ppt(&t2, 2, 2, &ak2, &bk2, &ps, &targets).unwrap();
        let z_mono = pressure_ppgeop(
            &t2,
            Some(&q2),
            2,
            2,
            &ak2,
            &bk2,
            &ps,
            &orog,
            &targets,
            false,
        )
        .unwrap();
        for (mode, f0, f1, ref_out, lbl) in [
            (
                VerticalStreamInterpMode::Ppq,
                &q2,
                None,
                &q_mono,
                "ppq nlev=2",
            ),
            (
                VerticalStreamInterpMode::Ppt { extrapolate: true },
                &t2,
                None,
                &t_mono,
                "ppt nlev=2",
            ),
            (
                VerticalStreamInterpMode::Ppgeop { extrapolate: true },
                &t2,
                Some(&q2),
                &z_mono,
                "ppgeop nlev=2",
            ),
        ] {
            let mut acc = StreamingVerticalInterpAccumulator::new_hybrid(
                mode,
                &ak2,
                &bk2,
                &ps,
                if matches!(mode, VerticalStreamInterpMode::Ppgeop { .. }) {
                    Some(orog.as_slice())
                } else {
                    None
                },
                &targets,
                true,
                targets.len(),
                tc,
                8,
            )
            .unwrap();
            let mut f0c = vec![0.0_f64; 2];
            let mut f1c = vec![0.0_f64; 2];
            for (ks, ke) in [(1usize, 2usize), (0, 1)] {
                for j in 0..2 {
                    f0c[j] = f0[j * 2 + ks];
                    if let Some(s1) = f1 {
                        f1c[j] = s1[j * 2 + ks];
                    }
                }
                acc.update_chunk(ks, ke, &f0c, f1.map(|_| f1c.as_slice()), 2, 1)
                    .unwrap();
            }
            let (got, _) = acc.finalize_with_consume(true).unwrap();
            assert_slice_close_nan(&got, ref_out, 1e-11, lbl);
        }

        // 2. Ppuv missing f1 must return Err
        let mut acc_missing = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppuv,
            &ak2,
            &bk2,
            &ps,
            None,
            &targets,
            true,
            targets.len(),
            tc,
            8,
        )
        .unwrap();
        assert!(acc_missing.update_chunk(0, 2, &u2, None, 2, 1).is_err());

        // 3. Invalid ps masks per-column to NaN; non-monotonic / reversed (ak, bk) remain rejected
        let ak_rev = vec![0.0, 50_000.0, 20_000.0, 0.0];
        let bk_rev = vec![1.0, 0.2, 0.0, 0.0];
        let ak_nonmono = vec![0.0, 60_000.0, 10_000.0, 0.0];
        let bk_nonmono = vec![0.0, 0.0, 0.2, 1.0];
        for mode in [
            VerticalStreamInterpMode::Ppq,
            VerticalStreamInterpMode::Ppt { extrapolate: true },
            VerticalStreamInterpMode::Ppuv,
            VerticalStreamInterpMode::Ppgeop { extrapolate: true },
        ] {
            assert!(StreamingVerticalInterpAccumulator::new_hybrid(
                mode,
                &ak2,
                &bk2,
                &[-100.0, 100_000.0],
                None,
                &[50_000.0],
                true,
                1,
                tc,
                8,
            )
            .is_ok());
            assert!(StreamingVerticalInterpAccumulator::new_hybrid(
                mode,
                &ak_nonmono,
                &bk_nonmono,
                &ps,
                None,
                &[50_000.0],
                true,
                1,
                tc,
                8,
            )
            .is_err());
            assert!(StreamingVerticalInterpAccumulator::new_hybrid(
                mode,
                &ak_rev,
                &bk_rev,
                &ps,
                None,
                &[50_000.0],
                true,
                1,
                tc,
                8,
            )
            .is_err());
        }
    }

    #[test]
    fn test_ocean_streaming_edge_and_monotonicity_guards() {
        // 1. Overlapping dst_edges rejected in ConservativeDepth::new
        assert!(StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::ConservativeDepth,
            1,
            3,
            &[0.0, 30.0, 20.0, 50.0],
            true,
            3,
            None,
            true,
            8,
        )
        .is_err());

        // 2. Descending dst_edges & descending src_edges work cleanly with ConservativeDepth
        let dst_desc = [100.0_f64, 40.0, 10.0, 0.0];
        let src_desc = [100.0_f64, 50.0, 20.0, 0.0];
        let vals = [3.0_f64, 2.0, 1.0];
        let mono_desc = crate::ocean::ocean_conservative_remap_depth_strided(
            &vals,
            1,
            3,
            1,
            StridedLayout::Uniform1D(&src_desc),
            StridedLayout::Uniform1D(&dst_desc),
            3,
            None,
            Some(true),
        )
        .unwrap();
        let mut acc_desc = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::ConservativeDepth,
            1,
            3,
            &dst_desc,
            true,
            3,
            None,
            true,
            8,
        )
        .unwrap();
        acc_desc
            .update_chunk(0, 2, &vals[..2], &src_desc[..3], true, None, None, 1, 1)
            .unwrap();
        acc_desc
            .update_chunk(2, 3, &vals[2..3], &src_desc[2..4], true, None, None, 1, 1)
            .unwrap();
        let got_desc = acc_desc.finalize().unwrap();
        for m in 0..3 {
            assert!((got_desc[m] - mono_desc[m]).abs() < 1.0e-12);
        }

        // 3. Interior NaN dst edge in General order yields NaN without poisoning finite cells
        let dst_nan_edge = [0.0_f64, 15.0, f64::NAN, 45.0, 80.0];
        let src_asc = [0.0_f64, 20.0, 60.0, 100.0];
        let mut acc_nan_dst = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::ConservativeDepth,
            1,
            3,
            &dst_nan_edge,
            true,
            4,
            None,
            true,
            8,
        )
        .unwrap();
        acc_nan_dst
            .update_chunk(0, 3, &[1.0_f64, 2.0, 3.0], &src_asc, true, None, None, 1, 1)
            .unwrap();
        let got_nan_dst = acc_nan_dst.finalize().unwrap();
        assert!((got_nan_dst[0] - 1.0).abs() < 1.0e-12);
        assert!(got_nan_dst[1].is_nan());
        assert!(got_nan_dst[2].is_nan());
        assert!((got_nan_dst[3] - 90.0 / 35.0).abs() < 1.0e-12);

        // 4. Non-monotonic src_z (Linear & PCHIP) and overlapping src_edges rejected
        for method in [OceanDepthMethod::Linear, OceanDepthMethod::Pchip] {
            let mut acc_nm = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Depth {
                    method,
                    extrapolate: OceanExtrapolateMode::Nan,
                },
                1,
                3,
                &[10.0, 20.0],
                true,
                2,
                None,
                true,
                8,
            )
            .unwrap();
            acc_nm
                .update_chunk(
                    0,
                    2,
                    &[1.0_f64, 2.0],
                    &[5.0_f64, 25.0],
                    true,
                    None,
                    None,
                    1,
                    1,
                )
                .unwrap();
            assert!(acc_nm
                .update_chunk(2, 3, &[3.0_f64], &[15.0_f64], true, None, None, 1, 1)
                .is_err());

            // Inverted and duplicate finite src_z on NaN values (1D & 3D, all-NaN, interior & trailing NaN)
            for coord_is_1d in [true, false] {
                for (vals, coords) in [
                    ([f64::NAN, f64::NAN, f64::NAN], [10.0_f64, 50.0, 30.0]),
                    ([1.0, f64::NAN, 3.0], [10.0, 50.0, 30.0]),
                    ([1.0, 2.0, f64::NAN], [10.0, 50.0, 30.0]),
                    ([1.0, f64::NAN, 3.0], [10.0, 10.0, 30.0]),
                    ([1.0, 2.0, f64::NAN], [10.0, 20.0, 20.0]),
                ] {
                    let mut acc_nan_nm = StreamingOceanVerticalAccumulator::new(
                        OceanStreamMode::Depth {
                            method,
                            extrapolate: OceanExtrapolateMode::Nan,
                        },
                        1,
                        3,
                        &[20.0],
                        true,
                        1,
                        None,
                        true,
                        8,
                    )
                    .unwrap();
                    let err = acc_nan_nm
                        .update_chunk(0, 3, &vals, &coords, coord_is_1d, None, None, 1, 1)
                        .unwrap_err();
                    assert!(matches!(err, FullposError::InvalidArgument(_)));
                }
            }

            // Non-finite 1D src_z and invalid 1D src_z on land-masked column must fail
            for bad_1d in [[10.0_f64, f64::NAN, 30.0], [10.0_f64, 50.0, 30.0]] {
                let mut acc_land_1d = StreamingOceanVerticalAccumulator::new(
                    OceanStreamMode::Depth {
                        method,
                        extrapolate: OceanExtrapolateMode::Nan,
                    },
                    1,
                    3,
                    &[20.0],
                    true,
                    1,
                    Some(&[0.0]),
                    true,
                    8,
                )
                .unwrap();
                let err = acc_land_1d
                    .update_chunk(
                        0,
                        3,
                        &[f64::NAN, f64::NAN, f64::NAN],
                        &bad_1d,
                        true,
                        None,
                        None,
                        1,
                        1,
                    )
                    .unwrap_err();
                assert!(matches!(err, FullposError::InvalidArgument(_)));
            }

            // Non-finite 3D src_z skips monotonicity without poisoning last_mono_z,
            // and below-seafloor 3D levels stay excluded from per-column monotonicity checks.
            let mut acc_3d_ok = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Depth {
                    method,
                    extrapolate: OceanExtrapolateMode::Nan,
                },
                1,
                6,
                &[15.0, 25.0],
                true,
                2,
                Some(&[100.0]),
                true,
                8,
            )
            .unwrap();
            acc_3d_ok
                .update_chunk(
                    0,
                    6,
                    &[f64::NAN, 1.0_f64, 3.0, f64::NAN, 5.0, f64::NAN],
                    &[f64::NAN, 10.0_f64, 20.0, f64::NAN, 30.0, 200.0],
                    false,
                    None,
                    None,
                    1,
                    1,
                )
                .unwrap();
            let got_3d_ok = acc_3d_ok.finalize().unwrap();
            assert!((got_3d_ok[0] - 2.0).abs() < 1.0e-12);
            assert!(got_3d_ok[1].is_nan());

            // Below-seafloor inverted 3D src_z stays excluded from per-column checks
            let mut acc_3d_below = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Depth {
                    method,
                    extrapolate: OceanExtrapolateMode::Nan,
                },
                1,
                4,
                &[15.0],
                true,
                1,
                Some(&[100.0]),
                true,
                8,
            )
            .unwrap();
            acc_3d_below
                .update_chunk(
                    0,
                    4,
                    &[1.0_f64, 3.0, f64::NAN, f64::NAN],
                    &[10.0_f64, 20.0, 300.0, 200.0],
                    false,
                    None,
                    None,
                    1,
                    1,
                )
                .unwrap();
            let got_3d_below = acc_3d_below.finalize().unwrap();
            assert!((got_3d_below[0] - 2.0).abs() < 1.0e-12);

            // Valid monotonic column with trailing NaN under Clamp still clamps to last wet level
            for coord_is_1d in [true, false] {
                let mut acc_clamp = StreamingOceanVerticalAccumulator::new(
                    OceanStreamMode::Depth {
                        method,
                        extrapolate: OceanExtrapolateMode::Clamp,
                    },
                    1,
                    3,
                    &[5.0, 15.0, 25.0, 35.0],
                    true,
                    4,
                    None,
                    true,
                    8,
                )
                .unwrap();
                acc_clamp
                    .update_chunk(
                        0,
                        2,
                        &[10.0_f64, 20.0],
                        &[10.0_f64, 20.0],
                        coord_is_1d,
                        None,
                        None,
                        1,
                        1,
                    )
                    .unwrap();
                acc_clamp
                    .update_chunk(
                        2,
                        3,
                        &[f64::NAN],
                        &[30.0_f64],
                        coord_is_1d,
                        None,
                        None,
                        1,
                        1,
                    )
                    .unwrap();
                let got_clamp = acc_clamp.finalize().unwrap();
                assert!((got_clamp[0] - 10.0).abs() < 1.0e-12);
                assert!((got_clamp[1] - 15.0).abs() < 1.0e-12);
                assert!((got_clamp[2] - 20.0).abs() < 1.0e-12);
                assert!((got_clamp[3] - 20.0).abs() < 1.0e-12);
            }
        }

        let mut acc_bad_src_edges = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::ConservativeDepth,
            1,
            2,
            &[0.0, 30.0],
            true,
            1,
            None,
            true,
            8,
        )
        .unwrap();
        assert!(acc_bad_src_edges
            .update_chunk(
                0,
                2,
                &[1.0_f64, 2.0],
                &[0.0_f64, 20.0, 10.0],
                true,
                None,
                None,
                1,
                1,
            )
            .is_err());
    }

    #[test]
    fn streaming_conservative_hybrid_target_matches_pressure_target() {
        let ak_s = [0.0, 2000.0, 10_000.0, 4000.0, 0.0];
        let bk_s = [0.0, 0.0, 0.25, 0.7, 1.0];
        let ak_t = [0.0, 5000.0, 2000.0, 0.0];
        let bk_t = [0.0, 0.15, 0.65, 1.0];
        let ak_t_rev: Vec<f64> = ak_t.iter().copied().rev().collect();
        let bk_t_rev: Vec<f64> = bk_t.iter().copied().rev().collect();

        let nlev = 4_usize;
        let nout = 3_usize;
        for (n_outer, n_inner) in [(2_usize, 75_usize), (75, 1)] {
            let ncol = n_outer * n_inner;
            let ps_s: Vec<f64> = (0..ncol)
                .map(|j| 85_000.0 + (j % 13) as f64 * 1200.0)
                .collect();
            let ps_t: Vec<f64> = (0..ncol)
                .map(|j| 90_000.0 + (j % 11) as f64 * 900.0)
                .collect();
            let q: Vec<f64> = (0..ncol * nlev)
                .map(|i| 1.0 + (i % 17) as f64 * 0.25)
                .collect();

            for (ta, tb) in [(&ak_t[..], &bk_t[..]), (&ak_t_rev[..], &bk_t_rev[..])] {
                let mut tgt_p = vec![0.0_f64; ncol * (nout + 1)];
                for j in 0..ncol {
                    for m in 0..=nout {
                        tgt_p[j * (nout + 1) + m] = ta[m] + tb[m] * ps_t[j];
                    }
                }
                for method in [
                    ConservativeRemapMethod::PiecewiseConstant,
                    ConservativeRemapMethod::Ppm,
                ] {
                    let cfg = ConservativeRemapConfig {
                        method,
                        out_of_bounds: OutOfBoundsPolicy::Nan,
                        positive_definite: false,
                    };
                    let mut acc_p = StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                        &ak_s, &bk_s, &ps_s, &tgt_p, false, nout, cfg, 8,
                    )
                    .unwrap();
                    let mut acc_h = StreamingConservativeRemapAccumulator::new_hybrid_to_hybrid(
                        &ak_s,
                        &bk_s,
                        &ps_s,
                        ta,
                        tb,
                        Some(&ps_t),
                        cfg,
                        8,
                    )
                    .unwrap();
                    for (ks, ke) in [(0_usize, 2_usize), (2, nlev)] {
                        let cl = ke - ks;
                        let mut qc = vec![0.0_f64; ncol * cl];
                        for o in 0..n_outer {
                            for lk in 0..cl {
                                for c in 0..n_inner {
                                    let s_i = if n_inner == 1 {
                                        o * nlev + ks + lk
                                    } else {
                                        (o * nlev + ks + lk) * n_inner + c
                                    };
                                    let d_i = if n_inner == 1 {
                                        o * cl + lk
                                    } else {
                                        (o * cl + lk) * n_inner + c
                                    };
                                    qc[d_i] = q[s_i];
                                }
                            }
                        }
                        acc_p
                            .update_chunk::<f64, f64>(ks, ke, &qc, None, true, n_outer, n_inner)
                            .unwrap();
                        acc_h
                            .update_chunk::<f64, f64>(ks, ke, &qc, None, true, n_outer, n_inner)
                            .unwrap();
                    }
                    let want = acc_p.finalize_with_consume(true).unwrap();
                    let got = acc_h.finalize_with_consume(true).unwrap();
                    assert_slice_close_nan(&got, &want, 1e-12, "hybrid_to_hybrid");
                }
            }

            // pressures_to_hybrid parity with new_pressures
            let p_src = [1000.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0];
            let mut tgt_p = vec![0.0_f64; ncol * (nout + 1)];
            for j in 0..ncol {
                for m in 0..=nout {
                    tgt_p[j * (nout + 1) + m] = ak_t[m] + bk_t[m] * ps_s[j];
                }
            }
            let cfg = ConservativeRemapConfig::default();
            let mut acc_p = StreamingConservativeRemapAccumulator::new_pressures(
                ncol,
                nlev,
                Some(&p_src),
                &tgt_p,
                false,
                nout,
                cfg,
                8,
            )
            .unwrap();
            let mut acc_h = StreamingConservativeRemapAccumulator::new_pressures_to_hybrid(
                ncol,
                nlev,
                Some(&p_src),
                &ak_t,
                &bk_t,
                &ps_s,
                cfg,
                8,
            )
            .unwrap();
            acc_p
                .update_chunk::<f64, f64>(0, nlev, &q, None, true, n_outer, n_inner)
                .unwrap();
            acc_h
                .update_chunk::<f64, f64>(0, nlev, &q, None, true, n_outer, n_inner)
                .unwrap();
            let want = acc_p.finalize_with_consume(true).unwrap();
            let got = acc_h.finalize_with_consume(true).unwrap();
            assert_slice_close_nan(&got, &want, 1e-12, "pressures_to_hybrid");
        }
    }

    #[test]
    fn streaming_ppgeop_extrap_config_matches_pp_chain() {
        let ak = [0.0, 20_000.0, 0.0];
        let bk = [0.0, 0.5, 1.0];
        let ps = [90_000.0_f64];
        let orog = [2500.0 * fullpos_core::constants::RG];
        let t = [240.0_f64, 295.0];
        let targets = [100_000.0_f64];
        let extrap = crate::pp_chain::PpExtrapConfig {
            ppgeop_t_max_k: 285.0,
            ..crate::pp_chain::PpExtrapConfig::default()
        };
        let mono = crate::pp_chain::pressure_ppgeop_with_config(
            &t, None, 1, 2, &ak, &bk, &ps, &orog, &targets, false, None, &extrap,
        )
        .unwrap();
        let mut acc = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
            VerticalStreamInterpMode::Ppgeop { extrapolate: true },
            &ak,
            &bk,
            &ps,
            Some(&orog),
            &targets,
            true,
            1,
            ThermodynamicConstants::default(),
            extrap,
            8,
        )
        .unwrap();
        acc.update_chunk::<f64>(1, 2, &[t[1]], None, 1, 1).unwrap();
        acc.update_chunk::<f64>(0, 1, &[t[0]], None, 1, 1).unwrap();
        let stream = acc.finalize().unwrap().0;
        assert!((mono[0] - stream[0]).abs() < 1e-10);
    }

    #[test]
    fn vertical_interp_invalid_ps_nan_masking_parity_all_modes() {
        let ak = [0.0, 10_000.0, 20_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.6, 1.0];
        let nlev = 4;
        let ncol = 2;
        let targets = [30_000.0_f64, 70_000.0, 95_000.0];
        let nout = targets.len();
        let t = [215.0_f64, 240.0, 265.0, 288.0, 220.0, 245.0, 270.0, 292.0];
        let q = [1e-5_f64, 5e-4, 4e-3, 1.2e-2, 2e-5, 6e-4, 5e-3, 1.4e-2];
        let u = [25.0_f64, 18.0, 10.0, 4.0, 22.0, 15.0, 8.0, 3.0];
        let v = [-6.0_f64, -3.0, 2.0, 5.0, -4.0, -1.0, 3.0, 6.0];
        let orog = [1200.0_f64, 450.0];
        let tc = ThermodynamicConstants::default();

        let ps_cases: [(&str, [f64; 2]); 4] = [
            ("nan", [101_325.0, f64::NAN]),
            ("zero", [101_325.0, 0.0]),
            ("neg", [101_325.0, -500.0]),
            ("all_nan", [f64::NAN, f64::NAN]),
        ];

        let run_stream = |mode: VerticalStreamInterpMode,
                          ps: &[f64],
                          orog_opt: Option<&[f64]>,
                          f0: &[f64],
                          f1: Option<&[f64]>,
                          strided: bool| {
            let mut acc = StreamingVerticalInterpAccumulator::new_hybrid(
                mode, &ak, &bk, ps, orog_opt, &targets, true, nout, tc, 8,
            )
            .unwrap();
            for (ks, ke) in [(2, 4), (0, 2)] {
                let cl = ke - ks;
                if strided {
                    let mut c0 = vec![0.0; cl * ncol];
                    let mut c1 = vec![0.0; cl * ncol];
                    for lk in 0..cl {
                        for j in 0..ncol {
                            c0[lk * ncol + j] = f0[j * nlev + ks + lk];
                            if let Some(s1) = f1 {
                                c1[lk * ncol + j] = s1[j * nlev + ks + lk];
                            }
                        }
                    }
                    acc.update_chunk::<f64>(ks, ke, &c0, f1.map(|_| c1.as_slice()), 1, ncol)
                        .unwrap();
                } else {
                    let mut c0 = vec![0.0; ncol * cl];
                    let mut c1 = vec![0.0; ncol * cl];
                    for j in 0..ncol {
                        for lk in 0..cl {
                            c0[j * cl + lk] = f0[j * nlev + ks + lk];
                            if let Some(s1) = f1 {
                                c1[j * cl + lk] = s1[j * nlev + ks + lk];
                            }
                        }
                    }
                    acc.update_chunk::<f64>(ks, ke, &c0, f1.map(|_| c1.as_slice()), ncol, 1)
                        .unwrap();
                }
            }
            acc.finalize_with_consume(true).unwrap()
        };

        for (label, ps) in ps_cases {
            let ppt_mono =
                crate::pp_chain::pressure_ppt(&t, ncol, nlev, &ak, &bk, &ps, &targets).unwrap();
            let ppq_mono =
                crate::pp_chain::pressure_ppq(&q, ncol, nlev, &ak, &bk, &ps, &targets).unwrap();
            let (ppu_mono, ppv_mono) =
                crate::pp_chain::pressure_ppuv(&u, &v, ncol, nlev, &ak, &bk, &ps, &targets)
                    .unwrap();
            let ppg_mono = crate::pp_chain::pressure_ppgeop(
                &t,
                Some(&q),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                &orog,
                &targets,
                false,
            )
            .unwrap();

            for strided in [false, true] {
                let (got_t, _) = run_stream(
                    VerticalStreamInterpMode::Ppt { extrapolate: true },
                    &ps,
                    None,
                    &t,
                    None,
                    strided,
                );
                let (got_q, _) =
                    run_stream(VerticalStreamInterpMode::Ppq, &ps, None, &q, None, strided);
                let (got_u, got_v) = run_stream(
                    VerticalStreamInterpMode::Ppuv,
                    &ps,
                    None,
                    &u,
                    Some(&v),
                    strided,
                );
                let (got_g, _) = run_stream(
                    VerticalStreamInterpMode::Ppgeop { extrapolate: true },
                    &ps,
                    Some(&orog),
                    &t,
                    Some(&q),
                    strided,
                );
                assert_slice_close_nan(&got_t, &ppt_mono, 1e-12, &format!("ppt_{label}_{strided}"));
                assert_slice_close_nan(&got_q, &ppq_mono, 1e-12, &format!("ppq_{label}_{strided}"));
                assert_slice_close_nan(&got_u, &ppu_mono, 1e-12, &format!("ppu_{label}_{strided}"));
                assert_slice_close_nan(
                    got_v.as_ref().unwrap(),
                    &ppv_mono,
                    1e-12,
                    &format!("ppv_{label}_{strided}"),
                );
                assert_slice_close_nan(&got_g, &ppg_mono, 1e-9, &format!("ppg_{label}_{strided}"));
                for (j, &p_s) in ps.iter().enumerate() {
                    let invalid = !p_s.is_finite() || p_s <= 0.0;
                    for m in 0..nout {
                        assert_eq!(got_t[j * nout + m].is_nan(), invalid);
                        assert_eq!(got_q[j * nout + m].is_nan(), invalid);
                        assert_eq!(got_u[j * nout + m].is_nan(), invalid);
                        assert_eq!(got_g[j * nout + m].is_nan(), invalid);
                    }
                }
            }
        }

        // Structural errors still rejected with all-NaN or mixed ps
        let ak_nonmono = [0.0, 50_000.0, 10_000.0, 20_000.0, 0.0];
        let ps_all_nan = [f64::NAN, f64::NAN];
        assert!(crate::pp_chain::pressure_ppt(
            &t,
            ncol,
            nlev,
            &ak_nonmono,
            &bk,
            &ps_all_nan,
            &targets
        )
        .is_err());
        assert!(crate::pp_chain::pressure_ppgeop(
            &t,
            None,
            ncol,
            nlev,
            &ak_nonmono,
            &bk,
            &ps_all_nan,
            &orog,
            &targets,
            false
        )
        .is_err());
        assert!(StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppt { extrapolate: true },
            &ak_nonmono,
            &bk,
            &ps_all_nan,
            None,
            &targets,
            true,
            nout,
            tc,
            8,
        )
        .is_err());
        assert!(StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppt { extrapolate: true },
            &ak,
            &bk,
            &[101_325.0, f64::NAN],
            None,
            &[50_000.0, -10.0],
            true,
            2,
            tc,
            8,
        )
        .is_err());
    }

    #[test]
    fn vertical_interp_ppuv_zero_size_finalize_returns_second_buffer() {
        let ak = [0.0, 20_000.0, 0.0];
        let bk = [0.0, 0.5, 1.0];
        let nlev = 2;
        let tc = ThermodynamicConstants::default();

        for (ncol, nout) in [(0_usize, 1_usize), (2, 0), (0, 0)] {
            let ps = vec![100_000.0_f64; ncol];
            let targets = vec![50_000.0_f64; nout];

            for itemsize in [4_usize, 8_usize] {
                let mut acc = StreamingVerticalInterpAccumulator::new_hybrid(
                    VerticalStreamInterpMode::Ppuv,
                    &ak,
                    &bk,
                    &ps,
                    None,
                    &targets,
                    true,
                    nout,
                    tc,
                    itemsize,
                )
                .unwrap();

                let ingest = |acc: &mut StreamingVerticalInterpAccumulator| {
                    if itemsize == 4 {
                        let c0 = vec![0.0_f32; ncol * nlev];
                        let c1 = vec![0.0_f32; ncol * nlev];
                        acc.update_chunk::<f32>(0, nlev, &c0, Some(&c1), ncol, 1)
                            .unwrap();
                    } else {
                        let c0 = vec![0.0_f64; ncol * nlev];
                        let c1 = vec![0.0_f64; ncol * nlev];
                        acc.update_chunk::<f64>(0, nlev, &c0, Some(&c1), ncol, 1)
                            .unwrap();
                    }
                };

                ingest(&mut acc);

                // finalize() and finalize_with_consume(false)
                let (u, v) = acc.finalize().unwrap();
                assert!(u.is_empty());
                assert_eq!(v, Some(Vec::new()));

                let (u_nc, v_nc) = acc.finalize_with_consume(false).unwrap();
                assert!(u_nc.is_empty());
                assert_eq!(v_nc, Some(Vec::new()));

                // finalize_typed_with_consume(false) preserves F32/F64 variant
                let (t0, t1) = acc.finalize_typed_with_consume(false).unwrap();
                let t1 = t1.expect("Ppuv mode must return Some(out1) even when empty");
                match (itemsize, &t0, &t1) {
                    (4, InterpOutBuf::F32(v0), InterpOutBuf::F32(v1)) => {
                        assert!(v0.is_empty() && v1.is_empty());
                    }
                    (8, InterpOutBuf::F64(v0), InterpOutBuf::F64(v1)) => {
                        assert!(v0.is_empty() && v1.is_empty());
                    }
                    _ => panic!(
                        "unexpected InterpOutBuf variants for itemsize={itemsize}: {t0:?}, {t1:?}"
                    ),
                }

                // finalize_typed_with_consume(true) returns Some(out1) and marks consumed
                let (tc0, tc1) = acc.finalize_typed_with_consume(true).unwrap();
                let tc1 = tc1.expect("Ppuv consume=true must return Some(out1) when empty");
                match (itemsize, &tc0, &tc1) {
                    (4, InterpOutBuf::F32(v0), InterpOutBuf::F32(v1)) => {
                        assert!(v0.is_empty() && v1.is_empty());
                    }
                    (8, InterpOutBuf::F64(v0), InterpOutBuf::F64(v1)) => {
                        assert!(v0.is_empty() && v1.is_empty());
                    }
                    _ => panic!(
                        "unexpected consumed InterpOutBuf variants for itemsize={itemsize}: {tc0:?}, {tc1:?}"
                    ),
                }
                assert!(acc.finalize().is_err());

                // reset() followed by re-ingest and finalize_with_consume(true)
                acc.reset();
                ingest(&mut acc);
                let (u_c, v_c) = acc.finalize_with_consume(true).unwrap();
                assert!(u_c.is_empty());
                assert_eq!(v_c, Some(Vec::new()));
                assert!(acc.finalize_with_consume(true).is_err());
            }

            // Non-Ppuv modes must still return None for out1
            let orog = vec![0.0_f64; ncol];
            let single_modes: [(VerticalStreamInterpMode, bool); 3] = [
                (VerticalStreamInterpMode::Ppq, false),
                (VerticalStreamInterpMode::Ppt { extrapolate: true }, false),
                (VerticalStreamInterpMode::Ppgeop { extrapolate: true }, true),
            ];
            for (mode, needs_orog) in single_modes {
                let mut acc = StreamingVerticalInterpAccumulator::new_hybrid(
                    mode,
                    &ak,
                    &bk,
                    &ps,
                    needs_orog.then_some(orog.as_slice()),
                    &targets,
                    true,
                    nout,
                    tc,
                    8,
                )
                .unwrap();
                let c0 = vec![0.0_f64; ncol * nlev];
                acc.update_chunk::<f64>(0, nlev, &c0, None, ncol, 1)
                    .unwrap();
                let (u, v) = acc.finalize().unwrap();
                assert!(u.is_empty());
                assert!(v.is_none());
                let (t0, t1) = acc.finalize_typed_with_consume(false).unwrap();
                assert!(t0.is_empty());
                assert!(t1.is_none());
                let (u_c, v_c) = acc.finalize_with_consume(true).unwrap();
                assert!(u_c.is_empty());
                assert!(v_c.is_none());
            }
        }
    }

    #[test]
    fn test_vertical_interp_rejects_nlev_lt_2_and_zero_col_non_monotonic() {
        let tc = ThermodynamicConstants::default();
        let targets = [50_000.0_f64, 85_000.0];
        let all_modes = [
            VerticalStreamInterpMode::Ppq,
            VerticalStreamInterpMode::Ppt { extrapolate: true },
            VerticalStreamInterpMode::Ppuv,
            VerticalStreamInterpMode::Ppgeop { extrapolate: true },
        ];

        // nlev == 1 must be rejected across all four modes (parity with monolithic pressure_pp*)
        let ak_1lev = [0.0_f64, 0.0];
        let bk_1lev = [0.0_f64, 1.0];
        let ps_1col = [101_325.0_f64];
        let orog_1col = [0.0_f64];
        for mode in all_modes {
            let orog = matches!(mode, VerticalStreamInterpMode::Ppgeop { .. })
                .then_some(orog_1col.as_slice());
            let err = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
                mode,
                &ak_1lev,
                &bk_1lev,
                &ps_1col,
                orog,
                &targets,
                true,
                targets.len(),
                tc,
                PpExtrapConfig::default(),
                8,
            )
            .expect_err("nlev == 1 must be rejected");
            assert!(matches!(err, FullposError::InvalidArgument(_)));
        }

        // Verify parity with monolithic pressure_pp* on nlev == 1
        let f1 = [280.0_f64];
        let extrap = PpExtrapConfig::default();
        assert!(matches!(
            crate::pp_chain::pressure_ppq(&f1, 1, 1, &ak_1lev, &bk_1lev, &ps_1col, &targets),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            crate::pp_chain::pressure_ppt_with_config(
                &f1, 1, 1, &ak_1lev, &bk_1lev, &ps_1col, &targets, None, &extrap
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            crate::pp_chain::pressure_ppuv(&f1, &f1, 1, 1, &ak_1lev, &bk_1lev, &ps_1col, &targets),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            crate::pp_chain::pressure_ppgeop_with_config(
                &f1, None, 1, 1, &orog_1col, &ak_1lev, &bk_1lev, &ps_1col, &targets, true, None,
                &extrap
            ),
            Err(FullposError::InvalidArgument(_))
        ));

        // Non-monotonic and reversed grids must be rejected even when ncol == 0
        let ps_empty: [f64; 0] = [];
        let ak_bad = [0.0_f64, 40_000.0, 20_000.0, 0.0];
        let bk_bad = [0.0_f64, 0.2, 0.1, 1.0];
        let ak_rev = [0.0_f64, 10_000.0, 20_000.0, 0.0];
        let bk_rev = [1.0_f64, 0.5, 0.1, 0.0];
        for mode in all_modes {
            let err_bad = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
                mode,
                &ak_bad,
                &bk_bad,
                &ps_empty,
                None,
                &targets,
                true,
                targets.len(),
                tc,
                PpExtrapConfig::default(),
                8,
            )
            .expect_err("non-monotonic ak/bk must be rejected at ncol == 0");
            assert!(matches!(err_bad, FullposError::InvalidArgument(_)));

            let err_rev = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
                mode,
                &ak_rev,
                &bk_rev,
                &ps_empty,
                None,
                &targets,
                true,
                targets.len(),
                tc,
                PpExtrapConfig::default(),
                8,
            )
            .expect_err("reversed ak/bk must be rejected at ncol == 0");
            assert!(matches!(err_rev, FullposError::InvalidArgument(_)));
        }

        // Valid boundary: nlev == 2 with both non-empty and ncol == 0 monotonic top-down grids
        let ak_2lev = [0.0_f64, 20_000.0, 0.0];
        let bk_2lev = [0.0_f64, 0.3, 1.0];
        for mode in all_modes {
            let orog = matches!(mode, VerticalStreamInterpMode::Ppgeop { .. })
                .then_some(orog_1col.as_slice());
            assert!(StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
                mode,
                &ak_2lev,
                &bk_2lev,
                &ps_1col,
                orog,
                &targets,
                true,
                targets.len(),
                tc,
                PpExtrapConfig::default(),
                8,
            )
            .is_ok());
            assert!(StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
                mode,
                &ak_2lev,
                &bk_2lev,
                &ps_empty,
                None,
                &targets,
                true,
                targets.len(),
                tc,
                PpExtrapConfig::default(),
                8,
            )
            .is_ok());
        }
    }

    #[test]
    fn conservative_remap_constructors_validate_empty_hybrid_and_reversed_target() {
        let ak_ok = [0.0_f64, 50_000.0, 0.0];
        let bk_ok = [0.0_f64, 0.2, 1.0];
        let ak_rev = [0.0_f64, 50_000.0, 0.0];
        let bk_rev = [1.0_f64, 0.2, 0.0];
        let ak_bad = [0.0_f64, 60_000.0, 50_000.0];
        let bk_bad = [0.0_f64, 0.0, 0.0];
        let empty: [f64; 0] = [];
        let tgt_p = [0.0_f64, 50_000.0, 100_000.0];
        let cfg = ConservativeRemapConfig::default();

        assert!(
            StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                &ak_bad, &bk_bad, &empty, &tgt_p, true, 2, cfg, 8,
            )
            .is_err()
        );
        assert!(StreamingConservativeRemapAccumulator::new_hybrid_to_hybrid(
            &ak_bad, &bk_bad, &empty, &ak_ok, &bk_ok, None, cfg, 8,
        )
        .is_err());
        assert!(StreamingConservativeRemapAccumulator::new_hybrid_to_hybrid(
            &ak_ok, &bk_ok, &empty, &ak_bad, &bk_bad, None, cfg, 8,
        )
        .is_err());
        assert!(
            StreamingConservativeRemapAccumulator::new_pressures_to_hybrid(
                0,
                2,
                Some(&tgt_p),
                &ak_bad,
                &bk_bad,
                &empty,
                cfg,
                8,
            )
            .is_err()
        );
        assert!(StreamingConservativeRemapAccumulator::new_hybrid_to_hybrid(
            &ak_ok,
            &bk_ok,
            &empty,
            &ak_ok,
            &bk_ok,
            Some(&[101_325.0]),
            cfg,
            8,
        )
        .is_err());
        let acc = StreamingConservativeRemapAccumulator::new_hybrid_to_hybrid(
            &ak_ok, &bk_ok, &empty, &ak_rev, &bk_rev, None, cfg, 8,
        )
        .expect("reversed target hybrid at ncol==0 should succeed");
        assert_eq!(acc.ncol(), 0);
        assert!(acc.tgt_hybrid_rev);
    }

    #[test]
    fn conservative_remap_retry_atomicity_nd_contiguous_and_strided() {
        let ncol = 4usize;
        let nlev = 4usize;
        let nout = 2usize;
        let tgt_asc = [100.0_f64, 500.0, 900.0];

        // 4 columns x 4 levels
        let q_c0_contig = [
            10.0_f64, 20.0, // col 0
            30.0, 40.0, // col 1
            50.0, 60.0, // col 2
            70.0, 80.0, // col 3
        ];
        let q_c1_contig = [
            15.0_f64, 25.0, // col 0
            35.0, 45.0, // col 1
            55.0, 65.0, // col 2
            75.0, 85.0, // col 3
        ];

        for desc in [false, true] {
            let (p_c0_good_col, p_c1_good_col) = if !desc {
                ([100.0_f64, 300.0, 500.0], [500.0_f64, 700.0, 900.0])
            } else {
                ([900.0_f64, 700.0, 500.0], [500.0_f64, 300.0, 100.0])
            };
            let mut p_c0_contig = Vec::with_capacity(ncol * 3);
            let mut p_c1_contig = Vec::with_capacity(ncol * 3);
            for _ in 0..ncol {
                p_c0_contig.extend_from_slice(&p_c0_good_col);
                p_c1_contig.extend_from_slice(&p_c1_good_col);
            }

            for method in [
                ConservativeRemapMethod::PiecewiseConstant,
                ConservativeRemapMethod::Ppm,
            ] {
                let cfg = ConservativeRemapConfig {
                    method,
                    out_of_bounds: OutOfBoundsPolicy::Nan,
                    positive_definite: false,
                };
                for strided in [false, true] {
                    let (n_outer, n_inner) = if strided { (2, 2) } else { (ncol, 1) };
                    let to_layout = |src: &[f64], lev_len: usize| -> Vec<f64> {
                        if !strided {
                            return src.to_vec();
                        }
                        let mut out = vec![0.0_f64; src.len()];
                        for o in 0..n_outer {
                            for lk in 0..lev_len {
                                for ci in 0..n_inner {
                                    let j = o * n_inner + ci;
                                    out[(o * lev_len + lk) * n_inner + ci] = src[j * lev_len + lk];
                                }
                            }
                        }
                        out
                    };

                    let q0 = to_layout(&q_c0_contig, 2);
                    let q1 = to_layout(&q_c1_contig, 2);
                    let p0_good = to_layout(&p_c0_contig, 3);
                    let p1_good = to_layout(&p_c1_contig, 3);

                    // Clean reference run
                    let mut ref_acc = StreamingConservativeRemapAccumulator::new_pressures(
                        ncol, nlev, None, &tgt_asc, true, nout, cfg, 8,
                    )
                    .unwrap();
                    ref_acc
                        .update_chunk(0, 2, &q0, Some(&p0_good), false, n_outer, n_inner)
                        .unwrap();
                    ref_acc
                        .update_chunk(2, 4, &q1, Some(&p1_good), false, n_outer, n_inner)
                        .unwrap();
                    let expected = ref_acc.finalize().unwrap();

                    // Failed chunk 0 (non-monotonic on last column) -> retry chunk 0 -> chunk 1
                    let mut p0_bad_contig = p_c0_contig.clone();
                    p0_bad_contig[3 * 3 + 2] = p0_bad_contig[3 * 3]; // equal endpoints / reversed
                    let p0_bad = to_layout(&p0_bad_contig, 3);

                    let mut acc0 = StreamingConservativeRemapAccumulator::new_pressures(
                        ncol, nlev, None, &tgt_asc, true, nout, cfg, 8,
                    )
                    .unwrap();
                    assert!(acc0
                        .update_chunk(0, 2, &q0, Some(&p0_bad), false, n_outer, n_inner)
                        .is_err());
                    acc0.update_chunk(0, 2, &q0, Some(&p0_good), false, n_outer, n_inner)
                        .unwrap();
                    acc0.update_chunk(2, 4, &q1, Some(&p1_good), false, n_outer, n_inner)
                        .unwrap();
                    let got0 = acc0.finalize().unwrap();
                    assert_slice_close_nan(
                        &got0,
                        &expected,
                        1e-12,
                        &format!("remap_c0_retry_desc{desc}_{method:?}_strided{strided}"),
                    );

                    // Valid chunk 0 -> failed chunk 1 (discontinuous seam on last column) -> retry chunk 1
                    let mut p1_bad_contig = p_c1_contig.clone();
                    p1_bad_contig[3 * 3] = 550.0; // breaks continuity with 500.0
                    let p1_bad = to_layout(&p1_bad_contig, 3);

                    let mut acc1 = StreamingConservativeRemapAccumulator::new_pressures(
                        ncol, nlev, None, &tgt_asc, true, nout, cfg, 8,
                    )
                    .unwrap();
                    acc1.update_chunk(0, 2, &q0, Some(&p0_good), false, n_outer, n_inner)
                        .unwrap();
                    assert!(acc1
                        .update_chunk(2, 4, &q1, Some(&p1_bad), false, n_outer, n_inner)
                        .is_err());
                    acc1.update_chunk(2, 4, &q1, Some(&p1_good), false, n_outer, n_inner)
                        .unwrap();
                    let got1 = acc1.finalize().unwrap();
                    assert_slice_close_nan(
                        &got1,
                        &expected,
                        1e-12,
                        &format!("remap_c1_retry_desc{desc}_{method:?}_strided{strided}"),
                    );
                }
            }
        }
    }

    #[test]
    fn conservative_remap_retry_atomicity_1d_and_hybrid() {
        let ncol = 2usize;
        let nlev = 4usize;
        let nout = 2usize;
        let tgt = [100.0_f64, 500.0, 900.0];
        let cfg = ConservativeRemapConfig {
            method: ConservativeRemapMethod::PiecewiseConstant,
            out_of_bounds: OutOfBoundsPolicy::Nan,
            positive_definite: false,
        };
        let q0 = [10.0_f64, 20.0, 30.0, 40.0];
        let q1 = [15.0_f64, 25.0, 35.0, 45.0];

        // 1D chunked pressures (ascending and descending)
        for (p0_good, p0_bad, p1_good, p1_bad) in [
            (
                [100.0_f64, 300.0, 500.0],
                [100.0_f64, 300.0, 250.0],
                [500.0_f64, 700.0, 900.0],
                [520.0_f64, 700.0, 900.0],
            ),
            (
                [900.0_f64, 700.0, 500.0],
                [900.0_f64, 700.0, 750.0],
                [500.0_f64, 300.0, 100.0],
                [480.0_f64, 300.0, 100.0],
            ),
        ] {
            let mut ref_acc = StreamingConservativeRemapAccumulator::new_pressures(
                ncol, nlev, None, &tgt, true, nout, cfg, 8,
            )
            .unwrap();
            ref_acc
                .update_chunk(0, 2, &q0, Some(&p0_good), true, ncol, 1)
                .unwrap();
            ref_acc
                .update_chunk(2, 4, &q1, Some(&p1_good), true, ncol, 1)
                .unwrap();
            let expected = ref_acc.finalize().unwrap();

            let mut acc = StreamingConservativeRemapAccumulator::new_pressures(
                ncol, nlev, None, &tgt, true, nout, cfg, 8,
            )
            .unwrap();
            assert!(acc
                .update_chunk(0, 2, &q0, Some(&p0_bad), true, ncol, 1)
                .is_err());
            acc.update_chunk(0, 2, &q0, Some(&p0_good), true, ncol, 1)
                .unwrap();
            assert!(acc
                .update_chunk(2, 4, &q1, Some(&p1_bad), true, ncol, 1)
                .is_err());
            acc.update_chunk(2, 4, &q1, Some(&p1_good), true, ncol, 1)
                .unwrap();
            let got = acc.finalize().unwrap();
            assert_slice_close_nan(&got, &expected, 1e-12, "remap_1d_retry");
        }

        // Hybrid pressures: invalid/non-monotonic ps rejected at construction time
        let ak = [100.0_f64, 200.0, 300.0, 200.0, 0.0];
        let bk = [0.0_f64, 0.2, 0.4, 0.7, 1.0];
        let ps = [1000.0_f64, 1000.0];
        let tgt_hyb = [100.0_f64, 600.0, 1000.0];

        assert!(
            StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                &ak,
                &bk,
                &[1000.0, -1000.0],
                &tgt_hyb,
                true,
                nout,
                cfg,
                8,
            )
            .is_err()
        );
        assert!(
            StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                &ak,
                &bk,
                &[1000.0, 100.0],
                &tgt_hyb,
                true,
                nout,
                cfg,
                8,
            )
            .is_err()
        );

        let mut ref_hyb = StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
            &ak, &bk, &ps, &tgt_hyb, true, nout, cfg, 8,
        )
        .unwrap();
        let q_full = [
            q0[0], q0[1], q1[0], q1[1], // col 0
            q0[2], q0[3], q1[2], q1[3], // col 1
        ];
        ref_hyb
            .update_chunk::<f64, f64>(0, 4, &q_full, None, false, ncol, 1)
            .unwrap();
        let expected_hyb = ref_hyb.finalize().unwrap();

        let mut hyb = StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
            &ak, &bk, &ps, &tgt_hyb, true, nout, cfg, 8,
        )
        .unwrap();
        hyb.update_chunk::<f64, f64>(0, 2, &q0, None, false, ncol, 1)
            .unwrap();
        hyb.update_chunk::<f64, f64>(2, 4, &q1, None, false, ncol, 1)
            .unwrap();
        let got_hyb = hyb.finalize().unwrap();
        assert_slice_close_nan(&got_hyb, &expected_hyb, 1e-12, "remap_hybrid_chunked");
    }

    #[test]
    fn ocean_conservative_depth_retry_atomicity() {
        let ncol = 4usize;
        let nlev = 4usize;
        let nout = 2usize;
        let dst_edges = [0.0_f64, 50.0, 100.0];

        let v_c0_contig = [10.0_f64, 20.0, 12.0, 22.0, 14.0, 24.0, 16.0, 26.0];
        let v_c1_contig = [30.0_f64, 40.0, 32.0, 42.0, 34.0, 44.0, 36.0, 46.0];
        let e0_good_1d = [0.0_f64, 25.0, 50.0];
        let e1_good_1d = [50.0_f64, 75.0, 100.0];

        let mut e0_good_nd = Vec::with_capacity(ncol * 3);
        let mut e1_good_nd = Vec::with_capacity(ncol * 3);
        for _ in 0..ncol {
            e0_good_nd.extend_from_slice(&e0_good_1d);
            e1_good_nd.extend_from_slice(&e1_good_1d);
        }

        for coord_is_1d in [false, true] {
            for strided in [false, true] {
                let (n_outer, n_inner) = if strided { (2, 2) } else { (ncol, 1) };
                let to_layout = |src: &[f64], lev_len: usize| -> Vec<f64> {
                    if !strided {
                        return src.to_vec();
                    }
                    let mut out = vec![0.0_f64; src.len()];
                    for o in 0..n_outer {
                        for lk in 0..lev_len {
                            for ci in 0..n_inner {
                                let j = o * n_inner + ci;
                                out[(o * lev_len + lk) * n_inner + ci] = src[j * lev_len + lk];
                            }
                        }
                    }
                    out
                };

                let v0 = to_layout(&v_c0_contig, 2);
                let v1 = to_layout(&v_c1_contig, 2);
                let c0_good = if coord_is_1d {
                    e0_good_1d.to_vec()
                } else {
                    to_layout(&e0_good_nd, 3)
                };
                let c1_good = if coord_is_1d {
                    e1_good_1d.to_vec()
                } else {
                    to_layout(&e1_good_nd, 3)
                };

                let mut ref_acc = StreamingOceanVerticalAccumulator::new(
                    OceanStreamMode::ConservativeDepth,
                    ncol,
                    nlev,
                    &dst_edges,
                    true,
                    nout,
                    None,
                    true,
                    8,
                )
                .unwrap();
                ref_acc
                    .update_chunk::<f64, f64>(
                        0,
                        2,
                        &v0,
                        &c0_good,
                        coord_is_1d,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                ref_acc
                    .update_chunk::<f64, f64>(
                        2,
                        4,
                        &v1,
                        &c1_good,
                        coord_is_1d,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                let expected = ref_acc.finalize().unwrap();

                // Bad chunk 0 (overlapping/reversed edge on last column or 1D)
                let c0_bad = if coord_is_1d {
                    vec![0.0_f64, 25.0, 20.0]
                } else {
                    let mut bad = e0_good_nd.clone();
                    bad[3 * 3 + 2] = 20.0;
                    to_layout(&bad, 3)
                };
                // Bad chunk 1 (overlapping previous chunk edge 50.0 -> 40.0)
                let c1_bad = if coord_is_1d {
                    vec![40.0_f64, 75.0, 100.0]
                } else {
                    let mut bad = e1_good_nd.clone();
                    bad[3 * 3] = 40.0;
                    to_layout(&bad, 3)
                };

                let mut acc = StreamingOceanVerticalAccumulator::new(
                    OceanStreamMode::ConservativeDepth,
                    ncol,
                    nlev,
                    &dst_edges,
                    true,
                    nout,
                    None,
                    true,
                    8,
                )
                .unwrap();
                assert!(acc
                    .update_chunk::<f64, f64>(
                        0,
                        2,
                        &v0,
                        &c0_bad,
                        coord_is_1d,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .is_err());
                acc.update_chunk::<f64, f64>(
                    0,
                    2,
                    &v0,
                    &c0_good,
                    coord_is_1d,
                    None,
                    None,
                    n_outer,
                    n_inner,
                )
                .unwrap();
                assert!(acc
                    .update_chunk::<f64, f64>(
                        2,
                        4,
                        &v1,
                        &c1_bad,
                        coord_is_1d,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .is_err());
                acc.update_chunk::<f64, f64>(
                    2,
                    4,
                    &v1,
                    &c1_good,
                    coord_is_1d,
                    None,
                    None,
                    n_outer,
                    n_inner,
                )
                .unwrap();
                let got = acc.finalize().unwrap();
                assert_slice_close_nan(
                    &got,
                    &expected,
                    1e-12,
                    &format!("ocean_cons_retry_1d{coord_is_1d}_strided{strided}"),
                );
            }
        }
    }

    #[test]
    fn ocean_depth_linear_and_pchip_retry_atomicity() {
        let ncol = 4usize;
        let nlev = 6usize;
        let nout = 3usize;
        let dst_z = [15.0_f64, 35.0, 55.0];
        // Column 2 has seafloor at 45.0 so levels > 45.0 are dry (out of seafloor range)
        let bottom_depth = [100.0_f64, 100.0, 45.0, 100.0];

        let v_c0_contig = [
            10.0_f64, 20.0, 30.0, // col 0
            11.0, 21.0, 31.0, // col 1
            12.0, 22.0, 32.0, // col 2
            13.0, 23.0, 33.0, // col 3
        ];
        let v_c1_contig = [
            40.0_f64,
            50.0,
            60.0, // col 0
            41.0,
            51.0,
            61.0, // col 1
            42.0,
            f64::NAN,
            62.0, // col 2 (dry via seafloor & NaN)
            43.0,
            53.0,
            63.0, // col 3
        ];
        let z0_good_1d = [10.0_f64, 20.0, 30.0];
        let z1_good_1d = [40.0_f64, 50.0, 60.0];

        let mut z0_good_nd = Vec::with_capacity(ncol * 3);
        let mut z1_good_nd = Vec::with_capacity(ncol * 3);
        for j in 0..ncol {
            z0_good_nd.extend_from_slice(&z0_good_1d);
            if j == 2 {
                // Non-finite and out-of-order dry levels beyond seafloor (45.0) must be ignored
                z1_good_nd.extend_from_slice(&[40.0, f64::NAN, 55.0]);
            } else {
                z1_good_nd.extend_from_slice(&z1_good_1d);
            }
        }

        for method in [OceanDepthMethod::Linear, OceanDepthMethod::Pchip] {
            let mode = OceanStreamMode::Depth {
                method,
                extrapolate: OceanExtrapolateMode::Nan,
            };
            for coord_is_1d in [false, true] {
                for strided in [false, true] {
                    let (n_outer, n_inner) = if strided { (2, 2) } else { (ncol, 1) };
                    let to_layout = |src: &[f64], lev_len: usize| -> Vec<f64> {
                        if !strided {
                            return src.to_vec();
                        }
                        let mut out = vec![0.0_f64; src.len()];
                        for o in 0..n_outer {
                            for lk in 0..lev_len {
                                for ci in 0..n_inner {
                                    let j = o * n_inner + ci;
                                    out[(o * lev_len + lk) * n_inner + ci] = src[j * lev_len + lk];
                                }
                            }
                        }
                        out
                    };

                    let v0 = to_layout(&v_c0_contig, 3);
                    let v1 = to_layout(&v_c1_contig, 3);
                    let c0_good = if coord_is_1d {
                        z0_good_1d.to_vec()
                    } else {
                        to_layout(&z0_good_nd, 3)
                    };
                    let c1_good = if coord_is_1d {
                        z1_good_1d.to_vec()
                    } else {
                        to_layout(&z1_good_nd, 3)
                    };

                    let mut ref_acc = StreamingOceanVerticalAccumulator::new(
                        mode,
                        ncol,
                        nlev,
                        &dst_z,
                        true,
                        nout,
                        Some(&bottom_depth),
                        true,
                        8,
                    )
                    .unwrap();
                    ref_acc
                        .update_chunk::<f64, f64>(
                            0,
                            3,
                            &v0,
                            &c0_good,
                            coord_is_1d,
                            None,
                            None,
                            n_outer,
                            n_inner,
                        )
                        .unwrap();
                    ref_acc
                        .update_chunk::<f64, f64>(
                            3,
                            6,
                            &v1,
                            &c1_good,
                            coord_is_1d,
                            None,
                            None,
                            n_outer,
                            n_inner,
                        )
                        .unwrap();
                    let expected = ref_acc.finalize().unwrap();

                    // Bad chunk 0 (non-monotonic wet level on last column or 1D)
                    let c0_bad = if coord_is_1d {
                        vec![10.0_f64, 20.0, 15.0]
                    } else {
                        let mut bad = z0_good_nd.clone();
                        bad[3 * 3 + 2] = 15.0;
                        to_layout(&bad, 3)
                    };
                    // Bad chunk 1 (non-monotonic across chunk seam 30.0 -> 25.0)
                    let c1_bad = if coord_is_1d {
                        vec![25.0_f64, 50.0, 60.0]
                    } else {
                        let mut bad = z1_good_nd.clone();
                        bad[3 * 3] = 25.0;
                        to_layout(&bad, 3)
                    };

                    let mut acc = StreamingOceanVerticalAccumulator::new(
                        mode,
                        ncol,
                        nlev,
                        &dst_z,
                        true,
                        nout,
                        Some(&bottom_depth),
                        true,
                        8,
                    )
                    .unwrap();
                    assert!(acc
                        .update_chunk::<f64, f64>(
                            0,
                            3,
                            &v0,
                            &c0_bad,
                            coord_is_1d,
                            None,
                            None,
                            n_outer,
                            n_inner,
                        )
                        .is_err());
                    acc.update_chunk::<f64, f64>(
                        0,
                        3,
                        &v0,
                        &c0_good,
                        coord_is_1d,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                    assert!(acc
                        .update_chunk::<f64, f64>(
                            3,
                            6,
                            &v1,
                            &c1_bad,
                            coord_is_1d,
                            None,
                            None,
                            n_outer,
                            n_inner,
                        )
                        .is_err());
                    acc.update_chunk::<f64, f64>(
                        3,
                        6,
                        &v1,
                        &c1_good,
                        coord_is_1d,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                    let got = acc.finalize().unwrap();
                    assert_slice_close_nan(
                        &got,
                        &expected,
                        1e-12,
                        &format!("ocean_depth_{method:?}_retry_1d{coord_is_1d}_strided{strided}"),
                    );
                }
            }
        }
    }

    #[test]
    fn ocean_isopycnal_enforces_surface_to_bottom_depth_order_and_atomicity() {
        let ncol = 4usize;
        let nlev = 6usize;
        let target_sig = [24.8_f64, 25.5, 26.2];
        let nout = target_sig.len();
        let z_down = [0.0_f64, 20.0, 50.0, 90.0, 140.0, 200.0];
        // Profile with a density inversion so MonotoneEnvelope, FirstCrossing, and DeepestCrossing
        // all depend critically on surface-to-bottom level order.
        let temp_base = [21.0_f64, 18.0, 20.5, 16.0, 12.0, 8.0];
        let sal_base = [35.0_f64; 6];
        let vals_base = [10.0_f64, 30.0, 55.0, 85.0, 120.0, 170.0];

        let mut temp_all = vec![0.0_f64; ncol * nlev];
        let mut sal_all = vec![0.0_f64; ncol * nlev];
        let mut vals_all = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                temp_all[j * nlev + k] = temp_base[k] - 0.1 * (j as f64);
                sal_all[j * nlev + k] = sal_base[k] + 0.05 * (j as f64);
                vals_all[j * nlev + k] = vals_base[k] + (j as f64);
            }
        }

        let pack_chunk = |arr: &[f64], ks: usize, ke: usize, strided: bool| -> Vec<f64> {
            let cl = ke - ks;
            let mut out = vec![0.0_f64; ncol * cl];
            for j in 0..ncol {
                for lk in 0..cl {
                    let v = arr[j * nlev + ks + lk];
                    if strided {
                        let o = j / 2;
                        let ci = j % 2;
                        out[(o * cl + lk) * 2 + ci] = v;
                    } else {
                        out[j * cl + lk] = v;
                    }
                }
            }
            out
        };

        for positive_down in [true, false] {
            let z_good_1d: Vec<f64> = z_down
                .iter()
                .map(|&z| if positive_down { z } else { -z })
                .collect();
            let z_rev_1d: Vec<f64> = z_good_1d.iter().copied().rev().collect();
            let z_dup_1d = {
                let mut v = z_good_1d.clone();
                v[2] = v[1];
                v
            };
            let z_nonmono_1d = {
                let mut v = z_good_1d.clone();
                v.swap(1, 2);
                v
            };
            let z_good_3d: Vec<f64> = (0..ncol).flat_map(|_| z_good_1d.iter().copied()).collect();
            let z_rev_3d: Vec<f64> = (0..ncol).flat_map(|_| z_rev_1d.iter().copied()).collect();
            let z_dup_3d: Vec<f64> = (0..ncol).flat_map(|_| z_dup_1d.iter().copied()).collect();
            let z_nonmono_3d: Vec<f64> = (0..ncol)
                .flat_map(|_| z_nonmono_1d.iter().copied())
                .collect();

            for inv_mode in [
                IsopycnalInversionMode::MonotoneEnvelope,
                IsopycnalInversionMode::FirstCrossing,
                IsopycnalInversionMode::DeepestCrossing,
            ] {
                let mode = OceanStreamMode::Isopycnal {
                    eos: OceanEos::Teos10,
                    p_ref: 0.0,
                    inversion_mode: inv_mode,
                    extrapolate: OceanExtrapolateMode::Nan,
                };
                // Reference valid single-chunk run (1D coord).
                let mut acc_ref = StreamingOceanVerticalAccumulator::new(
                    mode,
                    ncol,
                    nlev,
                    &target_sig,
                    true,
                    nout,
                    None,
                    positive_down,
                    8,
                )
                .unwrap();
                acc_ref
                    .update_chunk(
                        0,
                        nlev,
                        &vals_all,
                        &z_good_1d,
                        true,
                        Some(&temp_all),
                        Some(&sal_all),
                        ncol,
                        1,
                    )
                    .unwrap();
                let expected = acc_ref.finalize().unwrap();
                let est = acc_ref.estimate_memory_bytes(3).unwrap();
                assert!(est.state_bytes > 0);

                for coord_is_1d in [true, false] {
                    for strided in [false, true] {
                        let (n_outer, n_inner) = if strided { (2, 2) } else { (ncol, 1) };
                        let v_full = pack_chunk(&vals_all, 0, nlev, strided);
                        let t_full = pack_chunk(&temp_all, 0, nlev, strided);
                        let s_full = pack_chunk(&sal_all, 0, nlev, strided);

                        // Single-chunk rejection: reversed (bottom-to-top), duplicate, non-monotonic.
                        for (bad_1d, bad_3d) in [
                            (&z_rev_1d, &z_rev_3d),
                            (&z_dup_1d, &z_dup_3d),
                            (&z_nonmono_1d, &z_nonmono_3d),
                        ] {
                            let mut acc_bad = StreamingOceanVerticalAccumulator::new(
                                mode,
                                ncol,
                                nlev,
                                &target_sig,
                                true,
                                nout,
                                None,
                                positive_down,
                                8,
                            )
                            .unwrap();
                            let c_bad = if coord_is_1d {
                                bad_1d.clone()
                            } else {
                                pack_chunk(bad_3d, 0, nlev, strided)
                            };
                            let err = acc_bad
                                .update_chunk(
                                    0,
                                    nlev,
                                    &v_full,
                                    &c_bad,
                                    coord_is_1d,
                                    Some(&t_full),
                                    Some(&s_full),
                                    n_outer,
                                    n_inner,
                                )
                                .expect_err("invalid isopycnal src_z must be rejected");
                            assert!(
                                matches!(err, FullposError::InvalidArgument(_)),
                                "expected InvalidArgument, got {err:?}"
                            );
                        }

                        // Multi-chunk seam rejection + atomicity recovery on retry.
                        let v0 = pack_chunk(&vals_all, 0, 3, strided);
                        let t0 = pack_chunk(&temp_all, 0, 3, strided);
                        let s0 = pack_chunk(&sal_all, 0, 3, strided);
                        let v1 = pack_chunk(&vals_all, 3, 6, strided);
                        let t1 = pack_chunk(&temp_all, 3, 6, strided);
                        let s1 = pack_chunk(&sal_all, 3, 6, strided);

                        let c0_good = if coord_is_1d {
                            z_good_1d[0..3].to_vec()
                        } else {
                            pack_chunk(&z_good_3d, 0, 3, strided)
                        };
                        let c1_good = if coord_is_1d {
                            z_good_1d[3..6].to_vec()
                        } else {
                            pack_chunk(&z_good_3d, 3, 6, strided)
                        };
                        // Seam reversal/duplicate: chunk 1 starts at z_good_1d[2] (duplicate) or z_good_1d[1] (reversed).
                        let c1_seam_bad = if coord_is_1d {
                            vec![z_good_1d[1], z_good_1d[4], z_good_1d[5]]
                        } else {
                            let mut z_seam = z_good_3d.clone();
                            z_seam[2 * nlev + 3] = z_good_1d[2]; // duplicate at seam on col 2
                            pack_chunk(&z_seam, 3, 6, strided)
                        };

                        let mut acc = StreamingOceanVerticalAccumulator::new(
                            mode,
                            ncol,
                            nlev,
                            &target_sig,
                            true,
                            nout,
                            None,
                            positive_down,
                            8,
                        )
                        .unwrap();
                        // Rejected chunk 0 leaves state clean for valid retry.
                        let c0_bad = if coord_is_1d {
                            z_rev_1d[0..3].to_vec()
                        } else {
                            pack_chunk(&z_rev_3d, 0, 3, strided)
                        };
                        let err0 = acc
                            .update_chunk(
                                0,
                                3,
                                &v0,
                                &c0_bad,
                                coord_is_1d,
                                Some(&t0),
                                Some(&s0),
                                n_outer,
                                n_inner,
                            )
                            .expect_err("reversed chunk 0 must fail");
                        assert!(matches!(err0, FullposError::InvalidArgument(_)));

                        acc.update_chunk(
                            0,
                            3,
                            &v0,
                            &c0_good,
                            coord_is_1d,
                            Some(&t0),
                            Some(&s0),
                            n_outer,
                            n_inner,
                        )
                        .unwrap();

                        // Rejected chunk 1 at seam leaves state clean for valid retry.
                        let err1 = acc
                            .update_chunk(
                                3,
                                6,
                                &v1,
                                &c1_seam_bad,
                                coord_is_1d,
                                Some(&t1),
                                Some(&s1),
                                n_outer,
                                n_inner,
                            )
                            .expect_err("seam violation on chunk 1 must fail");
                        assert!(matches!(err1, FullposError::InvalidArgument(_)));

                        acc.update_chunk(
                            3,
                            6,
                            &v1,
                            &c1_good,
                            coord_is_1d,
                            Some(&t1),
                            Some(&s1),
                            n_outer,
                            n_inner,
                        )
                        .unwrap();
                        let got = acc.finalize().unwrap();
                        assert_slice_close_nan(
                            &got,
                            &expected,
                            1e-12,
                            &format!(
                                "isopycnal_retry_pd{positive_down}_{inv_mode:?}_1d{coord_is_1d}_s{strided}"
                            ),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ocean_isopycnal_3d_bathymetry_and_nonfinite_masking_avoids_false_errors() {
        let ncol = 3usize;
        let nlev = 5usize;
        let target_sig = [25.0_f64, 26.0];
        let temp = vec![20.0, 18.0, 15.0, 12.0, 9.0]
            .into_iter()
            .cycle()
            .take(ncol * nlev)
            .collect::<Vec<_>>();
        let sal = vec![35.0_f64; ncol * nlev];
        let vals = vec![1.0_f64; ncol * nlev];

        for positive_down in [true, false] {
            // Col 0: land (b_depth = 0.0) with arbitrary reversed/non-monotonic z -> skipped.
            // Col 1: ocean (b_depth = 80.0) with valid above-seafloor z and out-of-order below-seafloor z -> allowed.
            // Col 2: ocean (b_depth = 200.0) with NaN coordinate gap and valid surface-to-bottom finite z -> allowed.
            let bottom_depth = [0.0_f64, 80.0, 200.0];
            let sgn = if positive_down { 1.0 } else { -1.0 };
            let z_3d: Vec<f64> = vec![
                // col 0 (land): reversed
                sgn * 100.0,
                sgn * 50.0,
                sgn * 50.0,
                sgn * 10.0,
                sgn * 0.0,
                // col 1 (ocean, floor at 80): above-seafloor strictly ordered, below-seafloor reversed
                sgn * 10.0,
                sgn * 40.0,
                sgn * 70.0,
                sgn * 150.0,
                sgn * 110.0,
                // col 2 (ocean, floor at 200): NaN gap between strictly ordered levels
                sgn * 5.0,
                f64::NAN,
                sgn * 35.0,
                f64::INFINITY,
                sgn * 120.0,
            ];

            for strided in [false, true] {
                let (n_outer, n_inner) = if strided { (1, ncol) } else { (ncol, 1) };
                let to_layout = |arr: &[f64], ks: usize, ke: usize| -> Vec<f64> {
                    let cl = ke - ks;
                    let mut out = vec![0.0_f64; ncol * cl];
                    for j in 0..ncol {
                        for lk in 0..cl {
                            let v = arr[j * nlev + ks + lk];
                            if strided {
                                out[lk * ncol + j] = v;
                            } else {
                                out[j * cl + lk] = v;
                            }
                        }
                    }
                    out
                };

                let mut acc = StreamingOceanVerticalAccumulator::new(
                    OceanStreamMode::Isopycnal {
                        eos: OceanEos::Teos10,
                        p_ref: 0.0,
                        inversion_mode: IsopycnalInversionMode::FirstCrossing,
                        extrapolate: OceanExtrapolateMode::Nan,
                    },
                    ncol,
                    nlev,
                    &target_sig,
                    true,
                    target_sig.len(),
                    Some(&bottom_depth),
                    positive_down,
                    8,
                )
                .unwrap();

                for (ks, ke) in [(0, 2), (2, 5)] {
                    acc.update_chunk(
                        ks,
                        ke,
                        &to_layout(&vals, ks, ke),
                        &to_layout(&z_3d, ks, ke),
                        false,
                        Some(&to_layout(&temp, ks, ke)),
                        Some(&to_layout(&sal, ks, ke)),
                        n_outer,
                        n_inner,
                    )
                    .expect("masked land/non-finite/below-seafloor z should not trigger error");
                }
                let out = acc.finalize().unwrap();
                assert_eq!(out.len(), ncol * target_sig.len());
                // Land column remains NaN.
                assert!(out[0].is_nan() && out[1].is_nan());
            }
        }
    }
}

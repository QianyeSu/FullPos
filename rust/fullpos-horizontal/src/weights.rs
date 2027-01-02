//! Pure-Rust Compressed Sparse Row (CSR) weight extraction and batch execution engine.
//!
//! Provides zero-copy execution over read-only `mmap`ped or in-memory `(row_ptr: &[u64],
//! col_idx: &[u32], weights: &[f64])` buffers (`apply_csr_batch`) with full support for
//! `f32`/`f64`, Rayon parallelism, IEEE-754 finite fast path, and all ECMWF MIR `NonLinear`
//! missing-value policies, plus exact (`< 1e-15` / bit-exact) CSR extraction (`to_csr`) from
//! all linear spatial interpolation plans.

use std::sync::atomic::{AtomicBool, Ordering};

use fullpos_core::streaming::par_chunks_mut;
use fullpos_core::{
    runtime_config, FullposError, FullposFloat, HealpixGridSpec, HealpixOrder, Result,
    PAR_WORK_THRESHOLD,
};

use crate::conservative::{
    for_each_ring_pixel_fij, hp_fij_to_ring, hp_nest_to_fij, target_tile_size, ConservativeKernel,
    ConservativePlan, LonOverlapTable, LonTableKind, QuadtreeMode,
};
use crate::fe::{FePlan, EMPTY_VERTEX};
use crate::healpix::{HealpixPlan, HealpixPlanKernel};
use crate::knn::{KnnKernel, KnnPlan, RestructurePlan};
use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{
    should_parallelize, validate_batch_and_mask, HaloHorizontalPlan, HaloPlanKernel,
    RegularHorizontalPlan, RegularPlanKernel, RingLonTable, SeparableLatRow, SeparableRowKind,
    INVALID_HALO_IDX,
};
use crate::suhow::{
    clamp_nan_preserving, update_bounds_nan_preserving, InterpolationMethod, MonotonicMode,
};
use crate::voronoi::VoronoiPlan;

/// Extracted Compressed Sparse Row (CSR) weight matrix of shape `(n_tgt, n_src)`.
///
/// Compatible with zero-copy `.fpw` (`FPWGHT01`) memory-mapped buffers, SciPy
/// `csr_matrix`, and [`apply_csr_batch`]; column indices within each target row
/// are deduplicated and exact-zero entries are pruned.
#[derive(Debug, Clone)]
pub struct CsrWeights {
    /// Number of target grid points (`row_ptr.len() - 1`).
    pub n_tgt: usize,
    /// Number of source grid points (column domain `0..n_src`).
    pub n_src: usize,
    /// CSR row pointers of length `n_tgt + 1`.
    pub row_ptr: Vec<u64>,
    /// Source column indices (`0 <= col < n_src`) of length `nnz`.
    pub col_idx: Vec<u32>,
    /// Interpolation weights of length `nnz`.
    pub weights: Vec<f64>,
}

impl CsrWeights {
    /// Prune negligible weights below `prune_epsilon` and snap sole surviving single-entry rows
    /// within `prune_epsilon` of `1.0` to exact `1.0` (`ecmwf/mir` `WeightMatrix::cleanup`, cache v24).
    ///
    /// Rows with two or more remaining non-zero entries are left un-snapped so canceling negative
    /// weights (e.g. cubic/quadratic stencils) stay exact.
    #[inline(never)]
    pub fn cleanup(&mut self, prune_epsilon: f64) -> Result<()> {
        if !prune_epsilon.is_finite() || prune_epsilon < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "prune_epsilon must be finite and >= 0, got {prune_epsilon}"
            )));
        }
        if self.row_ptr.is_empty() || self.row_ptr.len() - 1 != self.n_tgt {
            return Err(FullposError::InvalidArgument(format!(
                "invalid CSR row_ptr length {} for n_tgt={}",
                self.row_ptr.len(),
                self.n_tgt
            )));
        }
        if self.row_ptr[0] != 0 {
            return Err(FullposError::InvalidArgument(format!(
                "invalid CSR row_ptr[0]: expected 0, got {}",
                self.row_ptr[0]
            )));
        }
        if self.col_idx.len() != self.weights.len() {
            return Err(FullposError::InvalidArgument(format!(
                "CSR col_idx length {} does not match weights length {}",
                self.col_idx.len(),
                self.weights.len()
            )));
        }
        for w in self.row_ptr.windows(2) {
            if w[1] < w[0] {
                return Err(FullposError::InvalidArgument(
                    "invalid CSR row_ptr: must be monotonically non-decreasing".to_string(),
                ));
            }
        }
        let nnz = self.weights.len();
        let last_ptr = *self.row_ptr.last().unwrap_or(&0);
        if usize::try_from(last_ptr) != Ok(nnz) {
            return Err(FullposError::InvalidArgument(format!(
                "invalid CSR row_ptr: last entry {last_ptr} does not match nnz {nnz}"
            )));
        }

        let mut write = 0_usize;
        let mut row_start_read = self.row_ptr[0] as usize;
        for t in 0..self.n_tgt {
            let row_end_read = self.row_ptr[t + 1] as usize;
            let row_start_write = write;
            for j in row_start_read..row_end_read {
                let w = self.weights[j];
                let drop = w == 0.0 || (prune_epsilon > 0.0 && w.abs() < prune_epsilon);
                if !drop {
                    if write != j {
                        self.col_idx[write] = self.col_idx[j];
                        self.weights[write] = w;
                    }
                    write += 1;
                }
            }
            let row_len = write - row_start_write;
            if row_len == 1 && (self.weights[row_start_write] - 1.0).abs() <= prune_epsilon {
                self.weights[row_start_write] = 1.0;
            }
            self.row_ptr[t + 1] = write as u64;
            row_start_read = row_end_read;
        }

        self.col_idx.truncate(write);
        self.weights.truncate(write);
        Ok(())
    }
}

/// Merge duplicate column indices inside a small row buffer (preserving first-seen order)
/// and skip exact `0.0` weights, appending into `(out_col, out_w)`.
#[inline]
fn push_dedup_nonzero_row(entries: &[(u32, f64)], out_col: &mut Vec<u32>, out_w: &mut Vec<f64>) {
    if entries.iter().any(|&(_, w)| !w.is_finite()) {
        return;
    }
    let row_start = out_col.len();
    for &(col, w) in entries {
        if w == 0.0 {
            continue;
        }
        if let Some(pos) = out_col[row_start..].iter().position(|&c| c == col) {
            out_w[row_start + pos] += w;
        } else {
            out_col.push(col);
            out_w.push(w);
        }
    }
    // Drop any pair whose merged weights cancelled out to exact zero.
    let mut write_pos = row_start;
    for read_pos in row_start..out_col.len() {
        if out_w[read_pos] != 0.0 {
            if write_pos != read_pos {
                out_col[write_pos] = out_col[read_pos];
                out_w[write_pos] = out_w[read_pos];
            }
            write_pos += 1;
        }
    }
    out_col.truncate(write_pos);
    out_w.truncate(write_pos);
}

#[inline]
fn cubic_4pt_weights(d: f64) -> [f64; 4] {
    let w3 = ((1.0 + d) * d * (d - 1.0)) / 6.0;
    let w2 = -((1.0 + d) * d * (d - 2.0)) * 0.5;
    let w1 = ((1.0 + d) * (d - 1.0) * (d - 2.0)) * 0.5;
    let w0 = 1.0 - w1 - w2 - w3;
    [w0, w1, w2, w3]
}

/// Build the 12 `(col_idx, weight)` stencil pairs for one separable `Quadratic12` interior
/// target point in exact OpenIFS `FPINT12` slot order `[core0..3, outer0..7]`.
#[inline]
fn eval_quad12_stencil_row(
    row: &SeparableLatRow,
    ring_tables: &[RingLonTable],
    tx: usize,
) -> [(u32, f64); 12] {
    let t0 = &ring_tables[row.ring_idx[0] as usize];
    let t1 = &ring_tables[row.ring_idx[1] as usize];
    let t2 = &ring_tables[row.ring_idx[2] as usize];
    let t3 = &ring_tables[row.ring_idx[3] as usize];
    let [o0, o1, o2, o3] = row.src_off;
    let [n0, n1, n2, n3] = row.src_n;
    let [wy0, wy1, wy2, wy3] = row.zwy;

    let c0 = t0.col_base[tx] as usize;
    let d0 = t0.zdlo[tx];
    let c1 = t1.col_base[tx] as usize;
    let wx1 = cubic_4pt_weights(t1.zdlo[tx]);
    let c2 = t2.col_base[tx] as usize;
    let wx2 = cubic_4pt_weights(t2.zdlo[tx]);
    let c3 = t3.col_base[tx] as usize;
    let d3 = t3.zdlo[tx];

    [
        ((o1 + c1) as u32, wx1[1] * wy1),
        ((o1 + ((c1 + 1) % n1)) as u32, wx1[2] * wy1),
        ((o2 + c2) as u32, wx2[1] * wy2),
        ((o2 + ((c2 + 1) % n2)) as u32, wx2[2] * wy2),
        ((o0 + c0) as u32, (1.0 - d0) * wy0),
        ((o0 + ((c0 + 1) % n0)) as u32, d0 * wy0),
        ((o1 + ((c1 + n1 - 1) % n1)) as u32, wx1[0] * wy1),
        ((o1 + ((c1 + 2) % n1)) as u32, wx1[3] * wy1),
        ((o2 + ((c2 + n2 - 1) % n2)) as u32, wx2[0] * wy2),
        ((o2 + ((c2 + 2) % n2)) as u32, wx2[3] * wy2),
        ((o3 + c3) as u32, (1.0 - d3) * wy3),
        ((o3 + ((c3 + 1) % n3)) as u32, d3 * wy3),
    ]
}

impl RegularHorizontalPlan {
    /// Extract an exact CSR weight matrix representing this linear horizontal plan.
    ///
    /// Returns an error for data-dependent / non-linear schemes (`CubicQm`, `Weno`, or
    /// `Quadratic12` with `MonotonicMode::Clamp4Point`).
    pub fn to_csr(&self) -> Result<CsrWeights> {
        match self.method {
            InterpolationMethod::CubicQm | InterpolationMethod::Weno => {
                return Err(FullposError::InvalidArgument(format!(
                    "{:?} is a non-linear data-dependent method and cannot be represented as a static CSR weight matrix",
                    self.method
                )));
            }
            InterpolationMethod::Quadratic12 if self.monotonic == MonotonicMode::Clamp4Point => {
                return Err(FullposError::InvalidArgument(
                    "quadratic12 with monotonic=True is non-linear (data-dependent clamping) and cannot be represented as a static CSR weight matrix; use monotonic=False for linear quadratic12"
                        .to_string(),
                ));
            }
            _ => {}
        }

        let n_src = self.source_grid.npoints;
        let n_tgt = self.n_targets;
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0_u64);

        match &self.kernel {
            RegularPlanKernel::Separable {
                n_tlon,
                rows,
                ring_tables,
                polar_lon_tables,
                ..
            } => {
                let est_per_pt = if self.method == InterpolationMethod::Quadratic12 {
                    12
                } else {
                    4
                };
                let mut col_idx = Vec::with_capacity(n_tgt * est_per_pt);
                let mut weights = Vec::with_capacity(n_tgt * est_per_pt);
                let mut scratch = [(0_u32, 0.0_f64); 12];

                for row_kind in rows {
                    match row_kind {
                        SeparableRowKind::PolarNearest {
                            src_off,
                            polar_lon_table_idx,
                        } => {
                            let cols = &polar_lon_tables[*polar_lon_table_idx as usize][..*n_tlon];
                            for &c in cols {
                                if c != INVALID_HALO_IDX {
                                    col_idx.push((*src_off + c as usize) as u32);
                                    weights.push(1.0);
                                }
                                row_ptr.push(col_idx.len() as u64);
                            }
                        }
                        SeparableRowKind::Interior(row) => {
                            if self.method == InterpolationMethod::Bilinear {
                                let t1 = &ring_tables[row.ring_idx[1] as usize];
                                let t2 = &ring_tables[row.ring_idx[2] as usize];
                                let o1 = row.src_off[1];
                                let n1 = row.src_n[1];
                                let o2 = row.src_off[2];
                                let n2 = row.src_n[2];
                                let wy1 = row.zwy[1];
                                let wy2 = row.zwy[2];
                                for tx in 0..*n_tlon {
                                    let c1 = t1.col_base[tx] as usize;
                                    let d1 = t1.zdlo[tx];
                                    let c2 = t2.col_base[tx] as usize;
                                    let d2 = t2.zdlo[tx];
                                    scratch[0] = ((o1 + c1) as u32, (1.0 - d1) * wy1);
                                    scratch[1] = ((o1 + ((c1 + 1) % n1)) as u32, d1 * wy1);
                                    scratch[2] = ((o2 + c2) as u32, (1.0 - d2) * wy2);
                                    scratch[3] = ((o2 + ((c2 + 1) % n2)) as u32, d2 * wy2);
                                    push_dedup_nonzero_row(
                                        &scratch[..4],
                                        &mut col_idx,
                                        &mut weights,
                                    );
                                    row_ptr.push(col_idx.len() as u64);
                                }
                            } else {
                                // Unclamped Quadratic12 (12-point stencil)
                                for tx in 0..*n_tlon {
                                    let pairs = eval_quad12_stencil_row(row, ring_tables, tx);
                                    push_dedup_nonzero_row(&pairs, &mut col_idx, &mut weights);
                                    row_ptr.push(col_idx.len() as u64);
                                }
                            }
                        }
                    }
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
            RegularPlanKernel::UnstructuredBilinear {
                indices,
                weights: ws,
            } => {
                let mut col_idx = Vec::with_capacity(n_tgt * 4);
                let mut weights = Vec::with_capacity(n_tgt * 4);
                for (idx, w) in indices.iter().zip(ws.iter()) {
                    if w.iter().all(|v| v.is_finite()) {
                        let pairs = [
                            (idx[0], w[0]),
                            (idx[1], w[1]),
                            (idx[2], w[2]),
                            (idx[3], w[3]),
                        ];
                        push_dedup_nonzero_row(&pairs, &mut col_idx, &mut weights);
                    }
                    row_ptr.push(col_idx.len() as u64);
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
            RegularPlanKernel::UnstructuredQuadratic12 {
                indices,
                weights: ws,
            } => {
                let mut col_idx = Vec::with_capacity(n_tgt * 12);
                let mut weights = Vec::with_capacity(n_tgt * 12);
                let mut pairs = [(0_u32, 0.0_f64); 12];
                for (idx, w) in indices.iter().zip(ws.iter()) {
                    if w.iter().all(|v| v.is_finite()) {
                        for k in 0..12 {
                            pairs[k] = (idx[k], w[k]);
                        }
                        push_dedup_nonzero_row(&pairs, &mut col_idx, &mut weights);
                    }
                    row_ptr.push(col_idx.len() as u64);
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
            RegularPlanKernel::SeparableWeno { .. }
            | RegularPlanKernel::UnstructuredCubicQm { .. }
            | RegularPlanKernel::UnstructuredWeno { .. } => unreachable!(),
        }
    }

    /// Extract fixed 12-point stencil buffers `(n_tgt, n_src, col_idx, weights)`
    /// for `quadratic12` (including `monotonic=True`), preserving exact FPINT12
    /// slot order `[core0..3, outer0..7]` so runtime clamping can share a
    /// read-only `mmap` table across workers.
    pub fn extract_quadratic12_stencil(&self) -> Result<(usize, usize, Vec<u32>, Vec<f64>)> {
        if self.method != InterpolationMethod::Quadratic12 {
            return Err(FullposError::InvalidArgument(format!(
                "extract_quadratic12_stencil requires method='quadratic12', got {:?}",
                self.method
            )));
        }
        let n_src = self.source_grid.npoints;
        let n_tgt = self.n_targets;
        let total = n_tgt.checked_mul(12).ok_or_else(|| {
            FullposError::InvalidArgument("quadratic12 stencil size overflows usize".to_string())
        })?;
        let mut col_idx = Vec::with_capacity(total);
        let mut weights = Vec::with_capacity(total);

        match &self.kernel {
            RegularPlanKernel::Separable {
                n_tlon,
                rows,
                ring_tables,
                polar_lon_tables,
                ..
            } => {
                for row_kind in rows {
                    match row_kind {
                        SeparableRowKind::PolarNearest {
                            src_off,
                            polar_lon_table_idx,
                        } => {
                            let cols = &polar_lon_tables[*polar_lon_table_idx as usize][..*n_tlon];
                            for &c in cols {
                                if c == INVALID_HALO_IDX {
                                    col_idx.extend([0_u32; 12]);
                                    weights.extend([0.0_f64; 12]);
                                } else {
                                    col_idx.push((*src_off + c as usize) as u32);
                                    weights.push(1.0);
                                    col_idx.extend([0_u32; 11]);
                                    weights.extend([0.0_f64; 11]);
                                }
                            }
                        }
                        SeparableRowKind::Interior(row) => {
                            for tx in 0..*n_tlon {
                                let pairs = eval_quad12_stencil_row(row, ring_tables, tx);
                                if pairs.iter().all(|&(_, w)| w.is_finite()) {
                                    for &(c, w) in &pairs {
                                        col_idx.push(c);
                                        weights.push(w);
                                    }
                                } else {
                                    col_idx.extend([0_u32; 12]);
                                    weights.extend([0.0_f64; 12]);
                                }
                            }
                        }
                    }
                }
            }
            RegularPlanKernel::UnstructuredQuadratic12 {
                indices,
                weights: ws,
            } => {
                for (idx, w) in indices.iter().zip(ws.iter()) {
                    if w.iter().all(|v| v.is_finite()) {
                        col_idx.extend_from_slice(idx);
                        weights.extend_from_slice(w);
                    } else {
                        col_idx.extend([0_u32; 12]);
                        weights.extend([0.0_f64; 12]);
                    }
                }
            }
            _ => {
                return Err(FullposError::InvalidArgument(
                    "extract_quadratic12_stencil cannot extract a non-quadratic12 kernel"
                        .to_string(),
                ));
            }
        }
        Ok((n_tgt, n_src, col_idx, weights))
    }
}

impl HaloHorizontalPlan {
    /// Extract a CSR weight matrix for `Nearest` or `Average` halo plans.
    ///
    /// Note: unlike dynamic masked halo kernels, static CSR extraction represents
    /// unmasked linear weights (`1.0` for nearest, `1 / (4 * kslwide^2)` merged by
    /// source index for average).
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let n_src = self.source_grid.npoints;
        let n_tgt = self.n_targets;
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0_u64);

        match &self.kernel {
            HaloPlanKernel::Separable {
                n_tlon,
                rows,
                lon_tables,
                offsets,
            } => {
                let n_tlon = *n_tlon;
                match self.method {
                    InterpolationMethod::Nearest => {
                        let (jla, dlon) = offsets[0];
                        let mut col_idx = Vec::with_capacity(n_tgt);
                        let mut weights = Vec::with_capacity(n_tgt);
                        for row in rows {
                            if !row.valid {
                                row_ptr.resize(row_ptr.len() + n_tlon, col_idx.len() as u64);
                                continue;
                            }
                            let n = row.src_n[jla] as isize;
                            let off = row.src_off[jla];
                            let lons = &lon_tables[row.lon_table_idx[jla] as usize][..n_tlon];
                            for &lon0 in lons {
                                if lon0 != INVALID_HALO_IDX {
                                    let col = (lon0 as isize + dlon).rem_euclid(n) as usize;
                                    col_idx.push((off + col) as u32);
                                    weights.push(1.0);
                                }
                                row_ptr.push(col_idx.len() as u64);
                            }
                        }
                        Ok(CsrWeights {
                            n_tgt,
                            n_src,
                            row_ptr,
                            col_idx,
                            weights,
                        })
                    }
                    InterpolationMethod::Average => {
                        let slen = offsets.len();
                        let w_each = 1.0 / (slen as f64);
                        let mut col_idx = Vec::with_capacity(n_tgt * slen);
                        let mut weights = Vec::with_capacity(n_tgt * slen);
                        let mut buf = Vec::with_capacity(slen);
                        for row in rows {
                            if !row.valid {
                                row_ptr.resize(row_ptr.len() + n_tlon, col_idx.len() as u64);
                                continue;
                            }
                            let lon_check_table =
                                &lon_tables[row.lon_table_idx[0] as usize][..n_tlon];
                            for tx in 0..n_tlon {
                                if lon_check_table[tx] == INVALID_HALO_IDX {
                                    row_ptr.push(col_idx.len() as u64);
                                    continue;
                                }
                                buf.clear();
                                for &(jla, dlon) in offsets {
                                    let n = row.src_n[jla] as isize;
                                    let lon0 =
                                        lon_tables[row.lon_table_idx[jla] as usize][tx] as isize;
                                    let col = (lon0 + dlon).rem_euclid(n) as usize;
                                    buf.push(((row.src_off[jla] + col) as u32, w_each));
                                }
                                push_dedup_nonzero_row(&buf, &mut col_idx, &mut weights);
                                row_ptr.push(col_idx.len() as u64);
                            }
                        }
                        Ok(CsrWeights {
                            n_tgt,
                            n_src,
                            row_ptr,
                            col_idx,
                            weights,
                        })
                    }
                    _ => unreachable!(),
                }
            }
            HaloPlanKernel::Unstructured {
                stencil_len,
                stencils,
            } => {
                let slen = *stencil_len;
                match self.method {
                    InterpolationMethod::Nearest => {
                        let mut col_idx = Vec::with_capacity(n_tgt);
                        let mut weights = Vec::with_capacity(n_tgt);
                        for s in stencils.chunks_exact(slen) {
                            if s[0] != INVALID_HALO_IDX {
                                col_idx.push(s[0]);
                                weights.push(1.0);
                            }
                            row_ptr.push(col_idx.len() as u64);
                        }
                        Ok(CsrWeights {
                            n_tgt,
                            n_src,
                            row_ptr,
                            col_idx,
                            weights,
                        })
                    }
                    InterpolationMethod::Average => {
                        let w_each = 1.0 / (slen as f64);
                        let mut col_idx = Vec::with_capacity(n_tgt * slen);
                        let mut weights = Vec::with_capacity(n_tgt * slen);
                        let mut buf = Vec::with_capacity(slen);
                        for s in stencils.chunks_exact(slen) {
                            if s[0] == INVALID_HALO_IDX {
                                row_ptr.push(col_idx.len() as u64);
                                continue;
                            }
                            buf.clear();
                            for &idx in s {
                                buf.push((idx, w_each));
                            }
                            push_dedup_nonzero_row(&buf, &mut col_idx, &mut weights);
                            row_ptr.push(col_idx.len() as u64);
                        }
                        Ok(CsrWeights {
                            n_tgt,
                            n_src,
                            row_ptr,
                            col_idx,
                            weights,
                        })
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

impl HealpixPlan {
    /// Extract an exact CSR weight matrix from a [`HealpixPlan`] (`Bilinear` or `Nearest`).
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let n_src = self.source.npoints;
        let n_tgt = self.n_targets;
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0_u64);

        match &self.kernel {
            HealpixPlanKernel::SeparableRingBilinear {
                n_tlon,
                rows,
                ring_tables,
                ring_to_nest_lut,
                ..
            } => {
                let n_tlon = *n_tlon;
                let lut = ring_to_nest_lut.as_deref();
                let mut col_idx = Vec::with_capacity(n_tgt * 4);
                let mut weights = Vec::with_capacity(n_tgt * 4);
                for row in rows {
                    let t_n = &ring_tables[row.tab_n as usize];
                    let t_s = &ring_tables[row.tab_s as usize];
                    let wn = row.w_n;
                    let ws = row.w_s;
                    let off_n = row.off_n;
                    let off_s = row.off_s;
                    for tx in 0..n_tlon {
                        let fn_hi = t_n.frac[tx];
                        let fs_hi = t_s.frac[tx];
                        if wn.is_finite()
                            && ws.is_finite()
                            && fn_hi.is_finite()
                            && fs_hi.is_finite()
                        {
                            let fn_lo = 1.0 - fn_hi;
                            let fs_lo = 1.0 - fs_hi;
                            let map_col = |ring_idx: usize| -> u32 {
                                match lut {
                                    Some(l) => l[ring_idx],
                                    None => ring_idx as u32,
                                }
                            };
                            let pairs = [
                                (map_col(off_n + t_n.col0[tx] as usize), wn * fn_lo),
                                (map_col(off_n + t_n.col1[tx] as usize), wn * fn_hi),
                                (map_col(off_s + t_s.col0[tx] as usize), ws * fs_lo),
                                (map_col(off_s + t_s.col1[tx] as usize), ws * fs_hi),
                            ];
                            push_dedup_nonzero_row(&pairs, &mut col_idx, &mut weights);
                        }
                        row_ptr.push(col_idx.len() as u64);
                    }
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
            HealpixPlanKernel::UnstructuredBilinear {
                indices,
                weights: ws,
            } => {
                let mut col_idx = Vec::with_capacity(n_tgt * 4);
                let mut weights = Vec::with_capacity(n_tgt * 4);
                for (idx, w) in indices.iter().zip(ws.iter()) {
                    if w.iter().all(|v| v.is_finite()) {
                        let pairs = [
                            (idx[0], w[0]),
                            (idx[1], w[1]),
                            (idx[2], w[2]),
                            (idx[3], w[3]),
                        ];
                        push_dedup_nonzero_row(&pairs, &mut col_idx, &mut weights);
                    }
                    row_ptr.push(col_idx.len() as u64);
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
            HealpixPlanKernel::Nearest { indices } => {
                let mut col_idx = Vec::with_capacity(n_tgt);
                let mut weights = Vec::with_capacity(n_tgt);
                for &c in indices {
                    if c != u32::MAX {
                        col_idx.push(c);
                        weights.push(1.0);
                    }
                    row_ptr.push(col_idx.len() as u64);
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
        }
    }
}

/// Extract an identity/reorder CSR weight matrix for same-nside HEALPix -> HEALPix.
pub fn extract_healpix_same_nside_csr(
    src: HealpixGridSpec,
    tgt: HealpixGridSpec,
) -> Result<CsrWeights> {
    if src.nside != tgt.nside {
        return Err(FullposError::InvalidArgument(
            "extract_healpix_same_nside_csr requires matching nside".to_string(),
        ));
    }
    let n = src.npoints;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n);
    let weights = vec![1.0_f64; n];
    row_ptr.push(0_u64);
    match (src.order, tgt.order) {
        (HealpixOrder::Ring, HealpixOrder::Ring) | (HealpixOrder::Nested, HealpixOrder::Nested) => {
            for i in 0..n {
                col_idx.push(i as u32);
                row_ptr.push((i + 1) as u64);
            }
        }
        (HealpixOrder::Ring, HealpixOrder::Nested) => {
            for t_nest in 0..n {
                col_idx.push(src.nest_to_ring(t_nest) as u32);
                row_ptr.push((t_nest + 1) as u64);
            }
        }
        (HealpixOrder::Nested, HealpixOrder::Ring) => {
            for t_ring in 0..n {
                col_idx.push(src.ring_to_nest(t_ring) as u32);
                row_ptr.push((t_ring + 1) as u64);
            }
        }
    }
    Ok(CsrWeights {
        n_tgt: n,
        n_src: n,
        row_ptr,
        col_idx,
        weights,
    })
}

/// Helper to query longitude overlap column coverage & entries for `SeparableRings`.
#[inline]
fn push_lon_table_entries(
    table: &LonOverlapTable,
    s_off: usize,
    ct: usize,
    lat_scale: f64,
    out: &mut Vec<(u32, f64)>,
) {
    match &table.kind {
        LonTableKind::Identity => {
            out.push(((s_off + ct) as u32, lat_scale));
        }
        LonTableKind::TwoTap { c0, c1, w0, w1 } => {
            if w0[ct] != 0.0 {
                out.push(((s_off + c0[ct] as usize) as u32, lat_scale * w0[ct]));
            }
            if w1[ct] != 0.0 {
                out.push(((s_off + c1[ct] as usize) as u32, lat_scale * w1[ct]));
            }
        }
        LonTableKind::Csr {
            col_ptr,
            src_col,
            w_lon,
            ..
        } => {
            let start = col_ptr[ct] as usize;
            let end = col_ptr[ct + 1] as usize;
            for k in start..end {
                let w = lat_scale * w_lon[k];
                if w != 0.0 {
                    out.push(((s_off + src_col[k] as usize) as u32, w));
                }
            }
        }
    }
}

#[inline]
fn lon_table_cov_frac(table: &LonOverlapTable, ct: usize) -> f64 {
    if table.full_coverage {
        return 1.0;
    }
    match &table.kind {
        LonTableKind::Identity | LonTableKind::TwoTap { .. } => 1.0,
        LonTableKind::Csr { tgt_cov_frac, .. } => {
            if tgt_cov_frac.is_empty() {
                1.0
            } else {
                tgt_cov_frac[ct]
            }
        }
    }
}

impl ConservativePlan {
    /// Extract an exact CSR weight matrix from a [`ConservativePlan`] (`SparseCsr`,
    /// `HealpixQuadtree`, or `SeparableRings`).
    ///
    /// Decompresses separable latitude-ring / longitude-arc overlap tables or
    /// HEALPix parent-child quadtree ratios into explicit `(row_ptr, col_idx, weights)`
    /// for `.fpw` / ESMF / SCRIP persistence.
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let n_src = self.n_src;
        let n_tgt = self.n_tgt;
        match &self.kernel {
            ConservativeKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => Ok(CsrWeights {
                n_tgt,
                n_src,
                row_ptr: row_ptr.iter().map(|&v| v as u64).collect(),
                col_idx: col_idx.clone(),
                weights: weights.clone(),
            }),
            ConservativeKernel::HealpixQuadtree(mode) => {
                let mut row_ptr = Vec::with_capacity(n_tgt + 1);
                row_ptr.push(0_u64);
                match mode {
                    QuadtreeMode::SameNside { src, tgt } => {
                        return extract_healpix_same_nside_csr(*src, *tgt);
                    }
                    QuadtreeMode::Coarsen { src, tgt, shift } => {
                        let lr = shift / 2;
                        let ratio = 1_usize << lr;
                        let n_children = 1_usize << shift;
                        let inv_children = 1.0 / (n_children as f64);
                        let mut col_idx = Vec::with_capacity(n_tgt * n_children);
                        let weights = vec![inv_children; n_tgt * n_children];
                        match (src.order, tgt.order) {
                            (HealpixOrder::Nested, HealpixOrder::Nested) => {
                                for t in 0..n_tgt {
                                    let c0 = t << shift;
                                    for c in c0..c0 + n_children {
                                        col_idx.push(c as u32);
                                    }
                                    row_ptr.push(col_idx.len() as u64);
                                }
                            }
                            (HealpixOrder::Nested, HealpixOrder::Ring) => {
                                let t_k = tgt.nside.trailing_zeros();
                                for t_ring in 0..n_tgt {
                                    let t_nest = tgt.ring_to_nest(t_ring);
                                    let _ = t_k;
                                    let c0 = t_nest << shift;
                                    for c in c0..c0 + n_children {
                                        col_idx.push(c as u32);
                                    }
                                    row_ptr.push(col_idx.len() as u64);
                                }
                            }
                            (HealpixOrder::Ring, HealpixOrder::Ring) => {
                                let mut row_cols = vec![0_u32; n_children];
                                let mut ring_children = Vec::new();
                                for j_ring in 0..tgt.nrings {
                                    let nt = tgt.ring_nlon(j_ring);
                                    ring_children.resize(nt * n_children, 0_u32);
                                    for_each_ring_pixel_fij(*tgt, j_ring, |k_lon, f, tx, ty| {
                                        let sx0 = tx << lr;
                                        let sy0 = ty << lr;
                                        let mut idx = 0_usize;
                                        for sy in sy0..sy0 + ratio {
                                            for sx in sx0..sx0 + ratio {
                                                row_cols[idx] =
                                                    hp_fij_to_ring(*src, f, sx, sy) as u32;
                                                idx += 1;
                                            }
                                        }
                                        row_cols.sort_unstable();
                                        let dst_off = k_lon * n_children;
                                        ring_children[dst_off..dst_off + n_children]
                                            .copy_from_slice(&row_cols);
                                    });
                                    for ch in ring_children.chunks_exact(n_children) {
                                        col_idx.extend_from_slice(ch);
                                        row_ptr.push(col_idx.len() as u64);
                                    }
                                }
                            }
                            (HealpixOrder::Ring, HealpixOrder::Nested) => {
                                let t_k = tgt.nside.trailing_zeros();
                                let mut row_cols = vec![0_u32; n_children];
                                for p_nest in 0..n_tgt {
                                    let (f, tx, ty) = hp_nest_to_fij(p_nest, t_k);
                                    let sx0 = tx << lr;
                                    let sy0 = ty << lr;
                                    let mut idx = 0_usize;
                                    for sy in sy0..sy0 + ratio {
                                        for sx in sx0..sx0 + ratio {
                                            row_cols[idx] = hp_fij_to_ring(*src, f, sx, sy) as u32;
                                            idx += 1;
                                        }
                                    }
                                    row_cols.sort_unstable();
                                    col_idx.extend_from_slice(&row_cols);
                                    row_ptr.push(col_idx.len() as u64);
                                }
                            }
                        }
                        Ok(CsrWeights {
                            n_tgt,
                            n_src,
                            row_ptr,
                            col_idx,
                            weights,
                        })
                    }
                    QuadtreeMode::Refine { src, tgt, shift } => {
                        let lr = shift / 2;
                        let mut col_idx = Vec::with_capacity(n_tgt);
                        let weights = vec![1.0_f64; n_tgt];
                        match (src.order, tgt.order) {
                            (HealpixOrder::Nested, HealpixOrder::Nested) => {
                                for t in 0..n_tgt {
                                    col_idx.push((t >> shift) as u32);
                                    row_ptr.push((t + 1) as u64);
                                }
                            }
                            (HealpixOrder::Nested, HealpixOrder::Ring) => {
                                for t_ring in 0..n_tgt {
                                    let t_nest = tgt.ring_to_nest(t_ring);
                                    col_idx.push((t_nest >> shift) as u32);
                                    row_ptr.push((t_ring + 1) as u64);
                                }
                            }
                            (HealpixOrder::Ring, HealpixOrder::Ring) => {
                                for j_ring in 0..tgt.nrings {
                                    let nt = tgt.ring_nlon(j_ring);
                                    let mut row_cols = vec![0_u32; nt];
                                    for_each_ring_pixel_fij(*tgt, j_ring, |k_lon, f, tx, ty| {
                                        row_cols[k_lon] =
                                            hp_fij_to_ring(*src, f, tx >> lr, ty >> lr) as u32;
                                    });
                                    for c in row_cols {
                                        col_idx.push(c);
                                        row_ptr.push(col_idx.len() as u64);
                                    }
                                }
                            }
                            (HealpixOrder::Ring, HealpixOrder::Nested) => {
                                for p_nest in 0..n_tgt {
                                    col_idx.push(src.nest_to_ring(p_nest >> shift) as u32);
                                    row_ptr.push((p_nest + 1) as u64);
                                }
                            }
                        }
                        Ok(CsrWeights {
                            n_tgt,
                            n_src,
                            row_ptr,
                            col_idx,
                            weights,
                        })
                    }
                }
            }
            ConservativeKernel::SeparableRings {
                rows, lon_tables, ..
            } => {
                let mut row_ptr = Vec::with_capacity(n_tgt + 1);
                row_ptr.push(0_u64);
                let mut col_idx = Vec::with_capacity(n_tgt * 4);
                let mut weights = Vec::with_capacity(n_tgt * 4);

                let ascending_user =
                    rows.len() <= 1 || rows[0].tgt_user_off <= rows[rows.len() - 1].tgt_user_off;
                let mut row_buf: Vec<(u32, f64)> = Vec::with_capacity(16);

                let process_row =
                    |row: &crate::conservative::SepLatTargetRow,
                     row_ptr: &mut Vec<u64>,
                     col_idx: &mut Vec<u32>,
                     weights: &mut Vec<f64>,
                     row_buf: &mut Vec<(u32, f64)>| {
                        let nt = row.n_tgt_cols;
                        if row.overlaps.is_empty() || row.dz_cov <= 0.0 {
                            for _ in 0..nt {
                                row_ptr.push(col_idx.len() as u64);
                            }
                            return;
                        }
                        if row.overlaps.len() == 1 {
                            let &(_, s_off, _, _, tab_idx) = &row.overlaps[0];
                            let table = &lon_tables[tab_idx as usize];
                            for step in 0..nt {
                                let ct = if row.tgt_lon_reversed {
                                    nt - 1 - step
                                } else {
                                    step
                                };
                                row_buf.clear();
                                let cov = lon_table_cov_frac(table, ct);
                                if cov > 0.0 {
                                    let scale = if table.full_coverage { 1.0 } else { 1.0 / cov };
                                    push_lon_table_entries(table, s_off, ct, scale, row_buf);
                                }
                                for &(c, w) in row_buf.iter() {
                                    col_idx.push(c);
                                    weights.push(w);
                                }
                                row_ptr.push(col_idx.len() as u64);
                            }
                        } else {
                            for step in 0..nt {
                                let ct = if row.tgt_lon_reversed {
                                    nt - 1 - step
                                } else {
                                    step
                                };
                                row_buf.clear();
                                let den = if row.all_tables_full_cov {
                                    row.dz_cov
                                } else {
                                    row.overlaps
                                        .iter()
                                        .map(|&(_, _, _, dz_ov, tab_idx)| {
                                            dz_ov
                                                * lon_table_cov_frac(
                                                    &lon_tables[tab_idx as usize],
                                                    ct,
                                                )
                                        })
                                        .sum()
                                };
                                if den > 0.0 {
                                    let inv_den = 1.0 / den;
                                    for &(_, s_off, _, dz_ov, tab_idx) in &row.overlaps {
                                        let table = &lon_tables[tab_idx as usize];
                                        push_lon_table_entries(
                                            table,
                                            s_off,
                                            ct,
                                            dz_ov * inv_den,
                                            row_buf,
                                        );
                                    }
                                }
                                for &(c, w) in row_buf.iter() {
                                    col_idx.push(c);
                                    weights.push(w);
                                }
                                row_ptr.push(col_idx.len() as u64);
                            }
                        }
                    };

                if ascending_user {
                    for row in rows {
                        process_row(row, &mut row_ptr, &mut col_idx, &mut weights, &mut row_buf);
                    }
                } else {
                    for row in rows.iter().rev() {
                        process_row(row, &mut row_ptr, &mut col_idx, &mut weights, &mut row_buf);
                    }
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
        }
    }
}

impl KnnPlan {
    /// Extract an exact CSR weight matrix from a [`KnnPlan`].
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let n_src = self.n_src;
        let n_tgt = self.n_tgt;
        match &self.kernel {
            KnnKernel::NearestMap(map) => {
                let mut row_ptr = Vec::with_capacity(n_tgt + 1);
                let mut col_idx = Vec::with_capacity(n_tgt);
                let mut weights = Vec::with_capacity(n_tgt);
                row_ptr.push(0_u64);
                for &c in map {
                    if c != u32::MAX {
                        col_idx.push(c);
                        weights.push(1.0);
                    }
                    row_ptr.push(col_idx.len() as u64);
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr,
                    col_idx,
                    weights,
                })
            }
            KnnKernel::UniformCsr { row_ptr, col_idx } => {
                let mut weights = Vec::with_capacity(col_idx.len());
                for t in 0..n_tgt {
                    let len = (row_ptr[t + 1] - row_ptr[t]) as usize;
                    if len > 0 {
                        let w = 1.0 / (len as f64);
                        weights.resize(weights.len() + len, w);
                    }
                }
                Ok(CsrWeights {
                    n_tgt,
                    n_src,
                    row_ptr: row_ptr.iter().map(|&v| v as u64).collect(),
                    col_idx: col_idx.clone(),
                    weights,
                })
            }
            KnnKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => Ok(CsrWeights {
                n_tgt,
                n_src,
                row_ptr: row_ptr.iter().map(|&v| v as u64).collect(),
                col_idx: col_idx.clone(),
                weights: weights.clone(),
            }),
        }
    }
}

impl RestructurePlan {
    /// Extract an exact CSR weight matrix from a [`RestructurePlan`].
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let mut row_ptr = Vec::with_capacity(self.n_tgt + 1);
        let mut col_idx = Vec::with_capacity(self.pairs.len());
        let weights = vec![1.0_f64; self.pairs.len()];
        row_ptr.push(0_u64);
        let mut cur_t = 0_usize;
        for &(t_u32, s_u32) in &self.pairs {
            let t = t_u32 as usize;
            while cur_t < t {
                cur_t += 1;
                row_ptr.push(col_idx.len() as u64);
            }
            col_idx.push(s_u32);
        }
        while cur_t < self.n_tgt {
            cur_t += 1;
            row_ptr.push(col_idx.len() as u64);
        }
        Ok(CsrWeights {
            n_tgt: self.n_tgt,
            n_src: self.n_src,
            row_ptr,
            col_idx,
            weights,
        })
    }
}

impl VoronoiPlan {
    /// Extract an exact CSR weight matrix from a [`VoronoiPlan`] (`Mean` / `WeightedMean`).
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let weights = if self.weights.is_empty() {
            let mut w = Vec::with_capacity(self.src_idx.len());
            for t in 0..self.n_tgt {
                let len = (self.row_ptr[t + 1] - self.row_ptr[t]) as usize;
                if len > 0 {
                    w.resize(w.len() + len, 1.0 / (len as f64));
                }
            }
            w
        } else {
            self.weights.clone()
        };
        Ok(CsrWeights {
            n_tgt: self.n_tgt,
            n_src: self.n_src,
            row_ptr: self.row_ptr.iter().map(|&v| v as u64).collect(),
            col_idx: self.src_idx.clone(),
            weights,
        })
    }
}

impl FePlan {
    /// Extract an exact CSR weight matrix from a [`FePlan`].
    pub fn to_csr(&self) -> Result<CsrWeights> {
        let mut row_ptr = Vec::with_capacity(self.n_tgt + 1);
        let mut col_idx = Vec::with_capacity(self.n_tgt * 4);
        let mut weights = Vec::with_capacity(self.n_tgt * 4);
        row_ptr.push(0_u64);
        for (idx, w) in self.stencil_idx.iter().zip(self.stencil_w.iter()) {
            for k in 0..4 {
                if idx[k] == EMPTY_VERTEX {
                    break;
                }
                if w[k] != 0.0 {
                    col_idx.push(idx[k]);
                    weights.push(w[k]);
                }
            }
            row_ptr.push(col_idx.len() as u64);
        }
        Ok(CsrWeights {
            n_tgt: self.n_tgt,
            n_src: self.n_src,
            row_ptr,
            col_idx,
            weights,
        })
    }
}

/// Relative cancellation threshold for signed-weight renormalization.
///
/// Mirrors the `1e-11` relative cancellation guard in `compute_pseudo_laplace_weights`:
/// rejects non-positive remaining weight sums and denominators severely cancelled
/// relative to `sum(|w|)` (`wsum <= RENORM_WSUM_REL_EPS * abs_wsum`), while keeping
/// non-negative stencils (`wsum == abs_wsum`) and well-conditioned signed stencils intact.
pub(crate) const RENORM_WSUM_REL_EPS: f64 = 1.0e-11;

#[inline]
pub(crate) fn is_stable_renorm_wsum(wsum: f64, abs_wsum: f64) -> bool {
    wsum.is_finite() && abs_wsum.is_finite() && wsum > 0.0 && wsum > RENORM_WSUM_REL_EPS * abs_wsum
}

/// Precompute `2 * RENORM_WSUM_REL_EPS * max(|w|)` once per batch so masked rows
/// can prove renormalization stability inline in a single multiply-compare.
///
/// Kept non-generic and `#[inline(never)]` so the scan always compiles at the kernel
/// crate's optimization level rather than being inlined into size-optimized FFI wrappers.
/// Returns `f64::INFINITY` if any weight is non-finite (`NaN` or `±inf`) or if
/// `max(|w|)` falls outside `[1e-290, 1e290]`.
#[inline(never)]
pub(crate) fn precompute_renorm_eps_max_w(weights: &[f64]) -> f64 {
    let mut max_abs_w = 0.0_f64;
    let mut any_bad = false;
    for &w in weights {
        let aw = w.abs();
        any_bad |= !aw.is_finite();
        if aw > max_abs_w {
            max_abs_w = aw;
        }
    }
    if !any_bad && (1.0e-290..=1.0e290).contains(&max_abs_w) {
        (2.0 * RENORM_WSUM_REL_EPS) * max_abs_w
    } else {
        f64::INFINITY
    }
}

#[cold]
#[inline(never)]
pub(crate) fn eval_csr_row_missing_is_stable<T: FullposFloat>(
    wsum: f64,
    src: &[T],
    mask: Option<&[bool]>,
    cols: &[u32],
    ws: &[f64],
) -> bool {
    if !wsum.is_finite() || wsum <= 0.0 {
        return false;
    }
    let total_abs: f64 = ws.iter().map(|w| w.abs()).sum();
    if total_abs.is_finite() && wsum > RENORM_WSUM_REL_EPS * total_abs {
        return true;
    }
    let mut abs_wsum = 0.0_f64;
    for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
        let c = c_u32 as usize;
        if let Some(&raw_v) = src.get(c) {
            if mask.is_none_or(|m| m[c]) && raw_v.to_f64().is_finite() {
                abs_wsum += w.abs();
            }
        }
    }
    is_stable_renorm_wsum(wsum, abs_wsum)
}

#[cold]
#[inline(never)]
pub(crate) fn eval_csr_row_missing<T: FullposFloat>(
    src: &[T],
    mask: Option<&[bool]>,
    cols: &[u32],
    ws: &[f64],
    mode: MissingValueMode,
    nan: T,
    oob: Option<&AtomicBool>,
    always_normalize: bool,
) -> T {
    eval_csr_row_missing_bounded(
        src,
        mask,
        cols,
        ws,
        mode,
        nan,
        oob,
        always_normalize,
        f64::INFINITY,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_csr_row_missing_bounded<T: FullposFloat>(
    src: &[T],
    mask: Option<&[bool]>,
    cols: &[u32],
    ws: &[f64],
    mode: MissingValueMode,
    nan: T,
    oob: Option<&AtomicBool>,
    always_normalize: bool,
    fast_eps_max_w: f64,
) -> T {
    if cols.is_empty() {
        return nan;
    }
    if mode == MissingValueMode::Heaviest {
        let Some(off) = heaviest_weight_index(ws) else {
            return nan;
        };
        let c = cols[off] as usize;
        let Some(&v) = src.get(c) else {
            if let Some(flag) = oob {
                flag.store(true, Ordering::Relaxed);
            }
            return nan;
        };
        if mask.is_some_and(|m| !m[c]) {
            return nan;
        }
        return if v.to_f64().is_finite() { v } else { nan };
    }
    if mode == MissingValueMode::MissingIfAny {
        let mut acc = 0.0_f64;
        let mut wsum = 0.0_f64;
        for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = c_u32 as usize;
            let Some(&raw_v) = src.get(c) else {
                if let Some(flag) = oob {
                    flag.store(true, Ordering::Relaxed);
                }
                return nan;
            };
            if w == 0.0 {
                continue;
            }
            if mask.is_some_and(|m| !m[c]) {
                return nan;
            }
            let v = raw_v.to_f64();
            if !v.is_finite() {
                return nan;
            }
            acc = w.mul_add(v, acc);
            wsum += w;
        }
        return if always_normalize {
            let abs_wsum: f64 = ws.iter().map(|w| w.abs()).sum();
            if is_stable_renorm_wsum(wsum, abs_wsum) {
                T::from_f64(acc / wsum)
            } else {
                nan
            }
        } else {
            T::from_f64(acc)
        };
    }

    let check_heaviest = mode == MissingValueMode::MissingIfHeaviest;
    let mut acc = 0.0_f64;
    let mut wsum = 0.0_f64;
    let mut n_missing = 0_usize;
    let mut heaviest_w = f64::NEG_INFINITY;
    let mut heaviest_missing = false;

    for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
        let c = c_u32 as usize;
        let Some(&raw_v) = src.get(c) else {
            if let Some(flag) = oob {
                flag.store(true, Ordering::Relaxed);
            }
            return nan;
        };
        let v = raw_v.to_f64();
        let miss = mask.is_some_and(|m| !m[c]) || !v.is_finite();
        if miss {
            n_missing += 1;
        } else {
            acc = w.mul_add(v, acc);
            wsum += w;
        }
        if check_heaviest && heaviest_w < w {
            heaviest_w = w;
            heaviest_missing = miss;
        }
    }

    if n_missing == 0 && !always_normalize {
        return T::from_f64(acc);
    }
    let fast_ok = wsum.is_finite() && wsum > fast_eps_max_w * (ws.len() as f64);
    if n_missing == cols.len()
        || (check_heaviest && heaviest_missing)
        || (!fast_ok && !eval_csr_row_missing_is_stable(wsum, src, mask, cols, ws))
    {
        nan
    } else {
        T::from_f64(acc / wsum)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_csr_field_range<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    src: &[T],
    mask: Option<&[bool]>,
    base: usize,
    out_slice: &mut [T],
    mode: MissingValueMode,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
    fast_eps_max_w: f64,
) {
    let nan = T::from_f64(f64::NAN);
    if mode == MissingValueMode::Heaviest || mask.is_some() {
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start_u64 = row_ptr[t];
            let end_u64 = row_ptr[t + 1];
            if start_u64 > end_u64 || end_u64 > nnz_u64 {
                bad_rp.store(true, Ordering::Relaxed);
                return;
            }
            let start = start_u64 as usize;
            let end = end_u64 as usize;
            *dst = eval_csr_row_missing_bounded(
                src,
                mask,
                &col_idx[start..end],
                &weights[start..end],
                mode,
                nan,
                Some(oob),
                false,
                fast_eps_max_w,
            );
        }
        return;
    }

    // Zero pre-scan IEEE-754 fast path: any NaN/±Inf in a row makes `acc` non-finite
    // (including `0.0 * NaN == NaN`) and dispatches to the cold missing-value handler.
    let n_src = src.len();
    for (k, dst) in out_slice.iter_mut().enumerate() {
        let t = base + k;
        let start_u64 = row_ptr[t];
        let end_u64 = row_ptr[t + 1];
        if start_u64 > end_u64 || end_u64 > nnz_u64 {
            bad_rp.store(true, Ordering::Relaxed);
            return;
        }
        let start = start_u64 as usize;
        let end = end_u64 as usize;
        if start == end {
            *dst = nan;
            continue;
        }
        let cols = &col_idx[start..end];
        let ws = &weights[start..end];
        let mut acc = 0.0_f64;
        for (&col_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = col_u32 as usize;
            if c < n_src {
                acc += w * src[c].to_f64();
            } else {
                oob.store(true, Ordering::Relaxed);
                acc = f64::NAN;
                break;
            }
        }
        *dst = if acc.is_finite() {
            T::from_f64(acc)
        } else {
            eval_csr_row_missing(src, None, cols, ws, mode, nan, Some(oob), false)
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_csr_field<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    src: &[T],
    mask: Option<&[bool]>,
    out: &mut [T],
    mode: MissingValueMode,
    parallelize_inner: bool,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
    fast_eps_max_w: f64,
) {
    let n_tgt = out.len();
    if parallelize_inner && should_parallelize(n_tgt) {
        let tile = target_tile_size();
        par_chunks_mut(out, tile, true, |start, chunk| {
            eval_csr_field_range(
                row_ptr,
                col_idx,
                weights,
                nnz_u64,
                src,
                mask,
                start,
                chunk,
                mode,
                oob,
                bad_rp,
                fast_eps_max_w,
            );
        });
    } else {
        eval_csr_field_range(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            src,
            mask,
            0,
            out,
            mode,
            oob,
            bad_rp,
            fast_eps_max_w,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_csr_tile_strip_const<T: FullposFloat, const K: usize>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    t0: usize,
    tile_len: usize,
    srcs: [&[T]; K],
    outs: &mut [&mut [T]],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
) {
    let n_src = srcs[0].len();
    for local_t in 0..tile_len {
        let t = t0 + local_t;
        let start_u64 = row_ptr[t];
        let end_u64 = row_ptr[t + 1];
        if start_u64 > end_u64 || end_u64 > nnz_u64 {
            bad_rp.store(true, Ordering::Relaxed);
            return;
        }
        let start = start_u64 as usize;
        let end = end_u64 as usize;
        if start == end {
            for out_f in outs[..K].iter_mut() {
                out_f[local_t] = nan;
            }
            continue;
        }
        let cols = &col_idx[start..end];
        let ws = &weights[start..end];
        let mut acc = [0.0_f64; K];
        let mut row_oob = false;
        for (&col_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = col_u32 as usize;
            if c >= n_src {
                oob.store(true, Ordering::Relaxed);
                row_oob = true;
                break;
            }
            for k in 0..K {
                acc[k] += w * srcs[k][c].to_f64();
            }
        }
        if row_oob {
            for out_f in outs[..K].iter_mut() {
                out_f[local_t] = nan;
            }
            continue;
        }
        let mut acc_sum = 0.0_f64;
        for k in 0..K {
            acc_sum += acc[k];
        }
        if acc_sum.is_finite() {
            for k in 0..K {
                outs[k][local_t] = T::from_f64(acc[k]);
            }
        } else {
            for k in 0..K {
                let a = acc[k];
                outs[k][local_t] = if a.is_finite() {
                    T::from_f64(a)
                } else {
                    eval_csr_row_missing(srcs[k], None, cols, ws, mode, nan, Some(oob), false)
                };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_csr_tile_all_fields<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    t0: usize,
    tile_len: usize,
    values: &[T],
    n_src: usize,
    outs: &mut [&mut [T]],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
) {
    let nfields = outs.len();
    let mut f = 0_usize;
    while f + 8 <= nfields {
        let b = f * n_src;
        let srcs: [&[T]; 8] = [
            &values[b..b + n_src],
            &values[b + n_src..b + 2 * n_src],
            &values[b + 2 * n_src..b + 3 * n_src],
            &values[b + 3 * n_src..b + 4 * n_src],
            &values[b + 4 * n_src..b + 5 * n_src],
            &values[b + 5 * n_src..b + 6 * n_src],
            &values[b + 6 * n_src..b + 7 * n_src],
            &values[b + 7 * n_src..b + 8 * n_src],
        ];
        eval_csr_tile_strip_const::<T, 8>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            srcs,
            &mut outs[f..f + 8],
            mode,
            nan,
            oob,
            bad_rp,
        );
        f += 8;
    }
    if f + 4 <= nfields {
        let b = f * n_src;
        let srcs: [&[T]; 4] = [
            &values[b..b + n_src],
            &values[b + n_src..b + 2 * n_src],
            &values[b + 2 * n_src..b + 3 * n_src],
            &values[b + 3 * n_src..b + 4 * n_src],
        ];
        eval_csr_tile_strip_const::<T, 4>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            srcs,
            &mut outs[f..f + 4],
            mode,
            nan,
            oob,
            bad_rp,
        );
        f += 4;
    }
    if f + 2 <= nfields {
        let b = f * n_src;
        let srcs: [&[T]; 2] = [&values[b..b + n_src], &values[b + n_src..b + 2 * n_src]];
        eval_csr_tile_strip_const::<T, 2>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            srcs,
            &mut outs[f..f + 2],
            mode,
            nan,
            oob,
            bad_rp,
        );
        f += 2;
    }
    if f < nfields {
        let b = f * n_src;
        let srcs: [&[T]; 1] = [&values[b..b + n_src]];
        eval_csr_tile_strip_const::<T, 1>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            srcs,
            &mut outs[f..f + 1],
            mode,
            nan,
            oob,
            bad_rp,
        );
    }
}

/// Apply a precomputed CSR weight matrix `(row_ptr, col_idx, weights)` of shape `(n_tgt, n_src)`
/// to a C-contiguous field-major batch `(nfields, n_src) -> (nfields, n_tgt)` in native `f32` or
/// `f64`, with optional shared `(n_src,)` or per-field `(nfields, n_src)` `src_mask` and full
/// [`MissingValueMode`] support.
#[allow(clippy::too_many_arguments)]
pub fn apply_csr_batch<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    apply_csr_slabs_core(
        row_ptr,
        col_idx,
        weights,
        n_src,
        values,
        nfields,
        src_mask,
        missing_mode,
        None,
    )
}

/// Apply a precomputed CSR weight matrix `(row_ptr, col_idx, weights)` directly into a
/// caller-provided C-contiguous output buffer `out` of length `nfields * n_tgt`.
#[allow(clippy::too_many_arguments)]
pub fn apply_csr_into_slice<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    out: &mut [T],
) -> Result<()> {
    apply_csr_slabs_into_core(
        row_ptr,
        col_idx,
        weights,
        n_src,
        values,
        nfields,
        src_mask,
        missing_mode,
        None,
        out,
    )
}

/// Apply a precomputed CSR weight matrix in bounded field slabs of at most `slab_fields` fields
/// per tile wave, capping temporary tile-pointer scratch and keeping active field slices L2/L3-resident.
#[allow(clippy::too_many_arguments)]
pub fn apply_csr_slabs<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    slab_fields: usize,
) -> Result<Vec<T>> {
    if slab_fields == 0 {
        return Err(FullposError::InvalidArgument(
            "slab_fields must be >= 1".to_string(),
        ));
    }
    apply_csr_slabs_core(
        row_ptr,
        col_idx,
        weights,
        n_src,
        values,
        nfields,
        src_mask,
        missing_mode,
        Some(slab_fields),
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_csr_slabs_core<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    slab_fields_override: Option<usize>,
) -> Result<Vec<T>> {
    let n_tgt = row_ptr.len().saturating_sub(1);
    let out_len = if nfields > 0 {
        n_tgt.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("CSR batch output size overflows usize".to_string())
        })?
    } else {
        0
    };
    let mut out = vec![T::ZERO; out_len];
    apply_csr_slabs_into_core(
        row_ptr,
        col_idx,
        weights,
        n_src,
        values,
        nfields,
        src_mask,
        missing_mode,
        slab_fields_override,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn apply_csr_slabs_into_core<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    slab_fields_override: Option<usize>,
    out: &mut [T],
) -> Result<()> {
    if row_ptr.is_empty() {
        return Err(FullposError::InvalidArgument(
            "row_ptr must have length >= 1".to_string(),
        ));
    }
    if row_ptr[0] != 0 {
        return Err(FullposError::InvalidArgument(format!(
            "row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    let n_tgt = row_ptr.len() - 1;
    let nnz_u64 = row_ptr[n_tgt];
    let nnz = usize::try_from(nnz_u64)
        .map_err(|_| FullposError::InvalidArgument("CSR nnz exceeds platform usize".to_string()))?;
    if col_idx.len() != nnz || weights.len() != nnz {
        return Err(FullposError::dim_mismatch(
            format!("col_idx and weights length {nnz}"),
            format!("({}, {})", col_idx.len(), weights.len()),
        ));
    }
    let (out_len, per_field_mask) =
        validate_batch_and_mask("CSR", values.len(), n_src, n_tgt, nfields, src_mask, false)?;
    if out.len() != out_len {
        return Err(FullposError::dim_mismatch(
            format!("{out_len} output elements"),
            format!("{} output elements", out.len()),
        ));
    }
    if n_tgt == 0 {
        return Ok(());
    }

    let oob = AtomicBool::new(false);
    let bad_rp = AtomicBool::new(false);
    let nan = T::from_f64(f64::NAN);
    let tile_size = target_tile_size();
    let fast_eps_max_w = if src_mask.is_some()
        && matches!(
            missing_mode,
            MissingValueMode::Renormalize | MissingValueMode::MissingIfHeaviest
        ) {
        precompute_renorm_eps_max_w(weights)
    } else {
        f64::INFINITY
    };

    // Target-row-tiled SpMM fast path: streams in bounded field slabs and bounded waves of
    // `tile_size` target rows with a single reusable flat slice buffer (zero `Vec<Vec<...>>`).
    if n_src == 0 {
        let mask_f = src_mask.map(|_| &[][..]);
        for out_f in out.chunks_exact_mut(n_tgt) {
            eval_csr_field(
                row_ptr,
                col_idx,
                weights,
                nnz_u64,
                &[],
                mask_f,
                out_f,
                missing_mode,
                nfields == 1,
                &oob,
                &bad_rp,
                fast_eps_max_w,
            );
        }
    } else if nfields >= 2 && src_mask.is_none() && missing_mode != MissingValueMode::Heaviest {
        let eff_slab_fields = match slab_fields_override {
            Some(s) => s.min(nfields).max(1),
            None => {
                let max_fields = runtime_config::max_fields_per_chunk().max(1);
                let field_bytes = n_src
                    .saturating_add(n_tgt)
                    .saturating_mul(core::mem::size_of::<T>())
                    .max(1);
                let budget_fields =
                    (runtime_config::horizontal_cache_max_bytes() / field_bytes).max(1);
                max_fields.min(budget_fields).min(nfields).max(1)
            }
        };
        let wave_tiles = (fullpos_core::active_rayon_threads() * 8).clamp(8, 256);
        let mut tile_slices: Vec<&mut [T]> = Vec::new();
        let mut tile_meta: Vec<(usize, usize)> = Vec::new();

        for (out_slab, val_slab) in out
            .chunks_mut(eff_slab_fields * n_tgt)
            .zip(values.chunks(eff_slab_fields * n_src))
        {
            let nf = out_slab.len() / n_tgt;
            if nf == 1 {
                eval_csr_field(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    val_slab,
                    None,
                    out_slab,
                    missing_mode,
                    true,
                    &oob,
                    &bad_rp,
                    f64::INFINITY,
                );
                continue;
            }
            let mut rem_rows: Vec<&mut [T]> = out_slab.chunks_exact_mut(n_tgt).collect();
            let mut t0 = 0_usize;
            while t0 < n_tgt {
                tile_slices.clear();
                tile_meta.clear();
                let mut wave_rows = 0_usize;
                for _ in 0..wave_tiles {
                    if t0 >= n_tgt {
                        break;
                    }
                    let tile_len = (n_tgt - t0).min(tile_size);
                    for row in rem_rows.iter_mut() {
                        let slice = core::mem::take(row);
                        let (head, tail) = slice.split_at_mut(tile_len);
                        *row = tail;
                        tile_slices.push(head);
                    }
                    tile_meta.push((t0, tile_len));
                    t0 += tile_len;
                    wave_rows += tile_len;
                }
                let use_par =
                    should_parallelize(wave_rows.saturating_mul(nf)) && tile_meta.len() > 1;
                par_chunks_mut(&mut tile_slices, nf, use_par, |start, tile_outs| {
                    let (row_start, tile_len) = tile_meta[start / nf];
                    eval_csr_tile_all_fields(
                        row_ptr,
                        col_idx,
                        weights,
                        nnz_u64,
                        row_start,
                        tile_len,
                        val_slab,
                        n_src,
                        tile_outs,
                        missing_mode,
                        nan,
                        &oob,
                        &bad_rp,
                    );
                });
            }
        }
    } else {
        let n_threads = fullpos_core::active_rayon_threads();
        if nfields > 1 && should_parallelize(out_len) {
            let par_inner = nfields < n_threads && n_tgt >= PAR_WORK_THRESHOLD;
            par_chunks_mut(out, n_tgt, true, |start, out_f| {
                let f = start / n_tgt;
                let src_f = &values[f * n_src..(f + 1) * n_src];
                let mask_f = src_mask.map(|m| {
                    if per_field_mask {
                        &m[f * n_src..(f + 1) * n_src]
                    } else {
                        m
                    }
                });
                eval_csr_field(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    src_f,
                    mask_f,
                    out_f,
                    missing_mode,
                    par_inner,
                    &oob,
                    &bad_rp,
                    fast_eps_max_w,
                );
            });
        } else {
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(n_tgt)
                .zip(values.chunks_exact(n_src))
                .enumerate()
            {
                let mask_f = src_mask.map(|m| {
                    if per_field_mask {
                        &m[f * n_src..(f + 1) * n_src]
                    } else {
                        m
                    }
                });
                eval_csr_field(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    src_f,
                    mask_f,
                    out_f,
                    missing_mode,
                    nfields == 1,
                    &oob,
                    &bad_rp,
                    fast_eps_max_w,
                );
            }
        }
    }

    if bad_rp.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(
            "row_ptr must be monotonically non-decreasing and bounded by nnz".to_string(),
        ));
    }
    if oob.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(format!(
            "CSR column index out of bounds for n_src={n_src}"
        )));
    }
    Ok(())
}

#[inline]
fn eval_quad12_renormalized_clamped<T: FullposFloat>(
    idx_s: &[u32],
    w_s: &[f64],
    src: &[T],
    mask_row: Option<&[bool]>,
    nan: T,
    ze: f64,
) -> T {
    let mut sum_wv = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut init = false;
    let mut zmn = 0.0_f64;
    let mut zmx = 0.0_f64;
    for k in 0..12 {
        let w = w_s[k];
        if w == 0.0 {
            continue;
        }
        let c = idx_s[k] as usize;
        if mask_row.is_none_or(|m| m[c]) && src[c].is_finite() {
            let v = src[c].to_f64();
            sum_wv += w * v;
            sum_w += w;
            if k < 4 && w >= ze {
                update_bounds_nan_preserving(&mut init, &mut zmn, &mut zmx, v);
            }
        }
    }
    if !eval_csr_row_missing_is_stable(sum_w, src, mask_row, &idx_s[..12], &w_s[..12]) {
        return nan;
    }
    let val = sum_wv / sum_w;
    if !val.is_finite() {
        return nan;
    }
    if init {
        T::from_f64(clamp_nan_preserving(val, zmn, zmx))
    } else {
        T::from_f64(val)
    }
}

#[inline(never)]
fn validate_quad12_stencil_inputs(
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values_len: usize,
    nfields: usize,
    src_mask: Option<&[bool]>,
) -> Result<(usize, usize, bool)> {
    if col_idx.len() != weights.len() || !col_idx.len().is_multiple_of(12) {
        return Err(FullposError::InvalidArgument(format!(
            "quadratic12 stencil col_idx ({}) and weights ({}) must have equal lengths divisible by 12",
            col_idx.len(),
            weights.len()
        )));
    }
    if nfields == 0 {
        return Err(FullposError::InvalidArgument(
            "nfields must be positive".to_string(),
        ));
    }
    let n_tgt = col_idx.len() / 12;
    let expected_in = n_src.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument("stencil batch input size overflows usize".to_string())
    })?;
    if values_len != expected_in {
        return Err(FullposError::dim_mismatch(
            format!("{expected_in} elements ({nfields} fields x {n_src} source points)"),
            format!("{values_len} elements"),
        ));
    }
    let per_field_mask = match src_mask {
        None => false,
        Some(m) if m.len() == n_src => false,
        Some(m) if m.len() == expected_in => true,
        Some(m) => {
            return Err(FullposError::dim_mismatch(
                format!("{n_src} or {expected_in} mask entries"),
                format!("{} mask entries", m.len()),
            ));
        }
    };
    let out_len = n_tgt.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument("stencil batch output size overflows usize".to_string())
    })?;
    Ok((n_tgt, out_len, per_field_mask))
}

/// Apply a pre-extracted 12-point `quadratic12` stencil `(col_idx, weights)` with
/// runtime OpenIFS `FPINT12` 4-point monotonic clamping across `nfields` fields.
///
/// Slots `0..4` hold the enclosing 4-point core corners used for `[min, max]`
/// monotonicity clamping after evaluating the 12-point polynomial, while slots
/// `4..12` hold the outer cubic/meridian points. Because clamping is data-dependent,
/// monotonic `quadratic12` persists as this fixed 12-wide stencil in `.fpw`
/// (`FPW_FLAG_STENCIL_QUAD12_MONOTONIC`) rather than a static CSR matrix, while
/// still supporting `src_mask` and [`MissingValueMode`] policies.
#[allow(clippy::too_many_arguments)]
pub fn apply_quadratic12_monotonic_stencil_batch<T: FullposFloat>(
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let (n_tgt, out_len, per_field_mask) =
        validate_quad12_stencil_inputs(col_idx, weights, n_src, values.len(), nfields, src_mask)?;
    let mut out = vec![T::ZERO; out_len];
    if n_tgt == 0 {
        return Ok(out);
    }

    let oob = AtomicBool::new(false);
    let nan = T::from_f64(f64::NAN);
    const ZE: f64 = f64::EPSILON * 10.0;

    let eval_row = |src: &[T], mask_row: Option<&[bool]>, row: usize| -> T {
        let base = row * 12;
        let idx_s = &col_idx[base..base + 12];
        let w_s = &weights[base..base + 12];

        let mut all_valid = true;
        let mut any_nonzero_finite_w = false;

        for k in 0..12 {
            let c = idx_s[k] as usize;
            if c >= n_src {
                oob.store(true, Ordering::Relaxed);
                return nan;
            }
            let w = w_s[k];
            if !w.is_finite() {
                return nan;
            }
            if w != 0.0 {
                any_nonzero_finite_w = true;
                if mask_row.is_some_and(|m| !m[c]) || !src[c].is_finite() {
                    all_valid = false;
                }
            }
        }

        if !any_nonzero_finite_w {
            return nan;
        }
        if missing_mode == MissingValueMode::Heaviest {
            let Some(hk) = heaviest_weight_index(w_s) else {
                return nan;
            };
            let hc = idx_s[hk] as usize;
            return if mask_row.is_none_or(|m| m[hc]) && src[hc].is_finite() {
                src[hc]
            } else {
                nan
            };
        }
        if all_valid {
            let mut sum = 0.0_f64;
            for k in 0..12 {
                let w = w_s[k];
                if w != 0.0 {
                    sum += w * src[idx_s[k] as usize].to_f64();
                }
            }
            let val_t = T::from_f64(sum);
            let val_f = val_t.to_f64();
            if !val_f.is_finite() {
                return nan;
            }
            let mut init = false;
            let mut zmn = 0.0_f64;
            let mut zmx = 0.0_f64;
            for k in 0..4 {
                if w_s[k] >= ZE {
                    let v = src[idx_s[k] as usize].to_f64();
                    update_bounds_nan_preserving(&mut init, &mut zmn, &mut zmx, v);
                }
            }
            if !init {
                for k in 4..12 {
                    if w_s[k] >= ZE {
                        let v = src[idx_s[k] as usize].to_f64();
                        update_bounds_nan_preserving(&mut init, &mut zmn, &mut zmx, v);
                    }
                }
            }
            return if init {
                T::from_f64(clamp_nan_preserving(val_f, zmn, zmx))
            } else {
                val_t
            };
        }

        match missing_mode {
            MissingValueMode::MissingIfAny => nan,
            MissingValueMode::MissingIfHeaviest => {
                let Some(hk) = heaviest_weight_index(w_s) else {
                    return nan;
                };
                let hc = idx_s[hk] as usize;
                let h_valid = mask_row.is_none_or(|m| m[hc]) && src[hc].is_finite();
                if !h_valid {
                    nan
                } else {
                    eval_quad12_renormalized_clamped(idx_s, w_s, src, mask_row, nan, ZE)
                }
            }
            MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => {
                eval_quad12_renormalized_clamped(idx_s, w_s, src, mask_row, nan, ZE)
            }
            MissingValueMode::Heaviest => unreachable!(),
        }
    };

    if nfields == 1 {
        par_chunks_mut(
            &mut out,
            target_tile_size(),
            should_parallelize(n_tgt),
            |start, chunk| {
                for (i, dst) in chunk.iter_mut().enumerate() {
                    *dst = eval_row(values, src_mask, start + i);
                }
            },
        );
    } else {
        par_chunks_mut(
            &mut out,
            n_tgt,
            should_parallelize(out_len),
            |start, out_f| {
                let f = start / n_tgt;
                let src_f = &values[f * n_src..(f + 1) * n_src];
                let mask_row = src_mask.map(|m| {
                    if per_field_mask {
                        &m[f * n_src..(f + 1) * n_src]
                    } else {
                        m
                    }
                });
                for (row, dst) in out_f.iter_mut().enumerate() {
                    *dst = eval_row(src_f, mask_row, row);
                }
            },
        );
    }

    if oob.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(format!(
            "quadratic12 stencil column index out of bounds for n_src={n_src}"
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conservative::ConservativeGrid;
    use crate::fe::{FeMesh, FeOptions};
    use crate::knn::{DistanceWeighting, KnnPick};
    use crate::suhow::{PolarMode, SourceRowGrid};
    use crate::voronoi::VoronoiConfig;
    use fullpos_core::{octahedral_pl, GaussianGridSpec, HealpixOrder};

    fn synth_lats_rad(nlat: usize) -> Vec<f64> {
        (0..nlat)
            .map(|i| (80.0 - 160.0 * (i as f64) / ((nlat - 1) as f64)).to_radians())
            .collect()
    }

    #[test]
    fn regular_bilinear_and_quad12_csr_match_plan_bit_exact() {
        let src_spec = GaussianGridSpec::octahedral(8).unwrap();
        let src_lats = synth_lats_rad(src_spec.nlat);
        let n_tlat = 9;
        let n_tlon = 18;
        let mut t_lats = Vec::with_capacity(n_tlat * n_tlon);
        let mut t_lons = Vec::with_capacity(n_tlat * n_tlon);
        for iy in 0..n_tlat {
            let lat = (80.0 - 20.0 * (iy as f64)).to_radians();
            for ix in 0..n_tlon {
                t_lats.push(lat);
                t_lons.push((ix as f64 * 20.0).to_radians());
            }
        }
        let field: Vec<f64> = (0..src_spec.npoints)
            .map(|i| ((i * 17) % 97) as f64 * 0.13 - 2.5)
            .collect();

        for (method, polar) in [
            (InterpolationMethod::Bilinear, PolarMode::Legacy),
            (InterpolationMethod::Bilinear, PolarMode::Slextpol),
            (InterpolationMethod::Quadratic12, PolarMode::Legacy),
            (InterpolationMethod::Quadratic12, PolarMode::Slextpol),
        ] {
            let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                SourceRowGrid::from(&src_spec),
                &src_lats,
                &t_lats,
                &t_lons,
                method,
                MonotonicMode::Off,
                polar,
            )
            .unwrap();
            let direct = plan.apply_single(&field).unwrap();
            let csr = plan.to_csr().unwrap();
            let via_csr = apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                csr.n_src,
                &field,
                1,
                None,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
            assert_eq!(direct.len(), via_csr.len());
            for (a, b) in direct.iter().zip(via_csr.iter()) {
                assert!((a - b).abs() < 1.0e-14, "mismatch {a} vs {b}");
            }
        }

        let mono_plan = RegularHorizontalPlan::build_for_grid(
            SourceRowGrid::from(src_spec),
            &src_lats,
            &t_lats,
            &t_lons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
        )
        .unwrap();
        assert!(mono_plan.to_csr().is_err());
    }

    #[test]
    fn halo_nearest_and_average_csr_match_plan() {
        let src_spec = GaussianGridSpec::regular(8, 16).unwrap();
        let src_lats = synth_lats_rad(src_spec.nlat);
        let t_lats = vec![0.5, -0.3, 1.1];
        let t_lons = vec![0.2, 2.7, 5.1];
        let field: Vec<f64> = (0..src_spec.npoints)
            .map(|i| (i as f64) * 0.25 + 1.0)
            .collect();

        for method in [InterpolationMethod::Nearest, InterpolationMethod::Average] {
            let plan =
                HaloHorizontalPlan::build(src_spec.clone(), &src_lats, &t_lats, &t_lons, method, 1)
                    .unwrap();
            let direct = plan.apply_single(&field).unwrap();
            let csr = plan.to_csr().unwrap();
            let via_csr = apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                csr.n_src,
                &field,
                1,
                None,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
            for (a, b) in direct.iter().zip(via_csr.iter()) {
                assert!((a - b).abs() < 1.0e-15, "mismatch {a} vs {b}");
            }
        }
    }

    #[test]
    fn conservative_all_three_kernels_csr_match_plan() {
        let g_oct = ConservativeGrid::GaussianRings {
            lats_rad: synth_lats_rad(8),
            nloen: octahedral_pl(8).unwrap(),
            lon0_rad: 0.0,
            lat_bounds_rad: None,
        };
        let g_ll = ConservativeGrid::RegularLatLon {
            lats_rad: (0..9)
                .map(|i| (80.0 - 20.0 * i as f64).to_radians())
                .collect(),
            lons_rad: (0..18).map(|i| (i as f64 * 20.0).to_radians()).collect(),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        let g_hp1 = ConservativeGrid::Healpix(HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap());
        let g_hp2 =
            ConservativeGrid::Healpix(HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap());
        let g_hp3 = ConservativeGrid::Healpix(HealpixGridSpec::new(3, HealpixOrder::Ring).unwrap());

        for (src, tgt) in [
            (&g_oct, &g_ll),
            (&g_oct, &g_hp1),
            (&g_hp1, &g_ll),
            (&g_hp1, &g_hp2),
            (&g_hp1, &g_hp3),
        ] {
            let plan = ConservativePlan::build(src, tgt).unwrap();
            let field: Vec<f64> = (0..plan.n_src).map(|i| ((i % 31) as f64) + 1.0).collect();
            let direct = plan.apply_single(&field, None).unwrap();
            let csr = plan.to_csr().unwrap();
            let via_csr = apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                csr.n_src,
                &field,
                1,
                None,
                MissingValueMode::MissingIfAll,
            )
            .unwrap();
            for (a, b) in direct.iter().zip(via_csr.iter()) {
                assert!((a - b).abs() < 1.0e-14, "mismatch {a} vs {b}");
            }
        }
    }

    #[test]
    fn healpix_knn_voronoi_fe_restructure_csr_match_plans() {
        let hp_src = HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap();
        let t_lats = vec![0.1, -0.5, 1.2];
        let t_lons = vec![0.4, 2.2, 4.9];
        let hp_field: Vec<f64> = (0..hp_src.npoints).map(|i| (i as f64) * 0.5).collect();
        let hp_plan = HealpixPlan::build(
            hp_src,
            &t_lats,
            &t_lons,
            crate::healpix::HealpixInterpMethod::Bilinear,
        )
        .unwrap();
        let hp_csr = hp_plan.to_csr().unwrap();
        let hp_direct = hp_plan.apply_single(&hp_field).unwrap();
        let hp_via_csr = apply_csr_batch(
            &hp_csr.row_ptr,
            &hp_csr.col_idx,
            &hp_csr.weights,
            hp_csr.n_src,
            &hp_field,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        for (a, b) in hp_direct.iter().zip(hp_via_csr.iter()) {
            assert!((a - b).abs() < 1.0e-15);
        }

        let s_lats = vec![0.0_f64, 0.0, 0.2, 0.2];
        let s_lons = vec![0.0_f64, 0.2, 0.2, 0.0];
        let u_field = vec![10.0_f64, 20.0, 30.0, 40.0];
        let q_lats = vec![0.05_f64, 0.15];
        let q_lons = vec![0.05_f64, 0.15];

        let knn = KnnPlan::build(
            &s_lats,
            &s_lons,
            &q_lats,
            &q_lons,
            KnnPick::NClosest(3),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap();
        let knn_csr = knn.to_csr().unwrap();
        let knn_direct = knn
            .apply_single(&u_field, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        let knn_via_csr = apply_csr_batch(
            &knn_csr.row_ptr,
            &knn_csr.col_idx,
            &knn_csr.weights,
            knn_csr.n_src,
            &u_field,
            1,
            None,
            MissingValueMode::MissingIfHeaviest,
        )
        .unwrap();
        for (a, b) in knn_direct.iter().zip(knn_via_csr.iter()) {
            assert!((a - b).abs() < 1.0e-15);
        }

        let vor = VoronoiPlan::build(
            &s_lats,
            &s_lons,
            &q_lats,
            &q_lons,
            None,
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();
        let vor_csr = vor.to_csr().unwrap();
        let vor_direct = vor.apply_single(&u_field).unwrap();
        let vor_via_csr = apply_csr_batch(
            &vor_csr.row_ptr,
            &vor_csr.col_idx,
            &vor_csr.weights,
            vor_csr.n_src,
            &u_field,
            1,
            None,
            MissingValueMode::MissingIfHeaviest,
        )
        .unwrap();
        for (a, b) in vor_direct.iter().zip(vor_via_csr.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1.0e-15);
            }
        }

        let mesh = FeMesh::from_quads(s_lats.clone(), s_lons.clone(), vec![[0, 1, 2, 3]]).unwrap();
        let fe = FePlan::build(&mesh, &q_lats, &q_lons, None, None, FeOptions::default()).unwrap();
        let fe_csr = fe.to_csr().unwrap();
        let fe_direct = fe.apply_single(&u_field).unwrap();
        let fe_via_csr = apply_csr_batch(
            &fe_csr.row_ptr,
            &fe_csr.col_idx,
            &fe_csr.weights,
            fe_csr.n_src,
            &u_field,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        for (a, b) in fe_direct.iter().zip(fe_via_csr.iter()) {
            assert!((a - b).abs() < 1.0e-15);
        }

        let rest = RestructurePlan::build(&s_lats, &s_lons, &q_lats, &q_lons, None).unwrap();
        let rest_csr = rest.to_csr().unwrap();
        let rest_direct = rest.apply_single(&u_field, None, f64::NAN).unwrap();
        let rest_via_csr = apply_csr_batch(
            &rest_csr.row_ptr,
            &rest_csr.col_idx,
            &rest_csr.weights,
            rest_csr.n_src,
            &u_field,
            1,
            None,
            MissingValueMode::MissingIfHeaviest,
        )
        .unwrap();
        for (a, b) in rest_direct.iter().zip(rest_via_csr.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1.0e-15);
            }
        }
    }

    #[test]
    fn spmm_tiled_multifield_matches_single_field_and_rejects_bad_row_ptr() {
        let row_ptr = vec![0_u64, 2, 2, 5]; // includes an empty row at target index 1
        let col_idx = vec![0_u32, 2, 1, 3, 0];
        let weights = vec![0.4_f64, 0.6, 0.25, 0.5, 0.25];
        let n_src = 4_usize;
        let nfields = 13_usize; // exercises 8 + 4 + 1 strips

        let mut values = Vec::with_capacity(nfields * n_src);
        for f in 0..nfields {
            for c in 0..n_src {
                let v = if f == 5 && c == 1 {
                    f64::NAN
                } else {
                    (f * 10 + c + 1) as f64 * 0.5
                };
                values.push(v);
            }
        }

        for mode in [
            MissingValueMode::Renormalize,
            MissingValueMode::MissingIfAny,
            MissingValueMode::MissingIfHeaviest,
            MissingValueMode::Heaviest,
        ] {
            let batched = apply_csr_batch(
                &row_ptr, &col_idx, &weights, n_src, &values, nfields, None, mode,
            )
            .unwrap();
            for f in 0..nfields {
                let single = apply_csr_batch(
                    &row_ptr,
                    &col_idx,
                    &weights,
                    n_src,
                    &values[f * n_src..(f + 1) * n_src],
                    1,
                    None,
                    mode,
                )
                .unwrap();
                for (a, b) in batched[f * 3..(f + 1) * 3].iter().zip(single.iter()) {
                    if a.is_nan() {
                        assert!(b.is_nan());
                    } else {
                        assert!((a - b).abs() <= 1.0e-15);
                    }
                }
            }
        }

        let bad_rp = vec![0_u64, 3, 2, 5];
        assert!(apply_csr_batch(
            &bad_rp,
            &col_idx,
            &weights,
            n_src,
            &values,
            nfields,
            None,
            MissingValueMode::Renormalize,
        )
        .is_err());
    }

    #[test]
    fn quadratic12_monotonic_stencil_matches_regular_plan_and_handles_missing() {
        let grid = GaussianGridSpec::regular(8, 16).unwrap();
        let src_lats = synth_lats_rad(8);
        let n_tlat = 10;
        let n_tlon = 20;
        let mut flat_lats = Vec::with_capacity(n_tlat * n_tlon);
        let mut flat_lons = Vec::with_capacity(n_tlat * n_tlon);
        for iy in 0..n_tlat {
            let lat = (85.0 - 170.0 * (iy as f64) / ((n_tlat - 1) as f64)).to_radians();
            for ix in 0..n_tlon {
                flat_lats.push(lat);
                flat_lons.push((ix as f64 * (360.0 / n_tlon as f64)).to_radians());
            }
        }
        let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            SourceRowGrid::from(&grid),
            &src_lats,
            &flat_lats,
            &flat_lons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
            PolarMode::Legacy,
        )
        .unwrap();
        assert!(plan.to_csr().is_err());

        let (n_tgt, n_src, col_idx, weights) = plan.extract_quadratic12_stencil().unwrap();
        assert_eq!(n_tgt, 200);
        assert_eq!(n_src, 128);
        assert_eq!(col_idx.len(), 200 * 12);
        assert_eq!(weights.len(), 200 * 12);

        let nfields = 3;
        let mut values = vec![0.0_f64; nfields * n_src];
        for f in 0..nfields {
            for i in 0..n_src {
                let x = i as f64 * 0.13 + (f as f64) * 1.7;
                values[f * n_src + i] = x.sin() + 0.5 * (2.3 * x).cos();
            }
        }
        let expected = plan.apply_batch(&values, nfields).unwrap();
        let got = apply_quadratic12_monotonic_stencil_batch(
            &col_idx,
            &weights,
            n_src,
            &values,
            nfields,
            None,
            MissingValueMode::MissingIfHeaviest,
        )
        .unwrap();
        for (a, b) in expected.iter().zip(got.iter()) {
            assert!((a - b).abs() <= 1.0e-13, "expected {a}, got {b}");
        }

        // Verify f32 parity too
        let values_f32: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let expected_f32 = plan.apply_batch(&values_f32, nfields).unwrap();
        let got_f32 = apply_quadratic12_monotonic_stencil_batch(
            &col_idx,
            &weights,
            n_src,
            &values_f32,
            nfields,
            None,
            MissingValueMode::MissingIfHeaviest,
        )
        .unwrap();
        for (a, b) in expected_f32.iter().zip(got_f32.iter()) {
            assert!((a - b).abs() <= 1.0e-5, "f32 expected {a}, got {b}");
        }

        // All-true src_mask (true = valid) must reproduce unmasked output identically
        let all_valid_mask = vec![true; n_src];
        let got_masked_all_valid = apply_quadratic12_monotonic_stencil_batch(
            &col_idx,
            &weights,
            n_src,
            &values[..n_src],
            1,
            Some(&all_valid_mask),
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        for (a, b) in expected[..n_tgt].iter().zip(got_masked_all_valid.iter()) {
            assert!(
                (a - b).abs() <= 1.0e-13,
                "all-valid mask mismatch: {a} vs {b}"
            );
        }

        // Verify false-masked source points respect MissingIfAny and do not bleed under Renormalize
        let t_int = (0..n_tgt)
            .find(|&t| (0..4).all(|k| weights[t * 12 + k] > 0.0))
            .expect("expected an interior target row with 4 positive core weights");
        let masked_col = col_idx[t_int * 12] as usize;
        let mut mask = vec![true; n_src];
        mask[masked_col] = false;
        let masked = apply_quadratic12_monotonic_stencil_batch(
            &col_idx,
            &weights,
            n_src,
            &values[..n_src],
            1,
            Some(&mask),
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert!(masked[t_int].is_nan());
        for t in 0..n_tgt {
            let row_touches_masked = (0..12)
                .any(|k| weights[t * 12 + k] != 0.0 && col_idx[t * 12 + k] as usize == masked_col);
            if !row_touches_masked {
                assert!((masked[t] - expected[t]).abs() <= 1.0e-13);
            }
        }

        let mut poisoned = values[..n_src].to_vec();
        poisoned[masked_col] = 1.0e9;
        let renorm = apply_quadratic12_monotonic_stencil_batch(
            &col_idx,
            &weights,
            n_src,
            &poisoned,
            1,
            Some(&mask),
            MissingValueMode::Renormalize,
        )
        .unwrap();
        assert!(renorm[t_int].is_finite());
        assert!(
            renorm[t_int].abs() < 10.0,
            "false-masked poison leaked: {}",
            renorm[t_int]
        );
    }

    #[test]
    fn signed_quadratic12_csr_respects_negative_weights_under_mask_and_nan() {
        let grid = GaussianGridSpec::regular(8, 16).unwrap();
        let src_lats = synth_lats_rad(8);
        let mut flat_lats = Vec::with_capacity(48);
        let mut flat_lons = Vec::with_capacity(48);
        for iy in 0..6 {
            let lat = (55.0 - 22.0 * (iy as f64)).to_radians();
            for ix in 0..8 {
                flat_lats.push(lat);
                flat_lons.push((ix as f64 * 45.0 + 7.5).to_radians());
            }
        }
        let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            SourceRowGrid::from(&grid),
            &src_lats,
            &flat_lats,
            &flat_lons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Off,
            PolarMode::Legacy,
        )
        .unwrap();
        let csr = plan.to_csr().unwrap();
        assert!(csr.weights.iter().any(|&w| w < 0.0));

        // 1. All-true src_mask must preserve constant fields to machine precision
        let const_src = vec![100.0_f64; csr.n_src];
        let all_valid = vec![true; csr.n_src];
        let out_masked = apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &const_src,
            1,
            Some(&all_valid),
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        let max_err = out_masked
            .iter()
            .map(|&v| (v - 100.0).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1.0e-12,
            "constant field corrupted with src_mask: max_err={max_err}"
        );

        // 2. NaN at a negative-weight column must return NaN under MissingIfAny (with and without mask)
        let (neg_row, neg_col) = (0..csr.n_tgt)
            .find_map(|r| {
                let s = csr.row_ptr[r] as usize;
                let e = csr.row_ptr[r + 1] as usize;
                (s..e).find_map(|p| (csr.weights[p] < 0.0).then_some((r, csr.col_idx[p] as usize)))
            })
            .expect("expected at least one negative weight in Quadratic12 CSR");
        let mut src_nan = const_src.clone();
        src_nan[neg_col] = f64::NAN;
        let out_nan_unmasked = apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &src_nan,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert!(out_nan_unmasked[neg_row].is_nan());

        let out_nan_masked = apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &src_nan,
            1,
            Some(&all_valid),
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert!(out_nan_masked[neg_row].is_nan());
    }

    #[test]
    fn apply_csr_slabs_and_runtime_config_parity() {
        let _rw = crate::plan::RUNTIME_CONFIG_TEST_LOCK
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let prev = runtime_config::snapshot();
        struct Guard(runtime_config::RuntimeConfig);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = runtime_config::set_runtime_config(self.0);
            }
        }
        let _guard = Guard(prev);

        let n_src = 40_usize;
        let n_tgt = 32_usize;
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        let mut col_idx = Vec::with_capacity(n_tgt * 2);
        let mut weights = Vec::with_capacity(n_tgt * 2);
        row_ptr.push(0_u64);
        for t in 0..n_tgt {
            let c0 = (t % n_src) as u32;
            let c1 = ((t + 3) % n_src) as u32;
            if c0 < c1 {
                col_idx.push(c0);
                col_idx.push(c1);
                weights.push(0.4);
                weights.push(0.6);
            } else {
                col_idx.push(c1);
                col_idx.push(c0);
                weights.push(0.6);
                weights.push(0.4);
            }
            row_ptr.push(col_idx.len() as u64);
        }

        let nfields = 11_usize;
        let vals: Vec<f64> = (0..nfields * n_src)
            .map(|i| ((i as f64) * 0.17).sin() + 1.0)
            .collect();
        let baseline = apply_csr_batch(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();

        let slabbed = apply_csr_slabs(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
            3,
        )
        .unwrap();
        assert_eq!(baseline, slabbed);

        let mut cfg = prev;
        cfg.horizontal_target_tile_size = 5;
        cfg.max_fields_per_chunk = 2;
        cfg.horizontal_cache_max_bytes = 512;
        runtime_config::set_runtime_config(cfg).unwrap();
        let bounded = apply_csr_batch(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert_eq!(baseline, bounded);
        assert!(apply_csr_slabs(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
            0,
        )
        .is_err());

        let mut into_buf = vec![0.0_f64; nfields * n_tgt];
        apply_csr_into_slice(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
            &mut into_buf,
        )
        .unwrap();
        assert_eq!(baseline, into_buf);

        let mut short_buf = vec![0.0_f64; nfields * n_tgt - 1];
        assert!(apply_csr_into_slice(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
            &mut short_buf,
        )
        .is_err());

        let empty_rp = [0_u64, 0, 0];
        let mut empty_out = vec![0.0_f32; 4];
        apply_csr_into_slice(
            &empty_rp,
            &[],
            &[],
            0,
            &[] as &[f32],
            2,
            None,
            MissingValueMode::MissingIfAny,
            &mut empty_out,
        )
        .unwrap();
        assert!(empty_out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn healpix_to_csr_emits_empty_rows_on_non_finite_targets() {
        for order in [HealpixOrder::Ring, HealpixOrder::Nested] {
            let hp = HealpixGridSpec::new(8, order).unwrap();
            let src: Vec<f64> = (0..hp.npoints).map(|i| 1.0 + i as f64).collect();
            let tlats = [0.2_f64, f64::NAN, 0.0, f64::INFINITY, -0.3];
            let tlons = [0.5_f64, f64::NAN, f64::NAN, 1.0, f64::NEG_INFINITY];

            for method in [
                crate::healpix::HealpixInterpMethod::Nearest,
                crate::healpix::HealpixInterpMethod::Bilinear,
            ] {
                let plan = HealpixPlan::build(hp, &tlats, &tlons, method).unwrap();
                let csr = plan.to_csr().unwrap();
                assert_eq!(csr.n_src, hp.npoints);
                assert_eq!(csr.n_tgt, tlats.len());
                assert!(csr.col_idx.iter().all(|&c| (c as usize) < hp.npoints));
                assert!(csr.weights.iter().all(|w| w.is_finite()));
                assert!(csr.row_ptr[1] > csr.row_ptr[0]);
                for r in 1..tlats.len() {
                    assert_eq!(csr.row_ptr[r], csr.row_ptr[r + 1]);
                }

                let direct = plan.apply_single(&src).unwrap();
                let from_csr = apply_csr_batch(
                    &csr.row_ptr,
                    &csr.col_idx,
                    &csr.weights,
                    hp.npoints,
                    &src,
                    1,
                    None,
                    MissingValueMode::MissingIfAll,
                )
                .unwrap();
                assert!((from_csr[0] - direct[0]).abs() <= 1.0e-12);
                assert!(from_csr[1..].iter().all(|v| v.is_nan()));
            }

            // Separable 2x2 grid with NaN latitude row & NaN longitude column
            let sep_lats = [0.1_f64, 0.1, f64::NAN, f64::NAN];
            let sep_lons = [0.2_f64, f64::NAN, 0.2, f64::NAN];
            let sep_plan = HealpixPlan::build(
                hp,
                &sep_lats,
                &sep_lons,
                crate::healpix::HealpixInterpMethod::Bilinear,
            )
            .unwrap();
            assert!(sep_plan.is_separable());
            let sep_csr = sep_plan.to_csr().unwrap();
            assert!(sep_csr.col_idx.iter().all(|&c| (c as usize) < hp.npoints));
            assert!(sep_csr.weights.iter().all(|w| w.is_finite()));
            assert!(sep_csr.row_ptr[1] > sep_csr.row_ptr[0]);
            for r in 1..4 {
                assert_eq!(sep_csr.row_ptr[r], sep_csr.row_ptr[r + 1]);
            }
            let sep_out = apply_csr_batch(
                &sep_csr.row_ptr,
                &sep_csr.col_idx,
                &sep_csr.weights,
                hp.npoints,
                &src,
                1,
                None,
                MissingValueMode::MissingIfAll,
            )
            .unwrap();
            assert!(sep_out[0].is_finite());
            assert!(sep_out[1..].iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn csr_weights_cleanup_snaps_singleton_prunes_and_validates() {
        let mut csr = CsrWeights {
            n_src: 4,
            n_tgt: 4,
            row_ptr: vec![0, 1, 3, 5, 5],
            col_idx: vec![0, 0, 1, 1, 2],
            weights: vec![1.0 + 5.0e-11, 1.0 - 5.0e-11, 5.0e-11, 1.5, -0.5],
        };
        csr.cleanup(1.0e-10).unwrap();
        assert_eq!(csr.row_ptr, vec![0, 1, 2, 4, 4]);
        assert_eq!(csr.col_idx, vec![0, 0, 1, 2]);
        assert_eq!(csr.weights[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(csr.weights[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(csr.weights[2], 1.5);
        assert_eq!(csr.weights[3], -0.5);

        // eps == 0.0 drops exact zeros only and never snaps non-exact singletons.
        let mut csr_zero = CsrWeights {
            n_src: 2,
            n_tgt: 2,
            row_ptr: vec![0, 2, 3],
            col_idx: vec![0, 1, 1],
            weights: vec![1.0e-15, 0.0, 1.0 + 1.0e-14],
        };
        csr_zero.cleanup(0.0).unwrap();
        assert_eq!(csr_zero.row_ptr, vec![0, 1, 2]);
        assert_eq!(csr_zero.col_idx, vec![0, 1]);
        assert_eq!(csr_zero.weights[0], 1.0e-15);
        assert_ne!(csr_zero.weights[1].to_bits(), 1.0_f64.to_bits());

        assert!(csr.cleanup(-1.0e-3).is_err());
        assert!(csr.cleanup(f64::NAN).is_err());
        let mut bad_csr = CsrWeights {
            n_src: 1,
            n_tgt: 2,
            row_ptr: vec![0, 0],
            col_idx: vec![],
            weights: vec![],
        };
        assert!(bad_csr.cleanup(1.0e-10).is_err());
    }

    #[test]
    fn csr_weights_cleanup_validates_bounds_and_compacts_in_place() {
        // Reject empty row_ptr, non-zero row_ptr[0], non-monotonic row_ptr, mismatched nnz,
        // and mismatched col_idx/weights lengths.
        let mut empty_rp = CsrWeights {
            n_src: 1,
            n_tgt: 0,
            row_ptr: vec![],
            col_idx: vec![],
            weights: vec![],
        };
        assert!(empty_rp.cleanup(1.0e-10).is_err());

        let mut nonzero_start = CsrWeights {
            n_src: 2,
            n_tgt: 1,
            row_ptr: vec![1, 1],
            col_idx: vec![0],
            weights: vec![1.0],
        };
        assert!(nonzero_start.cleanup(1.0e-10).is_err());

        let mut non_monotonic = CsrWeights {
            n_src: 2,
            n_tgt: 2,
            row_ptr: vec![0, 2, 1],
            col_idx: vec![0],
            weights: vec![1.0],
        };
        assert!(non_monotonic.cleanup(1.0e-10).is_err());

        let mut bad_end = CsrWeights {
            n_src: 2,
            n_tgt: 1,
            row_ptr: vec![0, 2],
            col_idx: vec![0],
            weights: vec![1.0],
        };
        assert!(bad_end.cleanup(1.0e-10).is_err());

        let mut len_mismatch = CsrWeights {
            n_src: 2,
            n_tgt: 1,
            row_ptr: vec![0, 1],
            col_idx: vec![0, 1],
            weights: vec![1.0],
        };
        assert!(len_mismatch.cleanup(1.0e-10).is_err());

        // Zero-target CSR succeeds cleanly.
        let mut zero_tgt = CsrWeights {
            n_src: 2,
            n_tgt: 0,
            row_ptr: vec![0],
            col_idx: vec![],
            weights: vec![],
        };
        zero_tgt.cleanup(1.0e-10).unwrap();
        assert_eq!(zero_tgt.row_ptr, vec![0]);

        // In-place compaction across empty rows, all-pruned rows, signed stencil, and singleton snap.
        let mut csr = CsrWeights {
            n_src: 5,
            n_tgt: 4,
            row_ptr: vec![0, 2, 2, 4, 6],
            col_idx: vec![0, 1, 2, 3, 1, 4],
            weights: vec![0.02, 0.03, 1.0 - 1.0e-6, 1.0e-6, 1.4, -0.4],
        };
        csr.cleanup(0.05).unwrap();
        assert_eq!(csr.row_ptr, vec![0, 0, 0, 1, 3]);
        assert_eq!(csr.col_idx, vec![2, 1, 4]);
        assert_eq!(csr.weights[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(csr.weights[1], 1.4);
        assert_eq!(csr.weights[2], -0.4);
    }

    #[test]
    fn csr_renormalization_guards_signed_weight_cancellation_and_preserves_valid_stencils() {
        // Row 0: negative remaining wsum (w=[1.2, 0.1, -0.3], col 0 missing -> rem wsum=-0.2)
        // Row 1: severely cancelled positive remaining wsum (w=[0.5, 1.0, -1.0+1e-12], col 0 missing -> rem wsum=1e-12, abs=2.0)
        // Row 2: severely cancelled at 1e-11 (w=[0.5, 1.0, -1.0+1e-11], col 0 missing -> rem wsum=1e-11 <= 1e-11 * ~2.0)
        // Row 3: all-zero remaining weights (w=[1.0, 0.0], col 0 missing -> rem wsum=0.0)
        // Row 4: valid slightly signed stencil with modest negative lobe (w=[0.4, 0.8, -0.2], col 0 missing -> rem wsum=0.6, abs=1.0)
        // Row 5: non-negative stencil (w=[0.4, 0.6], col 0 missing -> rem wsum=0.6 == abs)
        // Row 6: signed stencil with zero missing entries stays on exact fast path
        let row_ptr = vec![0_u64, 3, 6, 9, 11, 14, 16, 19];
        let col_idx = vec![
            0_u32, 1, 2, // row 0
            0, 1, 2, // row 1
            0, 1, 2, // row 2
            0, 1, // row 3
            0, 1, 2, // row 4
            0, 1, // row 5
            1, 2, 3, // row 6 (all valid)
        ];
        let weights = vec![
            1.2,
            0.1,
            -0.3, // row 0
            0.5,
            1.0,
            -1.0 + 1.0e-12, // row 1
            0.5,
            1.0,
            -1.0 + 1.0e-11, // row 2
            1.0,
            0.0, // row 3
            0.4,
            0.8,
            -0.2, // row 4
            0.4,
            0.6, // row 5
            0.8,
            0.4,
            -0.2, // row 6
        ];
        let n_src = 4_usize;

        // Unmasked NaN path (col 0 is NaN)
        let vals_nan = vec![f64::NAN, 10.0, 20.0, 15.0];
        let out_nan = apply_csr_batch(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals_nan,
            1,
            None,
            MissingValueMode::Renormalize,
        )
        .unwrap();

        // Masked path (col 0 masked out, values finite)
        let vals_fin = vec![12.0, 10.0, 20.0, 15.0];
        let mask = vec![false, true, true, true];
        let out_mask = apply_csr_batch(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &vals_fin,
            1,
            Some(&mask),
            MissingValueMode::Renormalize,
        )
        .unwrap();

        for (label, out) in [("nan", &out_nan), ("mask", &out_mask)] {
            assert!(out[0].is_nan(), "{label}: negative wsum must be NaN");
            assert!(out[1].is_nan(), "{label}: 1e-12 cancelled wsum must be NaN");
            assert!(out[2].is_nan(), "{label}: 1e-11 cancelled wsum must be NaN");
            assert!(out[3].is_nan(), "{label}: zero wsum must be NaN");
            let expected_signed = (0.8 * 10.0 - 0.2 * 20.0) / 0.6;
            assert!(
                (out[4] - expected_signed).abs() < 1.0e-12,
                "{label}: well-conditioned signed stencil got {} expected {}",
                out[4],
                expected_signed
            );
            assert!(
                (out[5] - 10.0).abs() < 1.0e-12,
                "{label}: non-negative stencil got {}",
                out[5]
            );
            let expected_full = 0.8 * 10.0 + 0.4 * 20.0 - 0.2 * 15.0;
            assert!(
                (out[6] - expected_full).abs() < 1.0e-12,
                "{label}: unmasked full signed row got {}",
                out[6]
            );
        }

        // Real O8 -> O16 Quadratic12 CSR row where masking all positive entries leaves negative wsum
        let src_grid = GaussianGridSpec::octahedral(8).unwrap();
        let src_lats = synth_lats_rad(8);
        let tgt_grid = GaussianGridSpec::octahedral(16).unwrap();
        let tgt_lats_row = synth_lats_rad(16);
        let mut flat_lats = Vec::with_capacity(tgt_grid.npoints);
        let mut flat_lons = Vec::with_capacity(tgt_grid.npoints);
        for (j, &nlon) in tgt_grid.nloen.iter().enumerate() {
            for i in 0..nlon {
                flat_lats.push(tgt_lats_row[j]);
                flat_lons.push(2.0 * std::f64::consts::PI * (i as f64) / (nlon as f64));
            }
        }
        let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            SourceRowGrid::from(&src_grid),
            &src_lats,
            &flat_lats,
            &flat_lons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Off,
            PolarMode::Legacy,
        )
        .unwrap();
        let q12_csr = plan.to_csr().unwrap();
        let target_row = (0..q12_csr.n_tgt)
            .find(|&r| {
                let s = q12_csr.row_ptr[r] as usize;
                let e = q12_csr.row_ptr[r + 1] as usize;
                q12_csr.weights[s..e].iter().any(|&w| w < 0.0)
                    && q12_csr.weights[s..e].iter().any(|&w| w > 0.0)
            })
            .expect("expected signed Quadratic12 row");
        let s = q12_csr.row_ptr[target_row] as usize;
        let e = q12_csr.row_ptr[target_row + 1] as usize;
        let mut q12_vals: Vec<f64> = (0..q12_csr.n_src).map(|i| 10.0 + (i % 11) as f64).collect();
        for p in s..e {
            if q12_csr.weights[p] > 0.0 {
                q12_vals[q12_csr.col_idx[p] as usize] = f64::NAN;
            }
        }
        let q12_out = apply_csr_batch(
            &q12_csr.row_ptr,
            &q12_csr.col_idx,
            &q12_csr.weights,
            q12_csr.n_src,
            &q12_vals,
            1,
            None,
            MissingValueMode::Renormalize,
        )
        .unwrap();
        assert!(
            q12_out[target_row].is_nan(),
            "Quadratic12 row with negative remaining wsum must return NaN, got {}",
            q12_out[target_row]
        );
    }
}

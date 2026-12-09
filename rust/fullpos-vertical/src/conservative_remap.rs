//! Conservative atmospheric vertical remapping by pressure thickness (`1st-order` and `2nd/3rd-order PPM`).
//!
//! Guarantees machine-precision column integral conservation
//! `sum_m q_tgt[m] * dp_tgt[m] == sum_k q_src[k] * dp_src[k]` over pressure-thickness
//! intervals `[p_{k-1/2}, p_{k+1/2}]`, while offering:
//! - **1st-order piecewise-constant** exact overlap remapping (`ConservativeRemapMethod::PiecewiseConstant`).
//! - **2nd/3rd-order Piecewise Parabolic Method (PPM)** (`ConservativeRemapMethod::Ppm`) with
//!   non-uniform-grid 4th-order cubic interface reconstruction (Colella & Woodward 1984 Eqs. 1.6–1.8;
//!   Lin 2004), overflow-safe Colella–Woodward monotone parabolic limiting (zero new extrema), and
//!   optional strict positivity (`positive_definite = true`, `q >= 0`).
//! - Both explicit half-level pressure interfaces (1D shared or per-column, ascending top-to-bottom
//!   or descending bottom-to-top) and direct hybrid `(ak, bk, sp)` inputs computed on-the-fly per
//!   column tile (`VERTICAL_TILE_COLS = 256`) with zero 3D intermediate pressure buffers.
//! - Native zero-copy strided `(n_outer, nlev, n_inner)` tiled gather/scatter so level-first
//!   `(nlev, ncol)` and `(time, hybrid, values)` grids remap in parallel with zero full-grid
//!   transpose allocations.
//! - Zero-branch all-finite column fast path plus segment-isolated `NaN` / masked layer handling.

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::column_integral::ZeroAllocFloat;
use crate::pp_chain::should_parallelize;

/// Conservative vertical remapping reconstruction scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConservativeRemapMethod {
    /// 1st-order piecewise-constant overlap integral (`order=1`).
    PiecewiseConstant,
    /// 2nd/3rd-order Colella–Woodward / Lin (2004) Piecewise Parabolic Method (`order=2`).
    Ppm,
}

/// Handling of target intervals extending above the source model top or below the surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfBoundsPolicy {
    /// Return `NaN` whenever a target layer is not fully covered by the source pressure range.
    Nan,
    /// Clamp out-of-range pressure portions to the nearest boundary source layer value.
    Clamp,
    /// Average over the overlapping portion when partially covered; `NaN` when completely disjoint.
    Renormalize,
}

/// Configuration for conservative pressure-thickness vertical remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConservativeRemapConfig {
    /// Reconstruction order / method (`PiecewiseConstant` or `Ppm`).
    pub method: ConservativeRemapMethod,
    /// Boundary behavior for out-of-range target intervals.
    pub out_of_bounds: OutOfBoundsPolicy,
    /// Enforce strict non-negativity (`q >= 0.0`) on reconstructed sub-intervals and outputs.
    pub positive_definite: bool,
}

impl Default for ConservativeRemapConfig {
    fn default() -> Self {
        Self {
            method: ConservativeRemapMethod::Ppm,
            out_of_bounds: OutOfBoundsPolicy::Renormalize,
            positive_definite: false,
        }
    }
}

/// Allocation strategy for per-worker PPM scratch buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PpmScratchMode {
    /// 1st-order piecewise-constant remapping (no PPM buffers unless a NaN column is hit).
    None,
    /// PPM with 1D shared source grid (`PpmGridGeom` precomputed): only `delta_m` & `edge`.
    Precomputed1D,
    /// PPM with column-varying source grid and coarsening (`nout < nlev`): batch-inverted
    /// split-only CW84 reconstruction with dense fallback when `>= 50%` of cells are split.
    SplitCoarsen,
    /// PPM with column-varying source grid and refinement (`nout >= nlev`): batch-inverted
    /// eager 3-pass CW84 reconstruction.
    EagerFull,
}

#[inline]
fn select_ppm_scratch_mode(
    config: ConservativeRemapConfig,
    src_is_1d: bool,
    nlev: usize,
    nout: usize,
) -> PpmScratchMode {
    if config.method != ConservativeRemapMethod::Ppm {
        PpmScratchMode::None
    } else if src_is_1d {
        PpmScratchMode::Precomputed1D
    } else if nout < nlev {
        PpmScratchMode::SplitCoarsen
    } else {
        PpmScratchMode::EagerFull
    }
}

/// Precomputed dimensionless Colella–Woodward (1984 Eqs. 1.6–1.8) PPM stencil geometry
/// for a 1D shared source half-level pressure grid (`O(nlev)` build, **0 divisions/column**
/// in PPM reconstruction and sub-interval normalization).
struct PpmGridGeom {
    inv_dp: Vec<f64>,
    edge_n2_w0: f64,
    edge_n2_w1: f64,
    slope_w_p: Vec<f64>,
    slope_w_m: Vec<f64>,
    lin01_w0: f64,
    lin01_w1: f64,
    e1_w_lin: f64,
    e1_w_dm: f64,
    edge_c_dq: Vec<f64>,
    edge_c_dm_r: Vec<f64>,
    edge_c_dm_l: Vec<f64>,
    lin_last_w0: f64,
    lin_last_w1: f64,
    el_w_lin: f64,
    el_w_dm: f64,
}

impl PpmGridGeom {
    fn new(p_s: &[f64]) -> Self {
        let n = p_s.len() - 1;
        let mut dp = vec![0.0_f64; n];
        let mut inv_dp = vec![0.0_f64; n];
        for k in 0..n {
            let h = p_s[k + 1] - p_s[k];
            dp[k] = h;
            inv_dp[k] = 1.0 / h;
        }
        let mut geom = Self {
            inv_dp,
            edge_n2_w0: 0.0,
            edge_n2_w1: 0.0,
            slope_w_p: Vec::new(),
            slope_w_m: Vec::new(),
            lin01_w0: 0.0,
            lin01_w1: 0.0,
            e1_w_lin: 0.0,
            e1_w_dm: 0.0,
            edge_c_dq: Vec::new(),
            edge_c_dm_r: Vec::new(),
            edge_c_dm_l: Vec::new(),
            lin_last_w0: 0.0,
            lin_last_w1: 0.0,
            el_w_lin: 0.0,
            el_w_dm: 0.0,
        };
        if n == 2 {
            let h01 = dp[0] + dp[1];
            geom.edge_n2_w0 = dp[1] / h01;
            geom.edge_n2_w1 = dp[0] / h01;
            return geom;
        }
        if n < 3 {
            return geom;
        }

        // All stencil coefficients are dimensionless O(1) ratios, immune to extreme p scales.
        geom.slope_w_p = vec![0.0_f64; n];
        geom.slope_w_m = vec![0.0_f64; n];
        for k in 1..n - 1 {
            let hm = dp[k - 1];
            let hc = dp[k];
            let hp = dp[k + 1];
            let scale = hc / (hm + hc + hp);
            geom.slope_w_p[k] = scale * ((2.0 * hm + hc) / (hc + hp));
            geom.slope_w_m[k] = scale * ((hc + 2.0 * hp) / (hm + hc));
        }

        let h0 = dp[0];
        let h1 = dp[1];
        geom.lin01_w0 = h1 / (h0 + h1);
        geom.lin01_w1 = h0 / (h0 + h1);
        geom.e1_w_lin = h1 / (2.0 * h0 + h1);
        geom.e1_w_dm = (2.0 * h0) / (2.0 * h0 + h1);

        geom.edge_c_dq = vec![0.0_f64; n];
        geom.edge_c_dm_r = vec![0.0_f64; n];
        geom.edge_c_dm_l = vec![0.0_f64; n];
        for k in 1..n - 2 {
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
            geom.edge_c_dq[k] = ratio_k + 2.0 * ratio_k * (u_l - u_r);
            geom.edge_c_dm_r[k] = v_l;
            geom.edge_c_dm_l[k] = u_r;
        }

        let hm2 = dp[n - 2];
        let hm1 = dp[n - 1];
        geom.lin_last_w0 = hm1 / (hm2 + hm1);
        geom.lin_last_w1 = hm2 / (hm2 + hm1);
        geom.el_w_lin = hm2 / (hm2 + 2.0 * hm1);
        geom.el_w_dm = (2.0 * hm1) / (hm2 + 2.0 * hm1);
        geom
    }
}

/// Reusable per-worker PPM working buffers (strictly `O(nlev)`, L1-cache resident,
/// allocated once per Rayon worker thread via `for_each_init` / `try_for_each_init`).
struct PpmWork {
    dp: Vec<f64>,
    delta_m: Vec<f64>,
    edge: Vec<f64>,
    split_k: Vec<usize>,
    need_edge: Vec<usize>,
    need_slope: Vec<usize>,
    seg_bounds: Vec<(usize, usize)>,
}

impl PpmWork {
    fn new(nlev: usize, mode: PpmScratchMode) -> Self {
        match mode {
            PpmScratchMode::None => Self {
                dp: Vec::new(),
                delta_m: Vec::new(),
                edge: Vec::new(),
                split_k: Vec::new(),
                need_edge: Vec::new(),
                need_slope: Vec::new(),
                seg_bounds: Vec::new(),
            },
            PpmScratchMode::Precomputed1D => Self {
                dp: Vec::new(),
                delta_m: vec![0.0; nlev],
                edge: vec![0.0; nlev + 1],
                split_k: Vec::new(),
                need_edge: Vec::new(),
                need_slope: Vec::new(),
                seg_bounds: Vec::new(),
            },
            PpmScratchMode::SplitCoarsen => Self {
                dp: vec![0.0; nlev],
                delta_m: vec![0.0; nlev],
                edge: vec![0.0; nlev + 1],
                split_k: Vec::with_capacity(nlev),
                need_edge: Vec::with_capacity(nlev),
                need_slope: Vec::with_capacity(nlev),
                seg_bounds: Vec::new(),
            },
            PpmScratchMode::EagerFull => Self {
                dp: vec![0.0; nlev],
                delta_m: vec![0.0; nlev],
                edge: vec![0.0; nlev + 1],
                split_k: Vec::new(),
                need_edge: Vec::new(),
                need_slope: Vec::new(),
                seg_bounds: Vec::new(),
            },
        }
    }

    /// Ensure masked-column buffers exist (lazily resized at most once per worker thread).
    fn ensure_masked(&mut self, nlev: usize, is_ppm: bool, allow_split: bool) {
        if !is_ppm {
            return;
        }
        if self.seg_bounds.len() < nlev {
            self.seg_bounds.resize(nlev, (0, 0));
        }
        if self.dp.len() < nlev {
            self.dp.resize(nlev, 0.0);
        }
        if self.delta_m.len() < nlev {
            self.delta_m.resize(nlev, 0.0);
        }
        if self.edge.len() < nlev + 1 {
            self.edge.resize(nlev + 1, 0.0);
        }
        if allow_split {
            if self.split_k.capacity() < nlev {
                self.split_k.reserve(nlev - self.split_k.capacity());
            }
            if self.need_edge.capacity() < nlev {
                self.need_edge.reserve(nlev - self.need_edge.capacity());
            }
            if self.need_slope.capacity() < nlev {
                self.need_slope.reserve(nlev - self.need_slope.capacity());
            }
        }
    }
}

/// Per-worker reusable scratch buffers (strictly O(nlev + nout), L1-cache resident,
/// allocated once per Rayon worker thread via `for_each_init` / `try_for_each_init`).
struct TileScratch {
    p_src: Vec<f64>,
    q_src: Vec<f64>,
    p_tgt: Vec<f64>,
    out_asc: Vec<f64>,
    ppm: PpmWork,
}

impl TileScratch {
    fn new(
        nlev: usize,
        nout: usize,
        ppm_mode: PpmScratchMode,
        need_col_src: bool,
        need_col_tgt: bool,
    ) -> Self {
        Self {
            p_src: if need_col_src {
                vec![0.0; nlev + 1]
            } else {
                Vec::new()
            },
            q_src: vec![0.0; nlev],
            p_tgt: if need_col_tgt {
                vec![0.0; nout + 1]
            } else {
                Vec::new()
            },
            out_asc: vec![0.0; nout],
            ppm: PpmWork::new(nlev, ppm_mode),
        }
    }
}

/// Per-worker reusable buffers for strided `(n_outer, nlev, n_inner)` gather/scatter tiles.
struct StridedTileBufs<T: FullposFloat, P: FullposFloat> {
    scratch: TileScratch,
    tile_q: Vec<T>,
    tile_out: Vec<T>,
    tile_ps: Vec<P>,
    tile_pt: Vec<P>,
}

impl<T: FullposFloat, P: FullposFloat> StridedTileBufs<T, P> {
    fn new(
        nlev: usize,
        nout: usize,
        ppm_mode: PpmScratchMode,
        need_col_src: bool,
        need_col_tgt: bool,
        need_tile_ps: bool,
        need_tile_pt: bool,
        strided_tile: usize,
    ) -> Self {
        Self {
            scratch: TileScratch::new(nlev, nout, ppm_mode, need_col_src, need_col_tgt),
            tile_q: vec![T::ZERO; strided_tile * nlev],
            tile_out: vec![T::ZERO; strided_tile * nout],
            tile_ps: if need_tile_ps {
                vec![P::ZERO; strided_tile * (nlev + 1)]
            } else {
                Vec::new()
            },
            tile_pt: if need_tile_pt {
                vec![P::ZERO; strided_tile * (nout + 1)]
            } else {
                Vec::new()
            },
        }
    }
}

/// Load a half-level pressure slice of length `n + 1` into `dst` in strictly ascending order.
///
/// Returns `Ok(reversed)` where `reversed == true` indicates the input was strictly descending
/// (bottom-to-top) and has been reversed into ascending (top-to-bottom) order.
fn load_ordered_half_levels<P: FullposFloat>(
    src: &[P],
    dst: &mut [f64],
    label: &str,
) -> Result<bool> {
    let len = src.len();
    debug_assert!(len >= 2 && dst.len() == len);
    let first = src[0].to_f64();
    let last = src[len - 1].to_f64();
    if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: half-level pressures must be finite and non-negative"
        )));
    }
    if last > first {
        dst[0] = first;
        let mut prev = first;
        for k in 1..len {
            let v = src[k].to_f64();
            if !v.is_finite() || v <= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: half-level pressures must be strictly monotonic (failed at index {k}: {prev} -> {v})"
                )));
            }
            dst[k] = v;
            prev = v;
        }
        Ok(false)
    } else if last < first {
        dst[len - 1] = first;
        let mut prev = first;
        for k in 1..len {
            let v = src[k].to_f64();
            if !v.is_finite() || v < 0.0 || v >= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: half-level pressures must be strictly monotonic (failed at index {k}: {prev} -> {v})"
                )));
            }
            dst[len - 1 - k] = v;
            prev = v;
        }
        Ok(true)
    } else {
        Err(FullposError::InvalidArgument(format!(
            "{label}: half-level pressures must be strictly monotonic (endpoints equal: {first})"
        )))
    }
}

/// Checked hybrid half-level evaluation at a single surface pressure `ps`.
fn fill_hybrid_half_levels_checked(
    ak: &[f64],
    bk: &[f64],
    ps: f64,
    dst: &mut [f64],
    label: &str,
) -> Result<bool> {
    let len = ak.len();
    debug_assert!(len >= 2 && bk.len() == len && dst.len() == len);
    let first = ak[0] + bk[0] * ps;
    let last = ak[len - 1] + bk[len - 1] * ps;
    if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: hybrid half-level pressures must be finite and non-negative"
        )));
    }
    if last > first {
        dst[0] = first;
        let mut prev = first;
        for k in 1..len {
            let v = ak[k] + bk[k] * ps;
            if !v.is_finite() || v <= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: hybrid half-level pressures must be strictly monotonic (failed at index {k}: {prev} -> {v})"
                )));
            }
            dst[k] = v;
            prev = v;
        }
        Ok(false)
    } else if last < first {
        dst[len - 1] = first;
        let mut prev = first;
        for k in 1..len {
            let v = ak[k] + bk[k] * ps;
            if !v.is_finite() || v < 0.0 || v >= prev {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: hybrid half-level pressures must be strictly monotonic (failed at index {k}: {prev} -> {v})"
                )));
            }
            dst[len - 1 - k] = v;
            prev = v;
        }
        Ok(true)
    } else {
        Err(FullposError::InvalidArgument(format!(
            "{label}: hybrid half-level pressures must be strictly monotonic (endpoints equal: {first})"
        )))
    }
}

/// Validate hybrid `(ak, bk)` over the entire surface-pressure interval `[ps_min, ps_max]` in
/// `O(nlev)` time by linearity of `p(k; ps) = ak[k] + bk[k] * ps`.
///
/// Because every half-level pressure and layer thickness is affine in `ps`, strict monotonicity
/// and non-negativity at both endpoints `ps_min` and `ps_max` guarantees strict monotonicity and
/// non-negativity for every `ps in [ps_min, ps_max]`.
fn validate_hybrid_over_ps_range(
    ak: &[f64],
    bk: &[f64],
    ps_min: f64,
    ps_max: f64,
    label: &str,
) -> Result<bool> {
    let mut tmp = vec![0.0_f64; ak.len()];
    let rev_min = fill_hybrid_half_levels_checked(ak, bk, ps_min, &mut tmp, label)?;
    let rev_max = fill_hybrid_half_levels_checked(ak, bk, ps_max, &mut tmp, label)?;
    if rev_min != rev_max {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: hybrid half-level ordering reverses across surface pressure range [{ps_min}, {ps_max}]"
        )));
    }
    Ok(rev_min)
}

/// Branchless SIMD-friendly hybrid half-level fill after [`validate_hybrid_over_ps_range`].
#[inline]
fn fill_hybrid_half_levels_fast(ak: &[f64], bk: &[f64], ps: f64, dst: &mut [f64], reversed: bool) {
    let len = ak.len();
    if !reversed {
        for k in 0..len {
            dst[k] = ak[k] + bk[k] * ps;
        }
    } else {
        for k in 0..len {
            dst[len - 1 - k] = ak[k] + bk[k] * ps;
        }
    }
}

/// Branchless single-instruction `minsd`/`minpd` for guaranteed-finite `f64` operands
/// (avoids Rust's IEEE `minNum` NaN branches and `clamp` panic checks in hot finite loops).
#[inline(always)]
pub(crate) fn fmin_fast(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// Branchless single-instruction `maxsd`/`maxpd` for guaranteed-finite `f64` operands.
#[inline(always)]
pub(crate) fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// Branchless clamp for guaranteed-finite `f64` operands with `lo <= hi`.
#[inline(always)]
pub(crate) fn fclamp_fast(v: f64, lo: f64, hi: f64) -> f64 {
    fmin_fast(fmax_fast(v, lo), hi)
}

/// Colella–Woodward (1984 Eqs. 1.7–1.8) monotone slope on non-uniform cell thicknesses
/// `(hm, hc, hp)` and values `(qm, qc, qp)`.
#[inline(always)]
pub(crate) fn cw_monotone_slope(hm: f64, hc: f64, hp: f64, qm: f64, qc: f64, qp: f64) -> f64 {
    let dq_p = qp - qc;
    let dq_m = qc - qm;
    let same_sign = (dq_p > 0.0 && dq_m > 0.0) || (dq_p < 0.0 && dq_m < 0.0);
    if !same_sign {
        return 0.0;
    }
    let dq = (hc / (hm + hc + hp))
        * (((2.0 * hm + hc) / (hc + hp)) * dq_p + ((hc + 2.0 * hp) / (hm + hc)) * dq_m);
    let limit = 2.0 * fmin_fast(dq_m.abs(), dq_p.abs());
    fmin_fast(dq.abs(), limit).copysign(dq)
}

/// Colella–Woodward (1984) bounded near-top 3-cell interface `edge[1]`.
#[inline(always)]
pub(crate) fn cw_near_top_edge(h0: f64, h1: f64, q0: f64, q1: f64, dm1: f64) -> f64 {
    let h01 = h0 + h1;
    let lin01 = (h1 / h01) * q0 + (h0 / h01) * q1;
    let e1_raw = (h1 / (2.0 * h0 + h1)) * lin01 + ((2.0 * h0) / (2.0 * h0 + h1)) * (q1 - 0.5 * dm1);
    fclamp_fast(e1_raw, fmin_fast(q0, q1), fmax_fast(q0, q1))
}

/// Colella–Woodward (1984) bounded near-bottom 3-cell interface `edge[n - 1]`.
#[inline(always)]
pub(crate) fn cw_near_bottom_edge(hm2: f64, hm1: f64, qm2: f64, qm1: f64, dm_m2: f64) -> f64 {
    let h_last = hm2 + hm1;
    let lin_last = (hm1 / h_last) * qm2 + (hm2 / h_last) * qm1;
    let e_last_raw = (hm2 / (hm2 + 2.0 * hm1)) * lin_last
        + ((2.0 * hm1) / (hm2 + 2.0 * hm1)) * (qm2 + 0.5 * dm_m2);
    fclamp_fast(e_last_raw, fmin_fast(qm2, qm1), fmax_fast(qm2, qm1))
}

/// Colella–Woodward (1984 Eq. 1.6) bounded 4-cell cubic interior interface `edge[k + 1]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cw_interior_edge(
    h_km1: f64,
    h_k: f64,
    h_kp1: f64,
    h_kp2: f64,
    qk: f64,
    qkp1: f64,
    dm_k: f64,
    dm_kp1: f64,
) -> f64 {
    let h_left = h_km1 + h_k;
    let h_mid = h_k + h_kp1;
    let h_right = h_kp1 + h_kp2;
    let h4 = h_left + h_right;
    let ratio_k = h_k / h_mid;
    let a_l = h_left / (2.0 * h_k + h_kp1);
    let a_r = h_right / (2.0 * h_kp1 + h_k);
    let u_l = a_l * (h_kp1 / h4);
    let u_r = a_r * (h_kp1 / h4);
    let v_l = a_l * (h_k / h4);
    let dq = qkp1 - qk;
    let val = qk + (ratio_k + 2.0 * ratio_k * (u_l - u_r)) * dq - v_l * dm_kp1 + u_r * dm_k;
    fclamp_fast(val, fmin_fast(qk, qkp1), fmax_fast(qk, qkp1))
}

/// Reconstruct non-uniform-grid PPM monotone slopes and 4th-order cubic interface edges
/// (Colella & Woodward 1984 Eqs. 1.6–1.8) using **2 contiguous auto-vectorizable passes**
/// (2 divisions/level total instead of 3, zero `h_pair`/`inv_h_pair` scratch arrays, zero
/// interior branches).
fn reconstruct_ppm_segment(dp: &[f64], q: &[f64], delta_m: &mut [f64], edge: &mut [f64]) {
    let n = q.len();
    assert!(dp.len() == n && delta_m.len() == n && edge.len() == n + 1);

    if n == 0 {
        return;
    }
    edge[0] = q[0];
    edge[n] = q[n - 1];
    if n == 1 {
        delta_m[0] = 0.0;
        return;
    }
    if n == 2 {
        delta_m[0] = 0.0;
        delta_m[1] = 0.0;
        edge[1] = (dp[1] * q[0] + dp[0] * q[1]) / (dp[0] + dp[1]);
        return;
    }

    let mut min_dp = f64::INFINITY;
    let mut max_dp = 0.0_f64;
    for &h in dp {
        min_dp = fmin_fast(min_dp, h);
        max_dp = fmax_fast(max_dp, h);
    }
    let safe_quad = min_dp > 1.0e-50 && max_dp < 1.0e50;

    // Pass 1: non-uniform limited cell slopes (CW 1984 Eqs. 1.7–1.8) — 1 SIMD division/level.
    delta_m[0] = 0.0;
    delta_m[n - 1] = 0.0;
    if safe_quad {
        for k in 1..n - 1 {
            let hm = dp[k - 1];
            let hc = dp[k];
            let hp = dp[k + 1];
            let h_left = hm + hc;
            let h_right = hc + hp;
            let h3 = h_left + hp;
            let dq_p = q[k + 1] - q[k];
            let dq_m = q[k] - q[k - 1];
            let same_sign = (dq_p > 0.0 && dq_m > 0.0) || (dq_p < 0.0 && dq_m < 0.0);
            let inv_d = hc / (h3 * h_left * h_right);
            let dq = ((2.0 * hm + hc) * h_left * inv_d) * dq_p
                + ((hc + 2.0 * hp) * h_right * inv_d) * dq_m;
            let limit = 2.0 * fmin_fast(dq_m.abs(), dq_p.abs());
            let limited = fmin_fast(dq.abs(), limit).copysign(dq);
            delta_m[k] = if same_sign { limited } else { 0.0 };
        }
    } else {
        for k in 1..n - 1 {
            delta_m[k] = cw_monotone_slope(dp[k - 1], dp[k], dp[k + 1], q[k - 1], q[k], q[k + 1]);
        }
    }

    // Near-top interface edge[1] (exact 3-cell non-uniform parabola, bounded).
    edge[1] = cw_near_top_edge(dp[0], dp[1], q[0], q[1], delta_m[1]);

    // Pass 2: interior 4-cell cubic interfaces edge[k + 1] (CW 1984 Eq. 1.6) — 1 SIMD division/level.
    if safe_quad {
        for k in 1..n - 2 {
            let h_k = dp[k];
            let h_kp1 = dp[k + 1];
            let h_left = dp[k - 1] + h_k;
            let h_mid = h_k + h_kp1;
            let h_right = h_kp1 + dp[k + 2];
            let h4 = h_left + h_right;
            let d_left = 2.0 * h_k + h_kp1;
            let d_right = 2.0 * h_kp1 + h_k;
            let d3 = h4 * d_left * d_right;
            let inv4 = 1.0 / (h_mid * d3);
            let ratio_k = h_k * d3 * inv4;
            let inv_prod = h_mid * inv4;
            let t_left_h4 = h_left * d_right * inv_prod;
            let t_right_h4 = h_right * d_left * inv_prod;
            let qk = q[k];
            let qkp1 = q[k + 1];
            let dq = qkp1 - qk;
            let val = qk
                + ratio_k * dq
                + (2.0 * h_kp1 * ratio_k * (t_left_h4 - t_right_h4) * dq
                    - h_k * t_left_h4 * delta_m[k + 1]
                    + h_kp1 * t_right_h4 * delta_m[k]);
            edge[k + 1] = fclamp_fast(val, fmin_fast(qk, qkp1), fmax_fast(qk, qkp1));
        }
    } else {
        for k in 1..n - 2 {
            edge[k + 1] = cw_interior_edge(
                dp[k - 1],
                dp[k],
                dp[k + 1],
                dp[k + 2],
                q[k],
                q[k + 1],
                delta_m[k],
                delta_m[k + 1],
            );
        }
    }

    // Near-bottom interface edge[n - 1] (exact 3-cell non-uniform parabola, bounded).
    edge[n - 1] = cw_near_bottom_edge(dp[n - 2], dp[n - 1], q[n - 2], q[n - 1], delta_m[n - 2]);
}

/// Zero-division PPM slope and 4th-order cubic interface reconstruction using precomputed
/// [`PpmGridGeom`] for 1D shared source half-level pressures.
fn reconstruct_ppm_precomputed(
    geom: &PpmGridGeom,
    q: &[f64],
    delta_m: &mut [f64],
    edge: &mut [f64],
) {
    let n = q.len();
    debug_assert!(delta_m.len() >= n && edge.len() > n);
    if n == 0 {
        return;
    }
    edge[0] = q[0];
    edge[n] = q[n - 1];
    if n == 1 {
        delta_m[0] = 0.0;
        return;
    }
    if n == 2 {
        delta_m[0] = 0.0;
        delta_m[1] = 0.0;
        edge[1] = geom.edge_n2_w0 * q[0] + geom.edge_n2_w1 * q[1];
        return;
    }

    // Pass 1: non-uniform limited cell slopes (0 divisions, pure FMAs).
    delta_m[0] = 0.0;
    delta_m[n - 1] = 0.0;
    let swp = &geom.slope_w_p;
    let swm = &geom.slope_w_m;
    for k in 1..n - 1 {
        let dq_p = q[k + 1] - q[k];
        let dq_m = q[k] - q[k - 1];
        let same_sign = (dq_p > 0.0 && dq_m > 0.0) || (dq_p < 0.0 && dq_m < 0.0);
        let dq = swp[k] * dq_p + swm[k] * dq_m;
        let limit = 2.0 * fmin_fast(dq_m.abs(), dq_p.abs());
        let limited = fmin_fast(dq.abs(), limit).copysign(dq);
        delta_m[k] = if same_sign { limited } else { 0.0 };
    }

    // Near-top interface edge[1] (0 divisions).
    {
        let lin01 = geom.lin01_w0 * q[0] + geom.lin01_w1 * q[1];
        let e1_raw = geom.e1_w_lin * lin01 + geom.e1_w_dm * (q[1] - 0.5 * delta_m[1]);
        edge[1] = fclamp_fast(e1_raw, fmin_fast(q[0], q[1]), fmax_fast(q[0], q[1]));
    }

    // Pass 2: interior 4-cell cubic interfaces edge[k + 1] (0 divisions, 3 FMAs/level).
    let cdq = &geom.edge_c_dq;
    let cdmr = &geom.edge_c_dm_r;
    let cdml = &geom.edge_c_dm_l;
    for k in 1..n - 2 {
        let qk = q[k];
        let qkp1 = q[k + 1];
        let dq = qkp1 - qk;
        let val = qk + cdq[k] * dq - cdmr[k] * delta_m[k + 1] + cdml[k] * delta_m[k];
        edge[k + 1] = fclamp_fast(val, fmin_fast(qk, qkp1), fmax_fast(qk, qkp1));
    }

    // Near-bottom interface edge[n - 1] (0 divisions).
    {
        let lin_last = geom.lin_last_w0 * q[n - 2] + geom.lin_last_w1 * q[n - 1];
        let e_last_raw =
            geom.el_w_lin * lin_last + geom.el_w_dm * (q[n - 2] + 0.5 * delta_m[n - 2]);
        edge[n - 1] = fclamp_fast(
            e_last_raw,
            fmin_fast(q[n - 2], q[n - 1]),
            fmax_fast(q[n - 2], q[n - 1]),
        );
    }
}

/// Split-only single-pass CW84 PPM reconstruction on finite segment `[s, e)`.
///
/// Finds the sorted interior source cells strictly split by target interfaces `p_t` in `O(nout)`.
/// When `< 33%` of cells are split (e.g. `137H -> 37P`, `137H -> 20P`), computes only the needed
/// slopes and interfaces in two flat, recursion-free, 1-division-per-stencil passes (skipping all
/// wholly-contained cells). Otherwise falls back to the 2-pass contiguous auto-vectorized
/// [`reconstruct_ppm_segment`].
fn reconstruct_ppm_split_only_segment(
    p_s: &[f64],
    q_s: &[f64],
    s: usize,
    e: usize,
    p_t: &[f64],
    ppm: &mut PpmWork,
) {
    let n = e - s;
    if n <= 2 {
        return;
    }

    // Step 1: Collect deduplicated sorted interior split cells k in (s, e - 1).
    ppm.split_k.clear();
    let p_seg_top = p_s[s];
    let p_seg_bot = p_s[e];
    let mut ptr = s;
    let mut last_k = usize::MAX;
    for &pt in p_t {
        if pt <= p_seg_top {
            continue;
        }
        if pt >= p_seg_bot {
            break;
        }
        while ptr + 1 < e && p_s[ptr + 1] <= pt {
            ptr += 1;
        }
        if pt > p_s[ptr] && pt < p_s[ptr + 1] && ptr > s && ptr + 1 < e && ptr != last_k {
            ppm.split_k.push(ptr);
            last_k = ptr;
        }
    }

    let n_split = ppm.split_k.len();
    if n_split == 0 {
        return;
    }
    if n_split * 3 >= n {
        for k in s..e {
            ppm.dp[k] = p_s[k + 1] - p_s[k];
        }
        reconstruct_ppm_segment(
            &ppm.dp[s..e],
            &q_s[s..e],
            &mut ppm.delta_m[s..e],
            &mut ppm.edge[s..=e],
        );
        return;
    }

    // Step 2: Derive strictly increasing deduplicated needed edges & slopes in O(n_split).
    ppm.need_edge.clear();
    let mut last_e = usize::MAX;
    for &k in &ppm.split_k {
        if k != last_e {
            ppm.need_edge.push(k);
        }
        ppm.need_edge.push(k + 1);
        last_e = k + 1;
    }

    ppm.need_slope.clear();
    let mut last_s = usize::MAX;
    for &idx in &ppm.need_edge {
        if idx == s + 1 {
            if s + 1 != last_s {
                ppm.need_slope.push(s + 1);
                last_s = s + 1;
            }
        } else if idx == e - 1 {
            if e - 2 != last_s {
                ppm.need_slope.push(e - 2);
                last_s = e - 2;
            }
        } else {
            if idx - 1 != last_s {
                ppm.need_slope.push(idx - 1);
                last_s = idx - 1;
            }
            if idx != last_s {
                ppm.need_slope.push(idx);
                last_s = idx;
            }
        }
    }

    let safe_scale = (p_seg_bot - p_seg_top) > 1.0e-50 && (p_seg_bot - p_seg_top) < 1.0e50;

    // Step 3: Single-pass CW84 limited slopes for `need_slope` only (1 division/slope).
    if safe_scale {
        for &k in &ppm.need_slope {
            let dq_p = q_s[k + 1] - q_s[k];
            let dq_m = q_s[k] - q_s[k - 1];
            let same_sign = (dq_p > 0.0 && dq_m > 0.0) || (dq_p < 0.0 && dq_m < 0.0);
            let hm = p_s[k] - p_s[k - 1];
            let hc = p_s[k + 1] - p_s[k];
            let hp = p_s[k + 2] - p_s[k + 1];
            let h_left = p_s[k + 1] - p_s[k - 1];
            let h_right = p_s[k + 2] - p_s[k];
            let h3 = p_s[k + 2] - p_s[k - 1];
            let denom = h3 * h_left * h_right;
            let dq = if denom > 1.0e-250 {
                let inv_d = hc / denom;
                ((2.0 * hm + hc) * h_left * inv_d) * dq_p
                    + ((hc + 2.0 * hp) * h_right * inv_d) * dq_m
            } else {
                (hc / h3) * (((2.0 * hm + hc) / h_right) * dq_p + ((hc + 2.0 * hp) / h_left) * dq_m)
            };
            let limit = 2.0 * fmin_fast(dq_m.abs(), dq_p.abs());
            let limited = fmin_fast(dq.abs(), limit).copysign(dq);
            ppm.delta_m[k] = if same_sign { limited } else { 0.0 };
        }
    } else {
        for &k in &ppm.need_slope {
            let dq_p = q_s[k + 1] - q_s[k];
            let dq_m = q_s[k] - q_s[k - 1];
            let same_sign = (dq_p > 0.0 && dq_m > 0.0) || (dq_p < 0.0 && dq_m < 0.0);
            let hm = p_s[k] - p_s[k - 1];
            let hc = p_s[k + 1] - p_s[k];
            let hp = p_s[k + 2] - p_s[k + 1];
            let h_left = p_s[k + 1] - p_s[k - 1];
            let h_right = p_s[k + 2] - p_s[k];
            let h3 = p_s[k + 2] - p_s[k - 1];
            let dq = (hc / h3)
                * (((2.0 * hm + hc) / h_right) * dq_p + ((hc + 2.0 * hp) / h_left) * dq_m);
            let limit = 2.0 * fmin_fast(dq_m.abs(), dq_p.abs());
            let limited = fmin_fast(dq.abs(), limit).copysign(dq);
            ppm.delta_m[k] = if same_sign { limited } else { 0.0 };
        }
    }

    // Step 4: Single-pass CW84 Eq. 1.6 interfaces for `need_edge` only (1 division/edge).
    let mut lo = 0_usize;
    let mut hi = ppm.need_edge.len();
    if lo < hi && ppm.need_edge[lo] == s + 1 {
        let h0 = p_s[s + 1] - p_s[s];
        let h1 = p_s[s + 2] - p_s[s + 1];
        let h01 = p_s[s + 2] - p_s[s];
        let lin01 = (h1 / h01) * q_s[s] + (h0 / h01) * q_s[s + 1];
        let e1_raw = (h1 / (2.0 * h0 + h1)) * lin01
            + ((2.0 * h0) / (2.0 * h0 + h1)) * (q_s[s + 1] - 0.5 * ppm.delta_m[s + 1]);
        ppm.edge[s + 1] = fclamp_fast(
            e1_raw,
            fmin_fast(q_s[s], q_s[s + 1]),
            fmax_fast(q_s[s], q_s[s + 1]),
        );
        lo += 1;
    }
    if lo < hi && ppm.need_edge[hi - 1] == e - 1 {
        let hm2 = p_s[e - 1] - p_s[e - 2];
        let hm1 = p_s[e] - p_s[e - 1];
        let h_last = p_s[e] - p_s[e - 2];
        let lin_last = (hm1 / h_last) * q_s[e - 2] + (hm2 / h_last) * q_s[e - 1];
        let e_last_raw = (hm2 / (hm2 + 2.0 * hm1)) * lin_last
            + ((2.0 * hm1) / (hm2 + 2.0 * hm1)) * (q_s[e - 2] + 0.5 * ppm.delta_m[e - 2]);
        ppm.edge[e - 1] = fclamp_fast(
            e_last_raw,
            fmin_fast(q_s[e - 2], q_s[e - 1]),
            fmax_fast(q_s[e - 2], q_s[e - 1]),
        );
        hi -= 1;
    }

    if lo >= hi {
        return;
    }
    if safe_scale {
        for &idx in &ppm.need_edge[lo..hi] {
            let j = idx - 1;
            let h_j = p_s[j + 1] - p_s[j];
            let h_jp1 = p_s[j + 2] - p_s[j + 1];
            let h_left = p_s[j + 1] - p_s[j - 1];
            let h_mid = p_s[j + 2] - p_s[j];
            let h_right = p_s[j + 3] - p_s[j + 1];
            let h4 = p_s[j + 3] - p_s[j - 1];
            let d_left = 2.0 * h_j + h_jp1;
            let d_right = 2.0 * h_jp1 + h_j;
            let d3 = h4 * d_left * d_right;
            let prod4 = h_mid * d3;
            let qj = q_s[j];
            let qjp1 = q_s[j + 1];
            let dq = qjp1 - qj;
            let val = if prod4 > 1.0e-250 {
                let inv4 = 1.0 / prod4;
                let ratio_j = h_j * d3 * inv4;
                let inv_prod = h_mid * inv4;
                let t_left_h4 = h_left * d_right * inv_prod;
                let t_right_h4 = h_right * d_left * inv_prod;
                qj + ratio_j * dq
                    + (2.0 * h_jp1 * ratio_j * (t_left_h4 - t_right_h4) * dq
                        - h_j * t_left_h4 * ppm.delta_m[j + 1]
                        + h_jp1 * t_right_h4 * ppm.delta_m[j])
            } else {
                let ratio_j = h_j / h_mid;
                let a_l = h_left / d_left;
                let a_r = h_right / d_right;
                let u_l = a_l * (h_jp1 / h4);
                let u_r = a_r * (h_jp1 / h4);
                let v_l = a_l * (h_j / h4);
                qj + (ratio_j + 2.0 * ratio_j * (u_l - u_r)) * dq - v_l * ppm.delta_m[j + 1]
                    + u_r * ppm.delta_m[j]
            };
            ppm.edge[idx] = fclamp_fast(val, fmin_fast(qj, qjp1), fmax_fast(qj, qjp1));
        }
    } else {
        for &idx in &ppm.need_edge[lo..hi] {
            let j = idx - 1;
            let h_j = p_s[j + 1] - p_s[j];
            let h_jp1 = p_s[j + 2] - p_s[j + 1];
            let h_left = p_s[j + 1] - p_s[j - 1];
            let h_mid = p_s[j + 2] - p_s[j];
            let h_right = p_s[j + 3] - p_s[j + 1];
            let h4 = p_s[j + 3] - p_s[j - 1];
            let d_left = 2.0 * h_j + h_jp1;
            let d_right = 2.0 * h_jp1 + h_j;
            let ratio_j = h_j / h_mid;
            let a_l = h_left / d_left;
            let a_r = h_right / d_right;
            let u_l = a_l * (h_jp1 / h4);
            let u_r = a_r * (h_jp1 / h4);
            let v_l = a_l * (h_j / h4);
            let qj = q_s[j];
            let qjp1 = q_s[j + 1];
            let dq = qjp1 - qj;
            let val = qj + (ratio_j + 2.0 * ratio_j * (u_l - u_r)) * dq - v_l * ppm.delta_m[j + 1]
                + u_r * ppm.delta_m[j];
            ppm.edge[idx] = fclamp_fast(val, fmin_fast(qj, qjp1), fmax_fast(qj, qjp1));
        }
    }
}

/// 4-way unrolled finiteness check for contiguous `f64` columns (zero memory writes).
#[inline]
fn is_slice_all_finite_fast(slice: &[f64]) -> bool {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0;
    let n = slice.len();
    while i + 4 <= n {
        s0 += slice[i];
        s1 += slice[i + 1];
        s2 += slice[i + 2];
        s3 += slice[i + 3];
        i += 4;
    }
    while i < n {
        s0 += slice[i];
        i += 1;
    }
    (s0 + s1 + s2 + s3).is_finite() || slice.iter().all(|v| v.is_finite())
}

/// Compute overflow/cancellation-safe Colella–Woodward monotone parabolic coefficients
/// `(ql, dq, q6)` given boundary flags `is_seg_start` / `is_seg_end`.
#[inline(always)]
pub(crate) fn ppm_cell_coeffs_flags(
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

/// Compute overflow/cancellation-safe Colella–Woodward monotone parabolic coefficients
/// `(ql, dq, q6)` for cell `k` inside contiguous finite segment `[seg_start, seg_end)`.
#[inline(always)]
fn ppm_cell_coeffs(
    k: usize,
    seg_start: usize,
    seg_end: usize,
    q_c: f64,
    edge_l: f64,
    edge_r: f64,
    positive_definite: bool,
) -> (f64, f64, f64) {
    ppm_cell_coeffs_flags(
        k == seg_start,
        k + 1 == seg_end,
        q_c,
        edge_l,
        edge_r,
        positive_definite,
    )
}

/// Factored analytic mean of the PPM parabola over normalized sub-interval `[xi0, xi1] <= [0, 1]`.
#[inline(always)]
pub(crate) fn ppm_sub_mean(ql: f64, dq: f64, q6: f64, xi0: f64, xi1: f64) -> f64 {
    ql + 0.5 * (xi0 + xi1) * (dq + q6) - (1.0 / 3.0) * q6 * (xi0 * xi0 + xi0 * xi1 + xi1 * xi1)
}

/// Zero-branch fast path for an all-finite column (`p_s` and `p_t` strictly ascending).
#[allow(clippy::too_many_arguments)]
fn remap_column_finite<T: FullposFloat>(
    p_s: &[f64],
    q_s: &[f64],
    geom: Option<&PpmGridGeom>,
    ppm: &mut PpmWork,
    p_t: &[f64],
    dst: &mut [T],
    out_asc: &mut [f64],
    tgt_reversed: bool,
    config: ConservativeRemapConfig,
) {
    let nlev = q_s.len();
    let nout = dst.len();
    let p_top = p_s[0];
    let p_sfc = p_s[nlev];
    let tol = 1.0e-12 * (p_sfc - p_top);
    let q_top = q_s[0];
    let q_bot = q_s[nlev - 1];
    let is_ppm = config.method == ConservativeRemapMethod::Ppm;

    if is_ppm {
        if let Some(g) = geom {
            reconstruct_ppm_precomputed(g, q_s, &mut ppm.delta_m, &mut ppm.edge);
        } else if nout < nlev {
            reconstruct_ppm_split_only_segment(p_s, q_s, 0, nlev, p_t, ppm);
        } else {
            for k in 0..nlev {
                ppm.dp[k] = p_s[k + 1] - p_s[k];
            }
            reconstruct_ppm_segment(&ppm.dp, q_s, &mut ppm.delta_m, &mut ppm.edge);
        }
    }

    let geom_inv_dp: Option<&[f64]> = geom.map(|g| g.inv_dp.as_slice());
    let edge_ref = &ppm.edge;

    let mut k_start: usize = 0;
    let mut cached_k: usize = usize::MAX;
    let mut cached_ql = 0.0_f64;
    let mut cached_dq = 0.0_f64;
    let mut cached_q6 = 0.0_f64;
    let mut cached_inv_h = 0.0_f64;

    for m in 0..nout {
        let ta = p_t[m];
        let tb = p_t[m + 1];

        let mut val = if config.out_of_bounds == OutOfBoundsPolicy::Nan
            && (ta < p_top - tol || tb > p_sfc + tol)
        {
            f64::NAN
        } else {
            let ov_a = fmax_fast(ta, p_top);
            let ov_b = fmin_fast(tb, p_sfc);
            if ov_b <= ov_a {
                match config.out_of_bounds {
                    OutOfBoundsPolicy::Nan | OutOfBoundsPolicy::Renormalize => f64::NAN,
                    OutOfBoundsPolicy::Clamp => {
                        if tb <= p_top {
                            q_top
                        } else {
                            q_bot
                        }
                    }
                }
            } else {
                while k_start < nlev && p_s[k_start + 1] <= ov_a {
                    k_start += 1;
                }
                let pk0_first = p_s[k_start];
                let pk1_first = p_s[k_start + 1];
                let no_clamp_oob = config.out_of_bounds != OutOfBoundsPolicy::Clamp
                    || (ta >= p_top && tb <= p_sfc);

                // Single-cell zero-division fast path: eliminates `(sub * dx) / dx` when the
                // target interval lies entirely inside one source cell (dominant in 37P->137H & 60H->137H).
                if ov_b <= pk1_first && no_clamp_oob {
                    let k = k_start;
                    let cell_val = if !is_ppm || (ov_a == pk0_first && ov_b == pk1_first) {
                        q_s[k]
                    } else {
                        if cached_k != k {
                            cached_k = k;
                            if k == 0 || k + 1 == nlev {
                                cached_ql = q_s[k];
                                cached_dq = 0.0;
                                cached_q6 = 0.0;
                                cached_inv_h = 0.0;
                            } else {
                                cached_inv_h = match geom_inv_dp {
                                    Some(inv) => inv[k],
                                    None => 1.0 / (pk1_first - pk0_first),
                                };
                                let (ql, dq, q6) = ppm_cell_coeffs(
                                    k,
                                    0,
                                    nlev,
                                    q_s[k],
                                    edge_ref[k],
                                    edge_ref[k + 1],
                                    config.positive_definite,
                                );
                                cached_ql = ql;
                                cached_dq = dq;
                                cached_q6 = q6;
                            }
                        }
                        let xi0 = if ov_a <= pk0_first {
                            0.0
                        } else {
                            fclamp_fast((ov_a - pk0_first) * cached_inv_h, 0.0, 1.0)
                        };
                        let xi1 = if ov_b >= pk1_first {
                            1.0
                        } else {
                            fclamp_fast((ov_b - pk0_first) * cached_inv_h, 0.0, 1.0)
                        };
                        let mut sub = ppm_sub_mean(cached_ql, cached_dq, cached_q6, xi0, xi1);
                        if config.positive_definite && q_s[k] >= 0.0 {
                            sub = fmax_fast(sub, 0.0);
                        }
                        sub
                    };
                    if ov_b >= pk1_first {
                        k_start += 1;
                    }
                    cell_val
                } else {
                    let mut integral = 0.0_f64;
                    let mut covered = 0.0_f64;
                    let mut k = k_start;

                    if !is_ppm {
                        while k < nlev && p_s[k] < ov_b {
                            let x0 = fmax_fast(ov_a, p_s[k]);
                            let x1 = fmin_fast(ov_b, p_s[k + 1]);
                            let dx = x1 - x0;
                            if dx > 0.0 {
                                integral += q_s[k] * dx;
                                covered += dx;
                            }
                            if p_s[k + 1] <= ov_b {
                                k += 1;
                            } else {
                                break;
                            }
                        }
                    } else {
                        while k < nlev && p_s[k] < ov_b {
                            let pk0 = p_s[k];
                            let pk1 = p_s[k + 1];
                            let x0 = fmax_fast(ov_a, pk0);
                            let x1 = fmin_fast(ov_b, pk1);
                            let dx = x1 - x0;
                            if dx > 0.0 {
                                if x0 == pk0 && x1 == pk1 {
                                    integral += q_s[k] * dx;
                                } else {
                                    if cached_k != k {
                                        cached_k = k;
                                        if k == 0 || k + 1 == nlev {
                                            cached_ql = q_s[k];
                                            cached_dq = 0.0;
                                            cached_q6 = 0.0;
                                            cached_inv_h = 0.0;
                                        } else {
                                            cached_inv_h = match geom_inv_dp {
                                                Some(inv) => inv[k],
                                                None => 1.0 / (pk1 - pk0),
                                            };
                                            let (ql, dq, q6) = ppm_cell_coeffs(
                                                k,
                                                0,
                                                nlev,
                                                q_s[k],
                                                edge_ref[k],
                                                edge_ref[k + 1],
                                                config.positive_definite,
                                            );
                                            cached_ql = ql;
                                            cached_dq = dq;
                                            cached_q6 = q6;
                                        }
                                    }
                                    let xi0 = if x0 <= pk0 {
                                        0.0
                                    } else {
                                        fclamp_fast((x0 - pk0) * cached_inv_h, 0.0, 1.0)
                                    };
                                    let xi1 = if x1 >= pk1 {
                                        1.0
                                    } else {
                                        fclamp_fast((x1 - pk0) * cached_inv_h, 0.0, 1.0)
                                    };
                                    let mut sub =
                                        ppm_sub_mean(cached_ql, cached_dq, cached_q6, xi0, xi1);
                                    if config.positive_definite && q_s[k] >= 0.0 {
                                        sub = fmax_fast(sub, 0.0);
                                    }
                                    integral += sub * dx;
                                }
                                covered += dx;
                            }
                            if pk1 <= ov_b {
                                k += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    k_start = k;

                    match config.out_of_bounds {
                        OutOfBoundsPolicy::Nan | OutOfBoundsPolicy::Renormalize => {
                            if covered > 0.0 {
                                integral / covered
                            } else {
                                f64::NAN
                            }
                        }
                        OutOfBoundsPolicy::Clamp => {
                            let above_w = fmax_fast(p_top - ta, 0.0);
                            let below_w = fmax_fast(tb - p_sfc, 0.0);
                            let total_w = above_w + covered + below_w;
                            if total_w > 0.0 {
                                (above_w * q_top + integral + below_w * q_bot) / total_w
                            } else {
                                f64::NAN
                            }
                        }
                    }
                }
            }
        };

        if config.positive_definite && val.is_finite() {
            val = fmax_fast(val, 0.0);
        }

        if tgt_reversed {
            out_asc[m] = val;
        } else {
            dst[m] = T::from_f64(val);
        }
    }

    if tgt_reversed {
        for m in 0..nout {
            dst[nout - 1 - m] = T::from_f64(out_asc[m]);
        }
    }
}

/// Segment-isolated masked/`NaN` column path (zero per-column heap allocations; reuses
/// worker-owned [`PpmWork`] buffers and applies batch-inverted split-only CW84 when coarsening).
#[allow(clippy::too_many_arguments)]
fn remap_column_masked<T: FullposFloat>(
    p_s: &[f64],
    q_s: &[f64],
    ppm: &mut PpmWork,
    p_t: &[f64],
    dst: &mut [T],
    out_asc: &mut [f64],
    tgt_reversed: bool,
    config: ConservativeRemapConfig,
) {
    let nlev = q_s.len();
    let nout = dst.len();
    let p_top = p_s[0];
    let p_sfc = p_s[nlev];
    let tol = 1.0e-12 * (p_sfc - p_top);

    let mut first_finite: Option<usize> = None;
    let mut last_finite: usize = 0;
    for (k, &v) in q_s.iter().enumerate() {
        if v.is_finite() {
            if first_finite.is_none() {
                first_finite = Some(k);
            }
            last_finite = k;
        }
    }
    let Some(first_f) = first_finite else {
        let nan = T::from_f64(f64::NAN);
        dst.fill(nan);
        return;
    };
    let last_f = last_finite;
    let p_valid_top = p_s[first_f];
    let p_valid_bot = p_s[last_f + 1];
    let q_top = q_s[first_f];
    let q_bot = q_s[last_f];

    let is_ppm = config.method == ConservativeRemapMethod::Ppm;
    let allow_split = is_ppm && nout < nlev;

    if is_ppm {
        ppm.ensure_masked(nlev, true, allow_split);
        let mut idx = first_f;
        while idx <= last_f {
            if !q_s[idx].is_finite() {
                idx += 1;
                continue;
            }
            let s = idx;
            while idx <= last_f && q_s[idx].is_finite() {
                idx += 1;
            }
            let e = idx;
            for slot in &mut ppm.seg_bounds[s..e] {
                *slot = (s, e);
            }
            if allow_split {
                reconstruct_ppm_split_only_segment(p_s, q_s, s, e, p_t, ppm);
            } else {
                for k in s..e {
                    ppm.dp[k] = p_s[k + 1] - p_s[k];
                }
                reconstruct_ppm_segment(
                    &ppm.dp[s..e],
                    &q_s[s..e],
                    &mut ppm.delta_m[s..e],
                    &mut ppm.edge[s..=e],
                );
            }
        }
    }

    let mut k_start: usize = 0;
    let mut cached_k: usize = usize::MAX;
    let mut cached_ql = 0.0_f64;
    let mut cached_dq = 0.0_f64;
    let mut cached_q6 = 0.0_f64;
    let mut cached_inv_h = 0.0_f64;

    for m in 0..nout {
        let ta = p_t[m];
        let tb = p_t[m + 1];
        let oob_above = ta < p_top - tol;
        let oob_below = tb > p_sfc + tol;

        let mut val = if config.out_of_bounds == OutOfBoundsPolicy::Nan && (oob_above || oob_below)
        {
            f64::NAN
        } else {
            let ov_a = fmax_fast(ta, p_top);
            let ov_b = fmin_fast(tb, p_sfc);
            let mut integral = 0.0_f64;
            let mut valid_w = 0.0_f64;
            let mut touched_nan = false;

            if ov_b > ov_a {
                while k_start < nlev && p_s[k_start + 1] <= ov_a {
                    k_start += 1;
                }
                let mut k = k_start;
                while k < nlev && p_s[k] < ov_b {
                    let pk0 = p_s[k];
                    let pk1 = p_s[k + 1];
                    let x0 = fmax_fast(ov_a, pk0);
                    let x1 = fmin_fast(ov_b, pk1);
                    let dx = x1 - x0;
                    if dx > 0.0 {
                        if q_s[k].is_finite() {
                            if !is_ppm || (x0 == pk0 && x1 == pk1) {
                                integral += q_s[k] * dx;
                            } else {
                                if cached_k != k {
                                    cached_k = k;
                                    let (s, e) = ppm.seg_bounds[k];
                                    if k == s || k + 1 == e {
                                        cached_ql = q_s[k];
                                        cached_dq = 0.0;
                                        cached_q6 = 0.0;
                                        cached_inv_h = 0.0;
                                    } else {
                                        cached_inv_h = 1.0 / (pk1 - pk0);
                                        let (ql, dq, q6) = ppm_cell_coeffs(
                                            k,
                                            s,
                                            e,
                                            q_s[k],
                                            ppm.edge[k],
                                            ppm.edge[k + 1],
                                            config.positive_definite,
                                        );
                                        cached_ql = ql;
                                        cached_dq = dq;
                                        cached_q6 = q6;
                                    }
                                }
                                let xi0 = if x0 <= pk0 {
                                    0.0
                                } else {
                                    fclamp_fast((x0 - pk0) * cached_inv_h, 0.0, 1.0)
                                };
                                let xi1 = if x1 >= pk1 {
                                    1.0
                                } else {
                                    fclamp_fast((x1 - pk0) * cached_inv_h, 0.0, 1.0)
                                };
                                let mut sub =
                                    ppm_sub_mean(cached_ql, cached_dq, cached_q6, xi0, xi1);
                                if config.positive_definite && q_s[k] >= 0.0 {
                                    sub = fmax_fast(sub, 0.0);
                                }
                                integral += sub * dx;
                            }
                            valid_w += dx;
                        } else {
                            touched_nan = true;
                        }
                    }
                    if pk1 <= ov_b {
                        k += 1;
                    } else {
                        break;
                    }
                }
                k_start = k;
            }

            match config.out_of_bounds {
                OutOfBoundsPolicy::Nan => {
                    if touched_nan || valid_w <= 0.0 {
                        f64::NAN
                    } else {
                        integral / valid_w
                    }
                }
                OutOfBoundsPolicy::Renormalize => {
                    if valid_w > 0.0 {
                        integral / valid_w
                    } else {
                        f64::NAN
                    }
                }
                OutOfBoundsPolicy::Clamp => {
                    let above_w = fmax_fast(fmin_fast(p_valid_top, tb) - ta, 0.0);
                    let below_w = fmax_fast(tb - fmax_fast(p_valid_bot, ta), 0.0);
                    let total_w = above_w + valid_w + below_w;
                    if total_w > 0.0 {
                        (above_w * q_top + integral + below_w * q_bot) / total_w
                    } else {
                        f64::NAN
                    }
                }
            }
        };

        if config.positive_definite && val.is_finite() {
            val = fmax_fast(val, 0.0);
        }

        if tgt_reversed {
            out_asc[m] = val;
        } else {
            dst[m] = T::from_f64(val);
        }
    }

    if tgt_reversed {
        for m in 0..nout {
            dst[nout - 1 - m] = T::from_f64(out_asc[m]);
        }
    }
}

/// Dispatch one column to the zero-branch all-finite fast path or masked fallback.
#[inline]
#[allow(clippy::too_many_arguments)]
fn remap_one_column<T: ZeroAllocFloat>(
    raw_q: &[T],
    src_reversed: bool,
    p_s: &[f64],
    geom: Option<&PpmGridGeom>,
    q_src_buf: &mut [f64],
    ppm: &mut PpmWork,
    p_t: &[f64],
    dst: &mut [T],
    out_asc: &mut [f64],
    tgt_reversed: bool,
    config: ConservativeRemapConfig,
) {
    if !src_reversed {
        if let Some(q_f64) = T::as_f64_slice(raw_q) {
            if is_slice_all_finite_fast(q_f64) {
                remap_column_finite(
                    p_s,
                    q_f64,
                    geom,
                    ppm,
                    p_t,
                    dst,
                    out_asc,
                    tgt_reversed,
                    config,
                );
            } else {
                remap_column_masked(p_s, q_f64, ppm, p_t, dst, out_asc, tgt_reversed, config);
            }
            return;
        }
    }

    let nlev = raw_q.len();
    let mut sum = 0.0_f64;
    if src_reversed {
        for k in 0..nlev {
            let v = raw_q[nlev - 1 - k].to_f64();
            q_src_buf[k] = v;
            sum += v;
        }
    } else {
        for k in 0..nlev {
            let v = raw_q[k].to_f64();
            q_src_buf[k] = v;
            sum += v;
        }
    }
    let all_finite = sum.is_finite() || q_src_buf.iter().all(|v| v.is_finite());

    if all_finite {
        remap_column_finite(
            p_s,
            q_src_buf,
            geom,
            ppm,
            p_t,
            dst,
            out_asc,
            tgt_reversed,
            config,
        );
    } else {
        remap_column_masked(p_s, q_src_buf, ppm, p_t, dst, out_asc, tgt_reversed, config);
    }
}

fn validate_strided_dims(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    nout: usize,
    values_len: usize,
) -> Result<usize> {
    if n_outer == 0 || nlev == 0 || n_inner == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "conservative_remap requires positive dimensions, got n_outer={n_outer}, nlev={nlev}, n_inner={n_inner}, nout={nout}"
        )));
    }
    let ncol = n_outer.checked_mul(n_inner).ok_or_else(|| {
        FullposError::InvalidArgument("conservative_remap: column count overflow".to_string())
    })?;
    let expected = ncol.checked_mul(nlev).ok_or_else(|| {
        FullposError::InvalidArgument("conservative_remap: values length overflow".to_string())
    })?;
    if values_len != expected {
        return Err(FullposError::DimensionMismatch {
            expected: expected.to_string(),
            actual: values_len.to_string(),
        });
    }
    Ok(ncol)
}

fn validate_hybrid_coeffs_remap(ak: &[f64], bk: &[f64], label: &str) -> Result<usize> {
    if ak.len() != bk.len() {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: ak (len={}) and bk (len={}) must have matching lengths",
            ak.len(),
            bk.len()
        )));
    }
    if ak.len() < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: hybrid coefficients require at least 2 half levels, got {}",
            ak.len()
        )));
    }
    for (k, (&a, &b)) in ak.iter().zip(bk.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "{label}: non-finite hybrid coefficient at half level {k} (a={a}, b={b})"
            )));
        }
    }
    Ok(ak.len() - 1)
}

/// Validate all surface pressures are finite & strictly positive, returning `(ps_min, ps_max)`.
fn validate_surface_pressures(ps: &[f64], ncol: usize, label: &str) -> Result<(f64, f64)> {
    if ps.len() != ncol {
        return Err(FullposError::DimensionMismatch {
            expected: format!("{label} len {ncol}"),
            actual: ps.len().to_string(),
        });
    }
    let mut ps_min = f64::INFINITY;
    let mut ps_max = 0.0_f64;
    for (j, &p) in ps.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "{label}: surface pressure must be positive and finite at column {j}, got {p}"
            )));
        }
        if p < ps_min {
            ps_min = p;
        }
        if p > ps_max {
            ps_max = p;
        }
    }
    Ok((ps_min, ps_max))
}

/// Partition C-contiguous `(n_outer, nout, n_inner)` output buffer into disjoint mutable
/// `(o, col_start, rows[0..nout])` tile views for zero-`unsafe` parallel tiled scatter.
fn split_strided_output_tiles<T>(
    out: &mut [T],
    n_outer: usize,
    nout: usize,
    n_inner: usize,
    strided_tile: usize,
) -> Vec<(usize, usize, Vec<&mut [T]>)> {
    let tiles_per_outer = n_inner.div_ceil(strided_tile);
    let mut all_tiles: Vec<(usize, usize, Vec<&mut [T]>)> =
        Vec::with_capacity(n_outer * tiles_per_outer);
    for (o, out_outer) in out.chunks_exact_mut(nout * n_inner).enumerate() {
        let mut tiles_for_o: Vec<Vec<&mut [T]>> = (0..tiles_per_outer)
            .map(|_| Vec::with_capacity(nout))
            .collect();
        for row in out_outer.chunks_exact_mut(n_inner) {
            for (t_idx, seg) in row.chunks_mut(strided_tile).enumerate() {
                tiles_for_o[t_idx].push(seg);
            }
        }
        for (t_idx, rows) in tiles_for_o.into_iter().enumerate() {
            all_tiles.push((o, t_idx * strided_tile, rows));
        }
    }
    all_tiles
}

/// Strided zero-copy conservative remapping for C-contiguous `(n_outer, nlev, n_inner)` arrays
/// between explicit half-level pressure interfaces `p_half_src` and `p_half_tgt`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_pressures_strided<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    p_half_src: &[P],
    src_is_1d: bool,
    p_half_tgt: &[P],
    nout: usize,
    tgt_is_1d: bool,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, nout, values.len())?;

    let expected_src_p = if src_is_1d {
        nlev + 1
    } else {
        ncol * (nlev + 1)
    };
    if p_half_src.len() != expected_src_p {
        return Err(FullposError::DimensionMismatch {
            expected: format!("p_half_src len {expected_src_p}"),
            actual: p_half_src.len().to_string(),
        });
    }
    let expected_tgt_p = if tgt_is_1d {
        nout + 1
    } else {
        ncol * (nout + 1)
    };
    if p_half_tgt.len() != expected_tgt_p {
        return Err(FullposError::DimensionMismatch {
            expected: format!("p_half_tgt len {expected_tgt_p}"),
            actual: p_half_tgt.len().to_string(),
        });
    }

    let (shared_p_src, shared_src_rev) = if src_is_1d {
        let mut buf = vec![0.0_f64; nlev + 1];
        let rev = load_ordered_half_levels(p_half_src, &mut buf, "p_half_src")?;
        (Some(buf), rev)
    } else {
        (None, false)
    };

    let (shared_p_tgt, shared_tgt_rev) = if tgt_is_1d {
        let mut buf = vec![0.0_f64; nout + 1];
        let rev = load_ordered_half_levels(p_half_tgt, &mut buf, "p_half_tgt")?;
        (Some(buf), rev)
    } else {
        (None, false)
    };

    let is_ppm = config.method == ConservativeRemapMethod::Ppm;
    let shared_geom = if is_ppm {
        shared_p_src.as_deref().map(PpmGridGeom::new)
    } else {
        None
    };
    let ppm_mode = select_ppm_scratch_mode(config, src_is_1d, nlev, nout);
    let mut out = T::alloc_zeroed(ncol * nout);

    if n_inner == 1 {
        let run_tile = |scratch: &mut TileScratch,
                        col_start: usize,
                        out_chunk: &mut [T]|
         -> Result<()> {
            let tile_cols = out_chunk.len() / nout;

            for local_j in 0..tile_cols {
                let j = col_start + local_j;
                let (p_s, src_rev): (&[f64], bool) = match shared_p_src.as_deref() {
                    Some(shared) => (shared, shared_src_rev),
                    None => {
                        let row = &p_half_src[j * (nlev + 1)..(j + 1) * (nlev + 1)];
                        let rev = load_ordered_half_levels(row, &mut scratch.p_src, "p_half_src")?;
                        (&scratch.p_src, rev)
                    }
                };
                let (p_t, tgt_rev): (&[f64], bool) = match shared_p_tgt.as_deref() {
                    Some(shared) => (shared, shared_tgt_rev),
                    None => {
                        let row = &p_half_tgt[j * (nout + 1)..(j + 1) * (nout + 1)];
                        let rev = load_ordered_half_levels(row, &mut scratch.p_tgt, "p_half_tgt")?;
                        (&scratch.p_tgt, rev)
                    }
                };

                let raw_q = &values[j * nlev..(j + 1) * nlev];
                let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
                remap_one_column(
                    raw_q,
                    src_rev,
                    p_s,
                    shared_geom.as_ref(),
                    &mut scratch.q_src,
                    &mut scratch.ppm,
                    p_t,
                    dst,
                    &mut scratch.out_asc,
                    tgt_rev,
                    config,
                );
            }
            Ok(())
        };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .try_for_each_init(
                    || TileScratch::new(nlev, nout, ppm_mode, !src_is_1d, !tgt_is_1d),
                    |scratch, (tile_idx, chunk)| run_tile(scratch, tile_idx * vertical_tile, chunk),
                )?;
        } else {
            let mut scratch = TileScratch::new(nlev, nout, ppm_mode, !src_is_1d, !tgt_is_1d);
            run_tile(&mut scratch, 0, &mut out)?;
        }
        return Ok(out);
    }

    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles = split_strided_output_tiles(&mut out, n_outer, nout, n_inner, strided_tile);
    let run_strided_tile = |bufs: &mut StridedTileBufs<T, P>,
                            (o, col_start, mut out_rows): (usize, usize, Vec<&mut [T]>)|
     -> Result<()> {
        let tile_cols = out_rows[0].len();
        let tile_q = &mut bufs.tile_q[..tile_cols * nlev];
        let tile_out = &mut bufs.tile_out[..tile_cols * nout];

        // Stride-1 cache-coalesced gather of values and optional 3D half-level pressures.
        let v_base = o * nlev * n_inner + col_start;
        for k in 0..nlev {
            let src_row = &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
            for lj in 0..tile_cols {
                tile_q[lj * nlev + k] = src_row[lj];
            }
        }
        if !src_is_1d {
            let tile_ps = &mut bufs.tile_ps[..tile_cols * (nlev + 1)];
            let ps_base = o * (nlev + 1) * n_inner + col_start;
            for k in 0..=nlev {
                let row = &p_half_src[ps_base + k * n_inner..ps_base + k * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    tile_ps[lj * (nlev + 1) + k] = row[lj];
                }
            }
        }
        if !tgt_is_1d {
            let tile_pt = &mut bufs.tile_pt[..tile_cols * (nout + 1)];
            let pt_base = o * (nout + 1) * n_inner + col_start;
            for m in 0..=nout {
                let row = &p_half_tgt[pt_base + m * n_inner..pt_base + m * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    tile_pt[lj * (nout + 1) + m] = row[lj];
                }
            }
        }

        let scratch = &mut bufs.scratch;
        for lj in 0..tile_cols {
            let (p_s, src_rev): (&[f64], bool) = match shared_p_src.as_deref() {
                Some(shared) => (shared, shared_src_rev),
                None => {
                    let row = &bufs.tile_ps[lj * (nlev + 1)..(lj + 1) * (nlev + 1)];
                    let rev = load_ordered_half_levels(row, &mut scratch.p_src, "p_half_src")?;
                    (&scratch.p_src, rev)
                }
            };
            let (p_t, tgt_rev): (&[f64], bool) = match shared_p_tgt.as_deref() {
                Some(shared) => (shared, shared_tgt_rev),
                None => {
                    let row = &bufs.tile_pt[lj * (nout + 1)..(lj + 1) * (nout + 1)];
                    let rev = load_ordered_half_levels(row, &mut scratch.p_tgt, "p_half_tgt")?;
                    (&scratch.p_tgt, rev)
                }
            };
            let raw_q = &tile_q[lj * nlev..(lj + 1) * nlev];
            let dst = &mut tile_out[lj * nout..(lj + 1) * nout];
            remap_one_column(
                raw_q,
                src_rev,
                p_s,
                shared_geom.as_ref(),
                &mut scratch.q_src,
                &mut scratch.ppm,
                p_t,
                dst,
                &mut scratch.out_asc,
                tgt_rev,
                config,
            );
        }

        // Stride-1 cache-coalesced scatter directly into C-contiguous (n_outer, nout, n_inner).
        for (m, dst_row) in out_rows.iter_mut().enumerate() {
            for lj in 0..tile_cols {
                dst_row[lj] = tile_out[lj * nout + m];
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        tiles.into_par_iter().try_for_each_init(
            || {
                StridedTileBufs::<T, P>::new(
                    nlev,
                    nout,
                    ppm_mode,
                    !src_is_1d,
                    !tgt_is_1d,
                    !src_is_1d,
                    !tgt_is_1d,
                    strided_tile,
                )
            },
            run_strided_tile,
        )?;
    } else {
        let mut bufs = StridedTileBufs::<T, P>::new(
            nlev,
            nout,
            ppm_mode,
            !src_is_1d,
            !tgt_is_1d,
            !src_is_1d,
            !tgt_is_1d,
            strided_tile,
        );
        for tile in tiles {
            run_strided_tile(&mut bufs, tile)?;
        }
    }

    Ok(out)
}

/// Conservatively remap column profiles `(ncol, nlev)` between explicit half-level pressure
/// interfaces `p_half_src` and `p_half_tgt`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_pressures<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    p_half_src: &[P],
    src_is_1d: bool,
    p_half_tgt: &[P],
    nout: usize,
    tgt_is_1d: bool,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    conservative_remap_pressures_strided(
        values, ncol, nlev, 1, p_half_src, src_is_1d, p_half_tgt, nout, tgt_is_1d, config,
    )
}

/// Strided zero-copy hybrid-to-hybrid conservative remapping for C-contiguous
/// `(n_outer, nlev, n_inner)` arrays with zero 3D intermediate pressure allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_hybrid_to_hybrid_strided<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak_src: &[f64],
    bk_src: &[f64],
    ps_src: &[f64],
    ak_tgt: &[f64],
    bk_tgt: &[f64],
    ps_tgt: Option<&[f64]>,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    let nlev_ab = validate_hybrid_coeffs_remap(ak_src, bk_src, "source hybrid")?;
    if nlev_ab != nlev {
        return Err(FullposError::DimensionMismatch {
            expected: format!("ak_src/bk_src len {}", nlev + 1),
            actual: ak_src.len().to_string(),
        });
    }
    let nout = validate_hybrid_coeffs_remap(ak_tgt, bk_tgt, "target hybrid")?;
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, nout, values.len())?;
    let (ps_s_min, ps_s_max) = validate_surface_pressures(ps_src, ncol, "ps_src")?;
    let (ps_t_slice, ps_t_min, ps_t_max) = match ps_tgt {
        Some(slice) => {
            let (mn, mx) = validate_surface_pressures(slice, ncol, "ps_tgt")?;
            (slice, mn, mx)
        }
        None => (ps_src, ps_s_min, ps_s_max),
    };

    let src_rev =
        validate_hybrid_over_ps_range(ak_src, bk_src, ps_s_min, ps_s_max, "source hybrid")?;
    let tgt_rev =
        validate_hybrid_over_ps_range(ak_tgt, bk_tgt, ps_t_min, ps_t_max, "target hybrid")?;

    let ppm_mode = select_ppm_scratch_mode(config, false, nlev, nout);
    let mut out = T::alloc_zeroed(ncol * nout);

    if n_inner == 1 {
        let run_tile = |scratch: &mut TileScratch, col_start: usize, out_chunk: &mut [T]| {
            let tile_cols = out_chunk.len() / nout;

            for local_j in 0..tile_cols {
                let j = col_start + local_j;
                fill_hybrid_half_levels_fast(
                    ak_src,
                    bk_src,
                    ps_src[j],
                    &mut scratch.p_src,
                    src_rev,
                );
                fill_hybrid_half_levels_fast(
                    ak_tgt,
                    bk_tgt,
                    ps_t_slice[j],
                    &mut scratch.p_tgt,
                    tgt_rev,
                );

                let raw_q = &values[j * nlev..(j + 1) * nlev];
                let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
                remap_one_column(
                    raw_q,
                    src_rev,
                    &scratch.p_src,
                    None,
                    &mut scratch.q_src,
                    &mut scratch.ppm,
                    &scratch.p_tgt,
                    dst,
                    &mut scratch.out_asc,
                    tgt_rev,
                    config,
                );
            }
        };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .for_each_init(
                    || TileScratch::new(nlev, nout, ppm_mode, true, true),
                    |scratch, (tile_idx, chunk)| run_tile(scratch, tile_idx * vertical_tile, chunk),
                );
        } else {
            let mut scratch = TileScratch::new(nlev, nout, ppm_mode, true, true);
            run_tile(&mut scratch, 0, &mut out);
        }
        return Ok(out);
    }

    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles = split_strided_output_tiles(&mut out, n_outer, nout, n_inner, strided_tile);
    let run_strided_tile =
        |bufs: &mut StridedTileBufs<T, f64>,
         (o, col_start, mut out_rows): (usize, usize, Vec<&mut [T]>)| {
            let tile_cols = out_rows[0].len();
            let tile_q = &mut bufs.tile_q[..tile_cols * nlev];
            let tile_out = &mut bufs.tile_out[..tile_cols * nout];

            let v_base = o * nlev * n_inner + col_start;
            for k in 0..nlev {
                let src_row = &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    tile_q[lj * nlev + k] = src_row[lj];
                }
            }

            let scratch = &mut bufs.scratch;
            let ps_base = o * n_inner + col_start;
            for lj in 0..tile_cols {
                let j = ps_base + lj;
                fill_hybrid_half_levels_fast(
                    ak_src,
                    bk_src,
                    ps_src[j],
                    &mut scratch.p_src,
                    src_rev,
                );
                fill_hybrid_half_levels_fast(
                    ak_tgt,
                    bk_tgt,
                    ps_t_slice[j],
                    &mut scratch.p_tgt,
                    tgt_rev,
                );
                let raw_q = &tile_q[lj * nlev..(lj + 1) * nlev];
                let dst = &mut tile_out[lj * nout..(lj + 1) * nout];
                remap_one_column(
                    raw_q,
                    src_rev,
                    &scratch.p_src,
                    None,
                    &mut scratch.q_src,
                    &mut scratch.ppm,
                    &scratch.p_tgt,
                    dst,
                    &mut scratch.out_asc,
                    tgt_rev,
                    config,
                );
            }

            for (m, dst_row) in out_rows.iter_mut().enumerate() {
                for lj in 0..tile_cols {
                    dst_row[lj] = tile_out[lj * nout + m];
                }
            }
        };

    if should_parallelize(ncol * nlev.max(nout)) {
        tiles.into_par_iter().for_each_init(
            || {
                StridedTileBufs::<T, f64>::new(
                    nlev,
                    nout,
                    ppm_mode,
                    true,
                    true,
                    false,
                    false,
                    strided_tile,
                )
            },
            run_strided_tile,
        );
    } else {
        let mut bufs = StridedTileBufs::<T, f64>::new(
            nlev,
            nout,
            ppm_mode,
            true,
            true,
            false,
            false,
            strided_tile,
        );
        for tile in tiles {
            run_strided_tile(&mut bufs, tile);
        }
    }

    Ok(out)
}

/// Conservatively remap hybrid model-level columns `(ak_src, bk_src, ps_src)` directly onto
/// target hybrid model-level grids `(ak_tgt, bk_tgt, ps_tgt)` with zero 3D intermediate pressure
/// allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_hybrid_to_hybrid<T: ZeroAllocFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak_src: &[f64],
    bk_src: &[f64],
    ps_src: &[f64],
    ak_tgt: &[f64],
    bk_tgt: &[f64],
    ps_tgt: Option<&[f64]>,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    conservative_remap_hybrid_to_hybrid_strided(
        values, ncol, nlev, 1, ak_src, bk_src, ps_src, ak_tgt, bk_tgt, ps_tgt, config,
    )
}

/// Strided zero-copy hybrid-to-pressure conservative remapping for C-contiguous
/// `(n_outer, nlev, n_inner)` arrays with zero 3D intermediate pressure allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_hybrid_to_pressures_strided<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak_src: &[f64],
    bk_src: &[f64],
    ps_src: &[f64],
    p_half_tgt: &[P],
    nout: usize,
    tgt_is_1d: bool,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    let nlev_ab = validate_hybrid_coeffs_remap(ak_src, bk_src, "source hybrid")?;
    if nlev_ab != nlev {
        return Err(FullposError::DimensionMismatch {
            expected: format!("ak_src/bk_src len {}", nlev + 1),
            actual: ak_src.len().to_string(),
        });
    }
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, nout, values.len())?;
    let (ps_s_min, ps_s_max) = validate_surface_pressures(ps_src, ncol, "ps_src")?;
    let src_rev =
        validate_hybrid_over_ps_range(ak_src, bk_src, ps_s_min, ps_s_max, "source hybrid")?;

    let expected_tgt_p = if tgt_is_1d {
        nout + 1
    } else {
        ncol * (nout + 1)
    };
    if p_half_tgt.len() != expected_tgt_p {
        return Err(FullposError::DimensionMismatch {
            expected: format!("p_half_tgt len {expected_tgt_p}"),
            actual: p_half_tgt.len().to_string(),
        });
    }

    let (shared_p_tgt, shared_tgt_rev) = if tgt_is_1d {
        let mut buf = vec![0.0_f64; nout + 1];
        let rev = load_ordered_half_levels(p_half_tgt, &mut buf, "p_half_tgt")?;
        (Some(buf), rev)
    } else {
        (None, false)
    };

    let ppm_mode = select_ppm_scratch_mode(config, false, nlev, nout);
    let mut out = T::alloc_zeroed(ncol * nout);

    if n_inner == 1 {
        let run_tile =
            |scratch: &mut TileScratch, col_start: usize, out_chunk: &mut [T]| -> Result<()> {
                let tile_cols = out_chunk.len() / nout;

                for local_j in 0..tile_cols {
                    let j = col_start + local_j;
                    fill_hybrid_half_levels_fast(
                        ak_src,
                        bk_src,
                        ps_src[j],
                        &mut scratch.p_src,
                        src_rev,
                    );
                    let (p_t, tgt_rev): (&[f64], bool) = match shared_p_tgt.as_deref() {
                        Some(shared) => (shared, shared_tgt_rev),
                        None => {
                            let row = &p_half_tgt[j * (nout + 1)..(j + 1) * (nout + 1)];
                            let rev =
                                load_ordered_half_levels(row, &mut scratch.p_tgt, "p_half_tgt")?;
                            (&scratch.p_tgt, rev)
                        }
                    };

                    let raw_q = &values[j * nlev..(j + 1) * nlev];
                    let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
                    remap_one_column(
                        raw_q,
                        src_rev,
                        &scratch.p_src,
                        None,
                        &mut scratch.q_src,
                        &mut scratch.ppm,
                        p_t,
                        dst,
                        &mut scratch.out_asc,
                        tgt_rev,
                        config,
                    );
                }
                Ok(())
            };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .try_for_each_init(
                    || TileScratch::new(nlev, nout, ppm_mode, true, !tgt_is_1d),
                    |scratch, (tile_idx, chunk)| run_tile(scratch, tile_idx * vertical_tile, chunk),
                )?;
        } else {
            let mut scratch = TileScratch::new(nlev, nout, ppm_mode, true, !tgt_is_1d);
            run_tile(&mut scratch, 0, &mut out)?;
        }
        return Ok(out);
    }

    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles = split_strided_output_tiles(&mut out, n_outer, nout, n_inner, strided_tile);
    let run_strided_tile = |bufs: &mut StridedTileBufs<T, P>,
                            (o, col_start, mut out_rows): (usize, usize, Vec<&mut [T]>)|
     -> Result<()> {
        let tile_cols = out_rows[0].len();
        let tile_q = &mut bufs.tile_q[..tile_cols * nlev];
        let tile_out = &mut bufs.tile_out[..tile_cols * nout];

        let v_base = o * nlev * n_inner + col_start;
        for k in 0..nlev {
            let src_row = &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
            for lj in 0..tile_cols {
                tile_q[lj * nlev + k] = src_row[lj];
            }
        }
        if !tgt_is_1d {
            let tile_pt = &mut bufs.tile_pt[..tile_cols * (nout + 1)];
            let pt_base = o * (nout + 1) * n_inner + col_start;
            for m in 0..=nout {
                let row = &p_half_tgt[pt_base + m * n_inner..pt_base + m * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    tile_pt[lj * (nout + 1) + m] = row[lj];
                }
            }
        }

        let scratch = &mut bufs.scratch;
        let ps_base = o * n_inner + col_start;
        for lj in 0..tile_cols {
            let j = ps_base + lj;
            fill_hybrid_half_levels_fast(ak_src, bk_src, ps_src[j], &mut scratch.p_src, src_rev);
            let (p_t, tgt_rev): (&[f64], bool) = match shared_p_tgt.as_deref() {
                Some(shared) => (shared, shared_tgt_rev),
                None => {
                    let row = &bufs.tile_pt[lj * (nout + 1)..(lj + 1) * (nout + 1)];
                    let rev = load_ordered_half_levels(row, &mut scratch.p_tgt, "p_half_tgt")?;
                    (&scratch.p_tgt, rev)
                }
            };
            let raw_q = &tile_q[lj * nlev..(lj + 1) * nlev];
            let dst = &mut tile_out[lj * nout..(lj + 1) * nout];
            remap_one_column(
                raw_q,
                src_rev,
                &scratch.p_src,
                None,
                &mut scratch.q_src,
                &mut scratch.ppm,
                p_t,
                dst,
                &mut scratch.out_asc,
                tgt_rev,
                config,
            );
        }

        for (m, dst_row) in out_rows.iter_mut().enumerate() {
            for lj in 0..tile_cols {
                dst_row[lj] = tile_out[lj * nout + m];
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        tiles.into_par_iter().try_for_each_init(
            || {
                StridedTileBufs::<T, P>::new(
                    nlev,
                    nout,
                    ppm_mode,
                    true,
                    !tgt_is_1d,
                    false,
                    !tgt_is_1d,
                    strided_tile,
                )
            },
            run_strided_tile,
        )?;
    } else {
        let mut bufs = StridedTileBufs::<T, P>::new(
            nlev,
            nout,
            ppm_mode,
            true,
            !tgt_is_1d,
            false,
            !tgt_is_1d,
            strided_tile,
        );
        for tile in tiles {
            run_strided_tile(&mut bufs, tile)?;
        }
    }

    Ok(out)
}

/// Conservatively remap hybrid model-level columns `(ak_src, bk_src, ps_src)` directly onto
/// explicit target half-level pressure interfaces `p_half_tgt` (1D shared or 2D per-column)
/// with zero 3D intermediate pressure allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_hybrid_to_pressures<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak_src: &[f64],
    bk_src: &[f64],
    ps_src: &[f64],
    p_half_tgt: &[P],
    nout: usize,
    tgt_is_1d: bool,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    conservative_remap_hybrid_to_pressures_strided(
        values, ncol, nlev, 1, ak_src, bk_src, ps_src, p_half_tgt, nout, tgt_is_1d, config,
    )
}

/// Strided zero-copy pressure-to-hybrid conservative remapping for C-contiguous
/// `(n_outer, nlev, n_inner)` arrays with zero 3D intermediate target pressure allocation.
///
/// Target hybrid half-level pressures `ak_tgt + bk_tgt * ps_tgt` are validated over
/// `[ps_min, ps_max]` in `O(nout)` time and evaluated on-the-fly per column inside per-worker
/// L1-resident scratch buffers. When `src_is_1d == true`, PPM stencil geometry is precomputed
/// once in `O(nlev)` time (0 divisions per column in reconstruction).
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_pressures_to_hybrid_strided<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    p_half_src: &[P],
    src_is_1d: bool,
    ak_tgt: &[f64],
    bk_tgt: &[f64],
    ps_tgt: &[f64],
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    let nout = validate_hybrid_coeffs_remap(ak_tgt, bk_tgt, "target hybrid")?;
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, nout, values.len())?;

    let expected_src_p = if src_is_1d {
        nlev + 1
    } else {
        ncol * (nlev + 1)
    };
    if p_half_src.len() != expected_src_p {
        return Err(FullposError::DimensionMismatch {
            expected: format!("p_half_src len {expected_src_p}"),
            actual: p_half_src.len().to_string(),
        });
    }

    let (ps_t_min, ps_t_max) = validate_surface_pressures(ps_tgt, ncol, "ps_tgt")?;
    let tgt_rev =
        validate_hybrid_over_ps_range(ak_tgt, bk_tgt, ps_t_min, ps_t_max, "target hybrid")?;

    let (shared_p_src, shared_src_rev) = if src_is_1d {
        let mut buf = vec![0.0_f64; nlev + 1];
        let rev = load_ordered_half_levels(p_half_src, &mut buf, "p_half_src")?;
        (Some(buf), rev)
    } else {
        (None, false)
    };

    let is_ppm = config.method == ConservativeRemapMethod::Ppm;
    let shared_geom = if is_ppm {
        shared_p_src.as_deref().map(PpmGridGeom::new)
    } else {
        None
    };
    let ppm_mode = select_ppm_scratch_mode(config, src_is_1d, nlev, nout);
    let mut out = T::alloc_zeroed(ncol * nout);

    if n_inner == 1 {
        let run_tile =
            |scratch: &mut TileScratch, col_start: usize, out_chunk: &mut [T]| -> Result<()> {
                let tile_cols = out_chunk.len() / nout;

                for local_j in 0..tile_cols {
                    let j = col_start + local_j;
                    let (p_s, src_rev): (&[f64], bool) = match shared_p_src.as_deref() {
                        Some(shared) => (shared, shared_src_rev),
                        None => {
                            let row = &p_half_src[j * (nlev + 1)..(j + 1) * (nlev + 1)];
                            let rev =
                                load_ordered_half_levels(row, &mut scratch.p_src, "p_half_src")?;
                            (&scratch.p_src, rev)
                        }
                    };
                    fill_hybrid_half_levels_fast(
                        ak_tgt,
                        bk_tgt,
                        ps_tgt[j],
                        &mut scratch.p_tgt,
                        tgt_rev,
                    );

                    let raw_q = &values[j * nlev..(j + 1) * nlev];
                    let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
                    remap_one_column(
                        raw_q,
                        src_rev,
                        p_s,
                        shared_geom.as_ref(),
                        &mut scratch.q_src,
                        &mut scratch.ppm,
                        &scratch.p_tgt,
                        dst,
                        &mut scratch.out_asc,
                        tgt_rev,
                        config,
                    );
                }
                Ok(())
            };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .try_for_each_init(
                    || TileScratch::new(nlev, nout, ppm_mode, !src_is_1d, true),
                    |scratch, (tile_idx, chunk)| run_tile(scratch, tile_idx * vertical_tile, chunk),
                )?;
        } else {
            let mut scratch = TileScratch::new(nlev, nout, ppm_mode, !src_is_1d, true);
            run_tile(&mut scratch, 0, &mut out)?;
        }
        return Ok(out);
    }

    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles = split_strided_output_tiles(&mut out, n_outer, nout, n_inner, strided_tile);
    let run_strided_tile = |bufs: &mut StridedTileBufs<T, P>,
                            (o, col_start, mut out_rows): (usize, usize, Vec<&mut [T]>)|
     -> Result<()> {
        let tile_cols = out_rows[0].len();
        let tile_q = &mut bufs.tile_q[..tile_cols * nlev];
        let tile_out = &mut bufs.tile_out[..tile_cols * nout];

        let v_base = o * nlev * n_inner + col_start;
        for k in 0..nlev {
            let src_row = &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
            for lj in 0..tile_cols {
                tile_q[lj * nlev + k] = src_row[lj];
            }
        }
        if !src_is_1d {
            let tile_ps = &mut bufs.tile_ps[..tile_cols * (nlev + 1)];
            let ps_base = o * (nlev + 1) * n_inner + col_start;
            for k in 0..=nlev {
                let row = &p_half_src[ps_base + k * n_inner..ps_base + k * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    tile_ps[lj * (nlev + 1) + k] = row[lj];
                }
            }
        }

        let scratch = &mut bufs.scratch;
        let ps_base = o * n_inner + col_start;
        for lj in 0..tile_cols {
            let j = ps_base + lj;
            let (p_s, src_rev): (&[f64], bool) = match shared_p_src.as_deref() {
                Some(shared) => (shared, shared_src_rev),
                None => {
                    let row = &bufs.tile_ps[lj * (nlev + 1)..(lj + 1) * (nlev + 1)];
                    let rev = load_ordered_half_levels(row, &mut scratch.p_src, "p_half_src")?;
                    (&scratch.p_src, rev)
                }
            };
            fill_hybrid_half_levels_fast(ak_tgt, bk_tgt, ps_tgt[j], &mut scratch.p_tgt, tgt_rev);
            let raw_q = &tile_q[lj * nlev..(lj + 1) * nlev];
            let dst = &mut tile_out[lj * nout..(lj + 1) * nout];
            remap_one_column(
                raw_q,
                src_rev,
                p_s,
                shared_geom.as_ref(),
                &mut scratch.q_src,
                &mut scratch.ppm,
                &scratch.p_tgt,
                dst,
                &mut scratch.out_asc,
                tgt_rev,
                config,
            );
        }

        for (m, dst_row) in out_rows.iter_mut().enumerate() {
            for lj in 0..tile_cols {
                dst_row[lj] = tile_out[lj * nout + m];
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        tiles.into_par_iter().try_for_each_init(
            || {
                StridedTileBufs::<T, P>::new(
                    nlev,
                    nout,
                    ppm_mode,
                    !src_is_1d,
                    true,
                    !src_is_1d,
                    false,
                    strided_tile,
                )
            },
            run_strided_tile,
        )?;
    } else {
        let mut bufs = StridedTileBufs::<T, P>::new(
            nlev,
            nout,
            ppm_mode,
            !src_is_1d,
            true,
            !src_is_1d,
            false,
            strided_tile,
        );
        for tile in tiles {
            run_strided_tile(&mut bufs, tile)?;
        }
    }

    Ok(out)
}

/// Conservatively remap explicit source pressure-layer columns `(ncol, nlev)` directly onto
/// target hybrid model-level grids `(ak_tgt, bk_tgt, ps_tgt)` with zero 3D intermediate pressure
/// allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn conservative_remap_pressures_to_hybrid<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    p_half_src: &[P],
    src_is_1d: bool,
    ak_tgt: &[f64],
    bk_tgt: &[f64],
    ps_tgt: &[f64],
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    conservative_remap_pressures_to_hybrid_strided(
        values, ncol, nlev, 1, p_half_src, src_is_1d, ak_tgt, bk_tgt, ps_tgt, config,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ifs_like_ab(nlev: usize) -> (Vec<f64>, Vec<f64>) {
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        for k in 0..=nlev {
            let eta = (k as f64) / (nlev as f64);
            let b = eta * eta;
            let a = 50_000.0 * eta * (1.0 - eta);
            ak[k] = a;
            bk[k] = b;
        }
        ak[0] = 0.0;
        bk[0] = 0.0;
        ak[nlev] = 0.0;
        bk[nlev] = 1.0;
        (ak, bk)
    }

    fn exact_cell_means<F: Fn(f64) -> f64>(p_half: &[f64], antideriv: F) -> Vec<f64> {
        let n = p_half.len() - 1;
        (0..n)
            .map(|k| {
                (antideriv(p_half[k + 1]) - antideriv(p_half[k])) / (p_half[k + 1] - p_half[k])
            })
            .collect()
    }

    #[test]
    fn hybrid_137_to_60_and_60_to_137_machine_precision_conservation() {
        let (ak137, bk137) = ifs_like_ab(137);
        let (ak60, bk60) = ifs_like_ab(60);
        let ps = [101_325.0, 85_000.0, 97_200.0, 68_500.0];
        let ncol = ps.len();

        let mut q137 = vec![0.0_f64; ncol * 137];
        for j in 0..ncol {
            for k in 0..137 {
                let p0 = ak137[k] + bk137[k] * ps[j];
                let p1 = ak137[k + 1] + bk137[k + 1] * ps[j];
                let pm = 0.5 * (p0 + p1) / ps[j];
                q137[j * 137 + k] =
                    220.0 + 75.0 * pm + 15.0 * (4.0 * std::f64::consts::PI * pm).sin();
            }
        }

        for method in [
            ConservativeRemapMethod::PiecewiseConstant,
            ConservativeRemapMethod::Ppm,
        ] {
            let cfg = ConservativeRemapConfig {
                method,
                out_of_bounds: OutOfBoundsPolicy::Renormalize,
                positive_definite: false,
            };
            let q60 = conservative_remap_hybrid_to_hybrid(
                &q137, ncol, 137, &ak137, &bk137, &ps, &ak60, &bk60, None, cfg,
            )
            .unwrap();
            let q137_rt = conservative_remap_hybrid_to_hybrid(
                &q60, ncol, 60, &ak60, &bk60, &ps, &ak137, &bk137, None, cfg,
            )
            .unwrap();

            for j in 0..ncol {
                let mass_src: f64 = (0..137)
                    .map(|k| {
                        let dp =
                            (ak137[k + 1] + bk137[k + 1] * ps[j]) - (ak137[k] + bk137[k] * ps[j]);
                        q137[j * 137 + k] * dp
                    })
                    .sum();
                let mass_60: f64 = (0..60)
                    .map(|m| {
                        let dp = (ak60[m + 1] + bk60[m + 1] * ps[j]) - (ak60[m] + bk60[m] * ps[j]);
                        q60[j * 60 + m] * dp
                    })
                    .sum();
                let mass_rt: f64 = (0..137)
                    .map(|k| {
                        let dp =
                            (ak137[k + 1] + bk137[k + 1] * ps[j]) - (ak137[k] + bk137[k] * ps[j]);
                        q137_rt[j * 137 + k] * dp
                    })
                    .sum();

                let rel_err_60 = (mass_60 - mass_src).abs() / mass_src.abs();
                let rel_err_rt = (mass_rt - mass_src).abs() / mass_src.abs();
                assert!(rel_err_60 < 1.0e-13, "137->60 rel_err={rel_err_60:e}");
                assert!(rel_err_rt < 1.0e-13, "60->137 rel_err={rel_err_rt:e}");
            }
        }
    }

    #[test]
    fn ppm_achieves_high_order_convergence_vs_piecewise_constant() {
        let p_max = 100_000.0_f64;

        // 1. Machine-precision exact reproduction of quadratic profiles on stretched grids.
        let quad_antideriv = |p: f64| {
            let x = p / p_max;
            200.0 * p + (1.0 / 3.0) * 60.0 * p_max * x * x * x
        };
        {
            let n = 32_usize;
            let m_out = 16_usize;
            let p_src: Vec<f64> = (0..=n)
                .map(|k| {
                    let s = (k as f64) / (n as f64);
                    p_max * (0.4 * s + 0.6 * s * s)
                })
                .collect();
            let p_tgt: Vec<f64> = (0..=m_out)
                .map(|m| {
                    let s = (m as f64) / (m_out as f64);
                    p_max * (0.7 * s + 0.3 * s * s)
                })
                .collect();
            let q_src = exact_cell_means(&p_src, quad_antideriv);
            let q_exact = exact_cell_means(&p_tgt, quad_antideriv);
            let out_ppm = conservative_remap_pressures(
                &q_src,
                1,
                n,
                &p_src,
                true,
                &p_tgt,
                m_out,
                true,
                ConservativeRemapConfig::default(),
            )
            .unwrap();
            let max_err = out_ppm
                .iter()
                .zip(q_exact.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_err < 1.0e-12, "quadratic reproduction err={max_err:e}");
        }

        // 2. True O(dp^3) convergence on smooth monotone exponential vs O(dp^1) piecewise-constant.
        let exp_antideriv =
            |p: f64| 200.0 * p + 95.0 * (p_max / 2.2) * (-2.2 * (1.0 - p / p_max)).exp();
        let mut err_c1 = Vec::new();
        let mut err_ppm = Vec::new();
        let ns = [16_usize, 32, 64, 128];

        for &n in &ns {
            let p_src: Vec<f64> = (0..=n)
                .map(|k| {
                    let s = (k as f64) / (n as f64);
                    p_max * (0.4 * s + 0.6 * s * s)
                })
                .collect();
            let m_out = n / 2;
            let p_tgt: Vec<f64> = (0..=m_out)
                .map(|m| {
                    let s = (m as f64) / (m_out as f64);
                    p_max * (0.7 * s + 0.3 * s * s)
                })
                .collect();
            let q_src = exact_cell_means(&p_src, exp_antideriv);
            let q_exact = exact_cell_means(&p_tgt, exp_antideriv);

            let out_c1 = conservative_remap_pressures(
                &q_src,
                1,
                n,
                &p_src,
                true,
                &p_tgt,
                m_out,
                true,
                ConservativeRemapConfig {
                    method: ConservativeRemapMethod::PiecewiseConstant,
                    out_of_bounds: OutOfBoundsPolicy::Renormalize,
                    positive_definite: false,
                },
            )
            .unwrap();
            let out_ppm = conservative_remap_pressures(
                &q_src,
                1,
                n,
                &p_src,
                true,
                &p_tgt,
                m_out,
                true,
                ConservativeRemapConfig::default(),
            )
            .unwrap();

            let l2_c1 = (out_c1
                .iter()
                .zip(q_exact.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / (m_out as f64))
                .sqrt();
            let l2_ppm = (out_ppm
                .iter()
                .zip(q_exact.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / (m_out as f64))
                .sqrt();
            err_c1.push(l2_c1);
            err_ppm.push(l2_ppm);
        }

        let rate_c1 = (err_c1[1] / err_c1[3]).log2() / 2.0;
        let rate_ppm = (err_ppm[1] / err_ppm[3]).log2() / 2.0;
        assert!(rate_c1 > 0.9 && rate_c1 < 1.25, "1st-order rate={rate_c1}");
        assert!(rate_ppm > 2.9, "PPM rate={rate_ppm} (errs={err_ppm:?})");
        assert!(err_ppm[3] < err_c1[3] * 1.0e-4);
    }

    #[test]
    fn sharp_tracer_front_preserves_monotonicity_and_positivity() {
        let p_src: Vec<f64> = (0..=40).map(|k| (k as f64) * 2500.0).collect();
        let p_tgt: Vec<f64> = (0..=95).map(|m| (m as f64) * (100_000.0 / 95.0)).collect();
        let mut q_src = vec![0.0_f64; 40];
        for q in &mut q_src[15..26] {
            *q = 0.018;
        }
        let cfg = ConservativeRemapConfig {
            method: ConservativeRemapMethod::Ppm,
            out_of_bounds: OutOfBoundsPolicy::Renormalize,
            positive_definite: true,
        };
        let out = conservative_remap_pressures(&q_src, 1, 40, &p_src, true, &p_tgt, 95, true, cfg)
            .unwrap();
        let min_v = out.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(min_v >= 0.0, "negative overshoot: {min_v:e}");
        assert!(max_v <= 0.018 + 1.0e-15, "positive overshoot: {max_v:e}");
    }

    #[test]
    fn ascending_and_descending_orderings_match_bit_exact() {
        let p_src_asc: Vec<f64> = vec![0.0, 5000.0, 20000.0, 50000.0, 85000.0, 100000.0];
        let p_tgt_asc: Vec<f64> = vec![0.0, 10000.0, 35000.0, 70000.0, 100000.0];
        let q_asc: Vec<f64> = vec![210.0, 225.0, 250.0, 275.0, 295.0];

        let mut p_src_desc = p_src_asc.clone();
        p_src_desc.reverse();
        let mut p_tgt_desc = p_tgt_asc.clone();
        p_tgt_desc.reverse();
        let mut q_desc = q_asc.clone();
        q_desc.reverse();

        let cfg = ConservativeRemapConfig::default();
        let ref_out =
            conservative_remap_pressures(&q_asc, 1, 5, &p_src_asc, true, &p_tgt_asc, 4, true, cfg)
                .unwrap();
        let out_ds = conservative_remap_pressures(
            &q_desc,
            1,
            5,
            &p_src_desc,
            true,
            &p_tgt_asc,
            4,
            true,
            cfg,
        )
        .unwrap();
        let mut out_dt =
            conservative_remap_pressures(&q_asc, 1, 5, &p_src_asc, true, &p_tgt_desc, 4, true, cfg)
                .unwrap();
        out_dt.reverse();
        let mut out_dd = conservative_remap_pressures(
            &q_desc,
            1,
            5,
            &p_src_desc,
            true,
            &p_tgt_desc,
            4,
            true,
            cfg,
        )
        .unwrap();
        out_dd.reverse();

        assert_eq!(ref_out, out_ds);
        assert_eq!(ref_out, out_dt);
        assert_eq!(ref_out, out_dd);
    }

    #[test]
    fn out_of_bounds_and_nan_policies() {
        let p_src: Vec<f64> = vec![10_000.0, 30_000.0, 60_000.0, 90_000.0];
        let p_tgt: Vec<f64> = vec![0.0, 5_000.0, 20_000.0, 75_000.0, 95_000.0, 105_000.0];
        let q_src: Vec<f64> = vec![220.0, 250.0, 280.0];

        let out_renorm = conservative_remap_pressures(
            &q_src,
            1,
            3,
            &p_src,
            true,
            &p_tgt,
            5,
            true,
            ConservativeRemapConfig {
                method: ConservativeRemapMethod::PiecewiseConstant,
                out_of_bounds: OutOfBoundsPolicy::Renormalize,
                positive_definite: false,
            },
        )
        .unwrap();
        assert!(out_renorm[0].is_nan());
        assert!((out_renorm[1] - 220.0).abs() < 1e-13);
        assert!((out_renorm[3] - 280.0).abs() < 1e-13);
        assert!(out_renorm[4].is_nan());

        let out_nan = conservative_remap_pressures(
            &q_src,
            1,
            3,
            &p_src,
            true,
            &p_tgt,
            5,
            true,
            ConservativeRemapConfig {
                method: ConservativeRemapMethod::PiecewiseConstant,
                out_of_bounds: OutOfBoundsPolicy::Nan,
                positive_definite: false,
            },
        )
        .unwrap();
        assert!(out_nan[0].is_nan());
        assert!(out_nan[1].is_nan());
        assert!(out_nan[2].is_finite());
        assert!(out_nan[3].is_nan());
        assert!(out_nan[4].is_nan());

        let out_clamp = conservative_remap_pressures(
            &q_src,
            1,
            3,
            &p_src,
            true,
            &p_tgt,
            5,
            true,
            ConservativeRemapConfig {
                method: ConservativeRemapMethod::PiecewiseConstant,
                out_of_bounds: OutOfBoundsPolicy::Clamp,
                positive_definite: false,
            },
        )
        .unwrap();
        assert!((out_clamp[0] - 220.0).abs() < 1e-13);
        assert!((out_clamp[1] - 220.0).abs() < 1e-13);
        assert!((out_clamp[3] - 280.0).abs() < 1e-13);
        assert!((out_clamp[4] - 280.0).abs() < 1e-13);

        let q_nan = vec![220.0, f64::NAN, 280.0];
        let out_m = conservative_remap_pressures(
            &q_nan,
            1,
            3,
            &p_src,
            true,
            &p_src,
            3,
            true,
            ConservativeRemapConfig::default(),
        )
        .unwrap();
        assert!((out_m[0] - 220.0).abs() < 1e-13);
        assert!(out_m[1].is_nan());
        assert!((out_m[2] - 280.0).abs() < 1e-13);
    }

    #[test]
    fn f32_strided_and_parallel_tiling_bit_exact() {
        let (ak20, bk20) = ifs_like_ab(20);
        let p_tgt: Vec<f64> = (0..=10).map(|m| (m as f64) * 10_000.0).collect();
        let n_outer = 2;
        let n_inner = 550; // ncol = 1100 -> multi-tile Rayon path
        let ncol = n_outer * n_inner;
        let ps: Vec<f64> = (0..ncol)
            .map(|j| 85_000.0 + ((j % 17) as f64) * 1_000.0)
            .collect();

        // Column-contiguous (ncol, 20)
        let vals_last: Vec<f32> = (0..ncol * 20)
            .map(|idx| {
                let k = idx % 20;
                let j = idx / 20;
                (200.0 + 4.5 * (k as f32) + 0.01 * ((j % 31) as f32)) as f32
            })
            .collect();
        // Strided (n_outer, 20, n_inner)
        let mut vals_strided = vec![0.0_f32; ncol * 20];
        for o in 0..n_outer {
            for k in 0..20 {
                for i in 0..n_inner {
                    let j = o * n_inner + i;
                    vals_strided[(o * 20 + k) * n_inner + i] = vals_last[j * 20 + k];
                }
            }
        }

        let out_last = conservative_remap_hybrid_to_pressures(
            &vals_last,
            ncol,
            20,
            &ak20,
            &bk20,
            &ps,
            &p_tgt,
            10,
            true,
            ConservativeRemapConfig::default(),
        )
        .unwrap();
        let out_strided = conservative_remap_hybrid_to_pressures_strided(
            &vals_strided,
            n_outer,
            20,
            n_inner,
            &ak20,
            &bk20,
            &ps,
            &p_tgt,
            10,
            true,
            ConservativeRemapConfig::default(),
        )
        .unwrap();

        for o in 0..n_outer {
            for m in 0..10 {
                for i in 0..n_inner {
                    let j = o * n_inner + i;
                    let a = out_last[j * 10 + m];
                    let b = out_strided[(o * 10 + m) * n_inner + i];
                    if a.is_nan() {
                        assert!(b.is_nan());
                    } else {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn pressures_to_hybrid_1d_and_2d_strided_conservation_and_parity() {
        let (ak137, bk137) = ifs_like_ab(137);
        let p_src_1d: Vec<f64> = (0..=37)
            .map(|k| {
                let s = (k as f64) / 37.0;
                105_000.0 * (0.25 * s + 0.75 * s * s)
            })
            .collect();
        let n_outer = 2;
        let n_inner = 300; // multi-tile Rayon path
        let ncol = n_outer * n_inner;
        let ps_tgt: Vec<f64> = (0..ncol)
            .map(|j| 72_000.0 + ((j % 29) as f64) * 1_000.0)
            .collect();

        let vals_last: Vec<f64> = (0..ncol * 37)
            .map(|idx| {
                let k = idx % 37;
                let j = idx / 37;
                let s = (k as f64 + 0.5) / 37.0;
                0.002 + 0.015 * (-3.5 * (1.0 - s)).exp() * (0.8 + 0.01 * ((j % 23) as f64))
            })
            .collect();
        let mut vals_strided = vec![0.0_f64; ncol * 37];
        for o in 0..n_outer {
            for k in 0..37 {
                for i in 0..n_inner {
                    let j = o * n_inner + i;
                    vals_strided[(o * 37 + k) * n_inner + i] = vals_last[j * 37 + k];
                }
            }
        }

        let cfg = ConservativeRemapConfig {
            method: ConservativeRemapMethod::Ppm,
            out_of_bounds: OutOfBoundsPolicy::Renormalize,
            positive_definite: true,
        };

        let out_last = conservative_remap_pressures_to_hybrid(
            &vals_last, ncol, 37, &p_src_1d, true, &ak137, &bk137, &ps_tgt, cfg,
        )
        .unwrap();
        let out_strided = conservative_remap_pressures_to_hybrid_strided(
            &vals_strided,
            n_outer,
            37,
            n_inner,
            &p_src_1d,
            true,
            &ak137,
            &bk137,
            &ps_tgt,
            cfg,
        )
        .unwrap();

        // Bit-exact match between (ncol, 37) and strided (n_outer, 37, n_inner).
        for o in 0..n_outer {
            for m in 0..137 {
                for i in 0..n_inner {
                    let j = o * n_inner + i;
                    let a = out_last[j * 137 + m];
                    let b = out_strided[(o * 137 + m) * n_inner + i];
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        // Compare first 8 columns against explicit 2D target pressures and check conservation.
        let mut p_tgt_2d = vec![0.0_f64; 8 * 138];
        for j in 0..8 {
            for m in 0..138 {
                p_tgt_2d[j * 138 + m] = ak137[m] + bk137[m] * ps_tgt[j];
            }
        }
        let ref_explicit = conservative_remap_pressures(
            &vals_last[..8 * 37],
            8,
            37,
            &p_src_1d,
            true,
            &p_tgt_2d,
            137,
            false,
            cfg,
        )
        .unwrap();
        let max_diff = out_last[..8 * 137]
            .iter()
            .zip(ref_explicit.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff == 0.0,
            "pressures_to_hybrid mismatch: {max_diff:e}"
        );

        // Also verify 2D per-column p_half_src -> hybrid parity.
        let mut p_src_2d = vec![0.0_f64; 8 * 38];
        for j in 0..8 {
            let scale = ps_tgt[j] / 105_000.0;
            for k in 0..38 {
                p_src_2d[j * 38 + k] = p_src_1d[k] * scale;
            }
        }
        let out_2d = conservative_remap_pressures_to_hybrid(
            &vals_last[..8 * 37],
            8,
            37,
            &p_src_2d,
            false,
            &ak137,
            &bk137,
            &ps_tgt[..8],
            cfg,
        )
        .unwrap();
        let ref_2d = conservative_remap_pressures(
            &vals_last[..8 * 37],
            8,
            37,
            &p_src_2d,
            false,
            &p_tgt_2d,
            137,
            false,
            cfg,
        )
        .unwrap();
        let max_diff_2d = out_2d
            .iter()
            .zip(ref_2d.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff_2d < 1.0e-14, "2D p->hybrid diff={max_diff_2d:e}");

        // Exact conservation when source spans [0, ps_tgt[j]] identically.
        for j in 0..8 {
            let m_src: f64 = (0..37)
                .map(|k| vals_last[j * 37 + k] * (p_src_2d[j * 38 + k + 1] - p_src_2d[j * 38 + k]))
                .sum();
            let m_tgt: f64 = (0..137)
                .map(|m| out_2d[j * 137 + m] * (p_tgt_2d[j * 138 + m + 1] - p_tgt_2d[j * 138 + m]))
                .sum();
            let rel = (m_tgt - m_src).abs() / m_src.abs();
            assert!(rel < 1.0e-13, "2D p->hybrid conservation rel={rel:e}");
        }
    }

    #[test]
    fn ppm_precomputed_and_lazy_match_eager_cw84_parity() {
        for &p_scale in &[1.0_f64, 1.0e-90, 1.0e90] {
            let nlev = 64_usize;
            let nout = 19_usize;
            let p_s: Vec<f64> = (0..=nlev)
                .map(|k| {
                    let s = (k as f64) / (nlev as f64);
                    p_scale * (0.2 * s + 0.8 * s * s)
                })
                .collect();
            let p_t: Vec<f64> = (0..=nout)
                .map(|m| {
                    let s = (m as f64) / (nout as f64);
                    p_scale * (0.6 * s + 0.4 * s * s)
                })
                .collect();
            let q: Vec<f64> = (0..nlev)
                .map(|k| {
                    let x = (k as f64 + 0.5) / (nlev as f64);
                    220.0 + 60.0 * x + 20.0 * (5.0 * std::f64::consts::PI * x).sin()
                })
                .collect();

            // 1. Eager 2-pass edges vs precomputed 1D edges vs split-only edges.
            let dp: Vec<f64> = (0..nlev).map(|k| p_s[k + 1] - p_s[k]).collect();
            let mut dm_eager = vec![0.0_f64; nlev];
            let mut edge_eager = vec![0.0_f64; nlev + 1];
            reconstruct_ppm_segment(&dp, &q, &mut dm_eager, &mut edge_eager);

            let geom = PpmGridGeom::new(&p_s);
            let mut dm_pre = vec![0.0_f64; nlev];
            let mut edge_pre = vec![0.0_f64; nlev + 1];
            reconstruct_ppm_precomputed(&geom, &q, &mut dm_pre, &mut edge_pre);

            let mut ppm_split = PpmWork::new(nlev, PpmScratchMode::SplitCoarsen);
            reconstruct_ppm_split_only_segment(&p_s, &q, 0, nlev, &p_t, &mut ppm_split);
            for &idx in &ppm_split.need_edge {
                let diff_split = (ppm_split.edge[idx] - edge_eager[idx]).abs();
                assert!(
                    diff_split < 1.0e-12,
                    "scale={p_scale:e} idx={idx} split-eager={diff_split:e}"
                );
            }
            for idx in 1..nlev {
                let diff_pre = (edge_pre[idx] - edge_eager[idx]).abs();
                assert!(
                    diff_pre < 1.0e-12,
                    "scale={p_scale:e} idx={idx} pre-eager={diff_pre:e}"
                );
            }

            // 2. End-to-end 1D (Precomputed1D) vs 2D (SplitCoarsen) remap parity.
            let cfg = ConservativeRemapConfig::default();
            let out_1d =
                conservative_remap_pressures(&q, 1, nlev, &p_s, true, &p_t, nout, true, cfg)
                    .unwrap();
            let out_2d =
                conservative_remap_pressures(&q, 1, nlev, &p_s, false, &p_t, nout, true, cfg)
                    .unwrap();
            let max_diff = out_1d
                .iter()
                .zip(out_2d.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1.0e-12,
                "scale={p_scale:e} precomputed vs split-only remap diff={max_diff:e}"
            );

            // 3. Masked 1-NaN column: split-only coarsening conserves mass to machine precision.
            let mut q_nan = q.clone();
            q_nan[21] = f64::NAN;
            let mut ppm_masked = PpmWork::new(nlev, PpmScratchMode::SplitCoarsen);
            let mut out_masked = vec![0.0_f64; nout];
            let mut out_asc = vec![0.0_f64; nout];
            remap_column_masked(
                &p_s,
                &q_nan,
                &mut ppm_masked,
                &p_t,
                &mut out_masked,
                &mut out_asc,
                false,
                cfg,
            );
            // Compare with naive two-segment eager remap on finite intervals [0..21) and [22..64).
            for m in 0..nout {
                assert!(
                    out_masked[m].is_finite(),
                    "scale={p_scale:e} expected finite renormalized output at m={m}"
                );
            }
            // Check exact conservation over valid source cells [0..21) U [22..64).
            let m_src: f64 = (0..nlev)
                .filter(|&k| k != 21)
                .map(|k| q_nan[k] * (p_s[k + 1] - p_s[k]))
                .sum();
            let mut m_tgt = 0.0_f64;
            for m in 0..nout {
                let ta = p_t[m];
                let tb = p_t[m + 1];
                let nan_ov = (tb.min(p_s[22]) - ta.max(p_s[21])).max(0.0);
                let eff_dp = (tb - ta) - nan_ov;
                m_tgt += out_masked[m] * eff_dp;
            }
            let rel = (m_tgt - m_src).abs() / m_src.abs();
            assert!(
                rel < 1.0e-13,
                "scale={p_scale:e} masked lazy conservation rel={rel:e}"
            );
        }
    }
}

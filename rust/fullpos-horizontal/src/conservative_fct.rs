//! Positive-definite, bounds-preserving conservative remapping post-filters:
//! - **CAAS** (Clip-And-Assured-Sum, Bradley et al. 2019): exact mass-conserving bounds
//!   redistribution over target cell weights `w_j` (`A_j` for area-weighted remapping or
//!   `A_j * dp_j` for mass-weighted remapping) using Neumaier compensated `f64` summation
//!   and proportional headroom redistribution with residual polishing (`< 1e-14` relative
//!   integral conservation in `f64`).
//! - **FCT** (Flux-Corrected Transport, Zalesak 1979): conservative antidiffusive flux
//!   limiting between monotone 1st-order `f_lo` ([`ConservativePlan`]) and 2nd-order `f_hi`
//!   (`Conservative2ndPlan`) with balanced positive/negative antidiffusive scaling so
//!   `sum(w_j * delta_j^lim) == 0` identically (`< 1e-14`), preserving strict local/global
//!   bounds, zero new extrema, exact mass conservation, and `O(h^2)` convergence on smooth
//!   fields.
//!
//! # Performance & Safety
//! - Native `f32`/`f64`, Rayon-parallel, zero `unsafe`, `ZeroAllocFloat` (`alloc_zeroed`/`calloc`)
//!   outputs, `nfields == 0` empty-batch clean.
//! - Reuses cached [`ConservativePlan`] and `Conservative2ndPlan` footprints directly without
//!   materializing full 2D CSR matrices on `SeparableRings` or `HealpixQuadtree` paths.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use fullpos_core::streaming::{
    par_any_range, par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3, par_for_each_vec,
    par_for_each_vec_with_scratch, par_map_collect,
};
use fullpos_core::{runtime_config, FullposError, FullposFloat, HealpixOrder, Result};

use crate::conservative::{
    for_each_ring_pixel_fij, global_conservative_cache, grid_cell_areas, hp_fij_to_nest,
    hp_fij_to_ring, hp_nest_to_fij, sep_cell_valid_val, target_tile_size, ConservativeGrid,
    ConservativeKernel, ConservativePlan, ConservativePlanScratch, LonOverlapTable, LonTableKind,
    QuadtreeMode, SepLatTargetRow,
};
use crate::conservative_2nd::{
    allow_outer_batch_parallel, remap_field_with_scratch, MassWeightDpInput, MassWeightPlan,
    MassWeightRemapScratch, SlopeLimiter,
};
use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{
    should_parallelize, slice_mask_for_field, validate_batch_and_mask, BoundedLruCache, Fingerprint,
};
use crate::vector::ZeroAllocFloat;

const CONSERVATIVE_STRIP_ROWS: usize = 16;
const ONES_64: [f64; 64] = [1.0; 64];

struct SubtileScratch {
    lo_stack: [f64; 64],
    hi_stack: [f64; 64],
    lo_heap: Vec<f64>,
    hi_heap: Vec<f64>,
    ones_heap: Vec<f64>,
    subtile: usize,
    uniform: bool,
}

impl SubtileScratch {
    fn new(subtile: usize, uniform: bool) -> Self {
        let (lo_heap, hi_heap) = if subtile > 64 {
            (vec![0.0_f64; subtile], vec![0.0_f64; subtile])
        } else {
            (Vec::new(), Vec::new())
        };
        let ones_heap = if subtile > 64 && uniform {
            vec![1.0_f64; subtile]
        } else {
            Vec::new()
        };
        Self {
            lo_stack: [0.0_f64; 64],
            hi_stack: [0.0_f64; 64],
            lo_heap,
            hi_heap,
            ones_heap,
            subtile,
            uniform,
        }
    }

    #[inline]
    fn buffers(&mut self) -> (&mut [f64], &mut [f64], &[f64]) {
        if self.subtile <= 64 {
            (
                &mut self.lo_stack[..self.subtile],
                &mut self.hi_stack[..self.subtile],
                &ONES_64[..self.subtile],
            )
        } else {
            let ones: &[f64] = if self.uniform { &self.ones_heap } else { &[] };
            (&mut self.lo_heap, &mut self.hi_heap, ones)
        }
    }
}

/// Property-preservation filter mode applied to conservative remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PropertyPreservation {
    /// No post-filter applied (plain 1st- or 2nd-order conservative remapping).
    #[default]
    None,
    /// Clip-And-Assured-Sum (Bradley et al. 2019) mass-conserving bounds redistribution.
    Caas,
    /// Zalesak (1979) Flux-Corrected Transport between 1st-order monotone `f_lo` and
    /// 2nd-order `f_hi` with balanced positive/negative antidiffusive scaling.
    Fct,
}

impl PropertyPreservation {
    /// Parse a user-facing property-preservation mode (`"caas"`, `"fct"`, `"none"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "none" | "off" => Ok(Self::None),
            "caas" | "clip_and_assured_sum" => Ok(Self::Caas),
            "fct" | "flux_corrected_transport" | "zalesak" => Ok(Self::Fct),
            other => Err(FullposError::InvalidArgument(format!(
                "unsupported property_preservation={other:?}; expected None, 'caas', or 'fct'"
            ))),
        }
    }
}

/// Source-extrema scope used to construct per-cell `[lo, hi]` bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExtremaBounds {
    /// Exact local extrema over valid source cells in each target cell's overlap stencil.
    #[default]
    Local,
    /// Global extrema `[min(valid_src), max(valid_src)]` across the source field.
    Global,
}

impl ExtremaBounds {
    /// Parse a user-facing bounds scope (`"local"` or `"global"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "local" | "stencil" => Ok(Self::Local),
            "global" => Ok(Self::Global),
            other => Err(FullposError::InvalidArgument(format!(
                "unsupported bounds={other:?}; expected 'local' or 'global'"
            ))),
        }
    }
}

/// Configuration for [`apply_conservative_fct_batch`] and
/// [`apply_mass_weighted_conservative_fct_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PropertyPreservationOptions {
    /// Post-filter method (`None`, `Caas`, or `Fct`).
    pub mode: PropertyPreservation,
    /// Stencil extrema scope (`Local` or `Global`).
    pub bounds: ExtremaBounds,
    /// Optional explicit physical lower bound (e.g., `Some(0.0)` for strict positivity).
    pub min_val: Option<f64>,
    /// Optional explicit physical upper bound.
    pub max_val: Option<f64>,
}

impl PropertyPreservationOptions {
    /// Validate `min_val` / `max_val` bounds consistency.
    pub fn validate(&self) -> Result<()> {
        if let Some(mn) = self.min_val {
            if !mn.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "min_val must be finite, got {mn}"
                )));
            }
        }
        if let Some(mx) = self.max_val {
            if !mx.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "max_val must be finite, got {mx}"
                )));
            }
        }
        if let (Some(mn), Some(mx)) = (self.min_val, self.max_val) {
            if mn > mx {
                return Err(FullposError::InvalidArgument(format!(
                    "min_val ({mn}) must be <= max_val ({mx})"
                )));
            }
        }
        Ok(())
    }
}

// ============================================================================
// Neumaier Compensated Summation & Bound Helpers
// ============================================================================

#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn merge(mut self, other: Self) -> Self {
        self.add(other.sum);
        self.comp += other.comp;
        self
    }

    #[inline]
    fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

#[derive(Clone, Copy)]
enum WeightSlice<'a> {
    Uniform,
    Slice(&'a [f64]),
}

impl<'a> WeightSlice<'a> {
    #[inline]
    fn get(&self, idx: usize) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Slice(w) => w[idx],
        }
    }

    #[inline]
    fn subtile<'b>(&'a self, start: usize, len: usize, ones_buf: &'b [f64]) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::Uniform => &ones_buf[..len],
            Self::Slice(w) => &w[start..start + len],
        }
    }

    #[inline]
    fn all_valid_subtile(&self, start: usize, len: usize) -> bool {
        match self {
            Self::Uniform => true,
            Self::Slice(w) => w[start..start + len]
                .iter()
                .all(|&wi| wi.is_finite() && wi > 0.0),
        }
    }
}

#[derive(Clone, Copy)]
enum BoundSlice<'a> {
    Global(f64, f64),
    Local(&'a [f64], &'a [f64]),
}

impl<'a> BoundSlice<'a> {
    #[inline]
    fn get(&self, idx: usize) -> (f64, f64) {
        match self {
            Self::Global(lo, hi) => (*lo, *hi),
            Self::Local(lo, hi) => (lo[idx], hi[idx]),
        }
    }

    #[inline]
    fn resolve_subtile<'b>(
        &'a self,
        sub_base: usize,
        sub_len: usize,
        require_finite: bool,
        lo_buf: &'b mut [f64],
        hi_buf: &'b mut [f64],
    ) -> Option<(&'b [f64], &'b [f64], bool, bool)>
    where
        'a: 'b,
    {
        match self {
            Self::Global(glo, ghi) => {
                if glo.is_nan() || ghi.is_nan() || *glo > *ghi {
                    return None;
                }
                let lo_fin = glo.is_finite();
                let hi_fin = ghi.is_finite();
                if require_finite && (!lo_fin || !hi_fin) {
                    return None;
                }
                lo_buf[..sub_len].fill(*glo);
                hi_buf[..sub_len].fill(*ghi);
                Some((&lo_buf[..sub_len], &hi_buf[..sub_len], lo_fin, hi_fin))
            }
            Self::Local(lo_s, hi_s) => {
                let lo_sub = &lo_s[sub_base..sub_base + sub_len];
                let hi_sub = &hi_s[sub_base..sub_base + sub_len];
                if lo_sub
                    .iter()
                    .zip(hi_sub.iter())
                    .all(|(&l, &h)| l.is_finite() && h.is_finite() && l <= h)
                {
                    Some((lo_sub, hi_sub, true, true))
                } else {
                    None
                }
            }
        }
    }
}

#[inline]
fn intersect_bounds(
    src_min: f64,
    src_max: f64,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> (f64, f64) {
    let mut lo = src_min;
    let mut hi = src_max;
    if let Some(mn) = min_val {
        lo = lo.max(mn);
        hi = hi.max(mn);
    }
    if let Some(mx) = max_val {
        hi = hi.min(mx);
        lo = lo.min(mx);
    }
    (lo, hi)
}

#[inline]
fn is_active_cell(v: f64, w: f64, lo: f64, hi: f64) -> bool {
    v.is_finite() && w.is_finite() && w > 0.0 && !lo.is_nan() && !hi.is_nan() && lo <= hi
}

// ============================================================================
// Core CAAS (Bradley et al. 2019) & Balanced FCT (Zalesak 1979) Kernels
// ============================================================================

#[inline]
fn sum_cap(acc: &mut f64, add: f64) {
    if *acc == f64::INFINITY || add == f64::INFINITY {
        *acc = f64::INFINITY;
    } else {
        *acc += add;
    }
}

fn caas_clip_and_measure(
    values: &mut [f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    target_mass: Option<f64>,
    par: bool,
) -> (f64, f64, f64, f64, f64) {
    let n = values.len();

    #[derive(Clone, Copy, Default)]
    struct ClipStats {
        mass_or_dm: NeumaierSum,
        cap_pos: f64,
        cap_neg: f64,
        scale: NeumaierSum,
        w_unb_pos: f64,
        w_unb_neg: f64,
    }

    impl ClipStats {
        fn merge(self, other: Self) -> Self {
            let mut cp = self.cap_pos;
            sum_cap(&mut cp, other.cap_pos);
            let mut cn = self.cap_neg;
            sum_cap(&mut cn, other.cap_neg);
            Self {
                mass_or_dm: self.mass_or_dm.merge(other.mass_or_dm),
                cap_pos: cp,
                cap_neg: cn,
                scale: self.scale.merge(other.scale),
                w_unb_pos: self.w_unb_pos + other.w_unb_pos,
                w_unb_neg: self.w_unb_neg + other.w_unb_neg,
            }
        }
    }

    let is_ref_mass = target_mass.is_some();
    let subtile = runtime_config::fct_l1_subtile().max(1);

    let reduce_slice = |base: usize, vals: &mut [f64]| -> ClipStats {
        let mut st = ClipStats::default();
        let mut scratch = SubtileScratch::new(subtile, matches!(weights, WeightSlice::Uniform));
        let (lo_buf, hi_buf, ones_buf) = scratch.buffers();
        let mut off = 0_usize;
        for sub in vals.chunks_mut(subtile) {
            let sub_len = sub.len();
            let sub_base = base + off;
            off += sub_len;
            let v_fin = sub.iter().all(|v| v.is_finite());
            let w_fin = weights.all_valid_subtile(sub_base, sub_len);
            if v_fin && w_fin {
                if let Some((lo_sub, hi_sub, lo_fin, hi_fin)) =
                    bounds.resolve_subtile(sub_base, sub_len, false, lo_buf, hi_buf)
                {
                    let ws = weights.subtile(sub_base, sub_len, ones_buf);
                    let mut s_dm = 0.0_f64;
                    let mut s_scale = 0.0_f64;
                    let mut s_cp = 0.0_f64;
                    let mut s_cn = 0.0_f64;
                    let mut s_w = 0.0_f64;
                    for (((slot, &w), &lo), &hi) in sub
                        .iter_mut()
                        .zip(ws.iter())
                        .zip(lo_sub.iter())
                        .zip(hi_sub.iter())
                    {
                        let v = *slot;
                        let c = v.clamp(lo, hi);
                        *slot = c;
                        s_dm += w * if is_ref_mass { c } else { v - c };
                        s_scale += w * v.abs().max(c.abs());
                        s_w += w;
                        if hi_fin {
                            s_cp += w * (hi - c).max(0.0);
                        }
                        if lo_fin {
                            s_cn += w * (c - lo).max(0.0);
                        }
                    }
                    st.mass_or_dm.add(s_dm);
                    st.scale.add(s_scale);
                    if hi_fin {
                        sum_cap(&mut st.cap_pos, s_cp);
                    } else {
                        st.cap_pos = f64::INFINITY;
                        st.w_unb_pos += s_w;
                    }
                    if lo_fin {
                        sum_cap(&mut st.cap_neg, s_cn);
                    } else {
                        st.cap_neg = f64::INFINITY;
                        st.w_unb_neg += s_w;
                    }
                    continue;
                }
            }
            for (k, slot) in sub.iter_mut().enumerate() {
                let j = sub_base + k;
                let v = *slot;
                let w = weights.get(j);
                let (lo, hi) = bounds.get(j);
                if !is_active_cell(v, w, lo, hi) {
                    continue;
                }
                let clipped = v.clamp(lo, hi);
                *slot = clipped;
                if is_ref_mass {
                    st.mass_or_dm.add(w * clipped);
                } else {
                    st.mass_or_dm.add(w * (v - clipped));
                }
                st.scale.add(w * v.abs().max(clipped.abs()));
                if hi.is_finite() {
                    sum_cap(&mut st.cap_pos, w * (hi - clipped).max(0.0));
                } else {
                    st.cap_pos = f64::INFINITY;
                    st.w_unb_pos += w;
                }
                if lo.is_finite() {
                    sum_cap(&mut st.cap_neg, w * (clipped - lo).max(0.0));
                } else {
                    st.cap_neg = f64::INFINITY;
                    st.w_unb_neg += w;
                }
            }
        }
        st
    };

    let stats = if par && should_parallelize(n) {
        let tile = target_tile_size();
        let mut partials: Vec<ClipStats> = (0..n.div_ceil(tile))
            .map(|_| ClipStats::default())
            .collect();
        let jobs: Vec<_> = values
            .chunks_mut(tile)
            .zip(partials.iter_mut())
            .enumerate()
            .collect();
        par_for_each_vec(jobs, true, |(c_idx, (chunk, dst))| {
            *dst = reduce_slice(c_idx * tile, chunk);
        });
        partials
            .into_iter()
            .fold(ClipStats::default(), ClipStats::merge)
    } else {
        reduce_slice(0, values)
    };

    let dm = match target_mass {
        Some(m_ref) => m_ref - stats.mass_or_dm.finish(),
        None => stats.mass_or_dm.finish(),
    };
    let scale = stats.scale.finish().max(1.0e-300);
    let cp = if stats.cap_pos.is_infinite() {
        f64::INFINITY
    } else {
        stats.cap_pos
    };
    let cn = if stats.cap_neg.is_infinite() {
        f64::INFINITY
    } else {
        stats.cap_neg
    };
    let unb_w = if dm >= 0.0 {
        stats.w_unb_pos
    } else {
        stats.w_unb_neg
    };
    (dm, cp, cn, scale, unb_w)
}

#[derive(Clone, Copy, Default)]
struct PassStats {
    applied: NeumaierSum,
    cap_pos: f64,
    cap_neg: f64,
    w_unb_pos: f64,
    w_unb_neg: f64,
}

impl PassStats {
    fn merge(self, other: Self) -> Self {
        let mut cp = self.cap_pos;
        sum_cap(&mut cp, other.cap_pos);
        let mut cn = self.cap_neg;
        sum_cap(&mut cn, other.cap_neg);
        Self {
            applied: self.applied.merge(other.applied),
            cap_pos: cp,
            cap_neg: cn,
            w_unb_pos: self.w_unb_pos + other.w_unb_pos,
            w_unb_neg: self.w_unb_neg + other.w_unb_neg,
        }
    }
}

fn caas_apply_dir_pass(
    values: &mut [f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    alpha: f64,
    unbounded_shift: Option<f64>,
    is_pos: bool,
    par: bool,
) -> PassStats {
    let n = values.len();
    let subtile = runtime_config::fct_l1_subtile().max(1);
    let run_chunk = |base: usize, vals: &mut [f64]| -> PassStats {
        let mut st = PassStats::default();
        let mut scratch = SubtileScratch::new(subtile, matches!(weights, WeightSlice::Uniform));
        let (lo_buf, hi_buf, ones_buf) = scratch.buffers();
        let mut off = 0_usize;
        for sub in vals.chunks_mut(subtile) {
            let sub_len = sub.len();
            let sub_base = base + off;
            off += sub_len;
            if unbounded_shift.is_none()
                && sub.iter().all(|v| v.is_finite())
                && weights.all_valid_subtile(sub_base, sub_len)
            {
                if let Some((lo_sub, hi_sub, _, _)) =
                    bounds.resolve_subtile(sub_base, sub_len, true, lo_buf, hi_buf)
                {
                    let ws = weights.subtile(sub_base, sub_len, ones_buf);
                    let mut s_app = 0.0_f64;
                    let mut s_cp = 0.0_f64;
                    let mut s_cn = 0.0_f64;
                    for (((slot, &w), &lo), &hi) in sub
                        .iter_mut()
                        .zip(ws.iter())
                        .zip(lo_sub.iter())
                        .zip(hi_sub.iter())
                    {
                        let old_v = *slot;
                        let new_v = if is_pos {
                            if alpha >= 1.0 {
                                hi
                            } else {
                                (old_v + alpha * (hi - old_v)).clamp(lo, hi)
                            }
                        } else if alpha >= 1.0 {
                            lo
                        } else {
                            (old_v - alpha * (old_v - lo)).clamp(lo, hi)
                        };
                        *slot = new_v;
                        s_app += w * if is_pos { new_v - old_v } else { old_v - new_v };
                        s_cp += w * (hi - new_v).max(0.0);
                        s_cn += w * (new_v - lo).max(0.0);
                    }
                    st.applied.add(s_app);
                    sum_cap(&mut st.cap_pos, s_cp);
                    sum_cap(&mut st.cap_neg, s_cn);
                    continue;
                }
            }
            for (k, slot) in sub.iter_mut().enumerate() {
                let j = sub_base + k;
                let old_v = *slot;
                let w = weights.get(j);
                let (lo, hi) = bounds.get(j);
                if !is_active_cell(old_v, w, lo, hi) {
                    continue;
                }
                let new_v = if is_pos {
                    match unbounded_shift {
                        Some(shift) if !hi.is_finite() => (old_v + shift).clamp(lo, hi),
                        Some(_) => old_v,
                        None if alpha >= 1.0 => hi,
                        None => (old_v + alpha * (hi - old_v)).clamp(lo, hi),
                    }
                } else {
                    match unbounded_shift {
                        Some(shift) if !lo.is_finite() => (old_v - shift).clamp(lo, hi),
                        Some(_) => old_v,
                        None if alpha >= 1.0 => lo,
                        None => (old_v - alpha * (old_v - lo)).clamp(lo, hi),
                    }
                };
                *slot = new_v;
                let d_app = if is_pos { new_v - old_v } else { old_v - new_v };
                st.applied.add(w * d_app);
                if hi.is_finite() {
                    sum_cap(&mut st.cap_pos, w * (hi - new_v).max(0.0));
                } else {
                    st.cap_pos = f64::INFINITY;
                    st.w_unb_pos += w;
                }
                if lo.is_finite() {
                    sum_cap(&mut st.cap_neg, w * (new_v - lo).max(0.0));
                } else {
                    st.cap_neg = f64::INFINITY;
                    st.w_unb_neg += w;
                }
            }
        }
        st
    };
    if par && should_parallelize(n) {
        let tile = target_tile_size();
        let mut partials: Vec<PassStats> = (0..n.div_ceil(tile))
            .map(|_| PassStats::default())
            .collect();
        let jobs: Vec<_> = values
            .chunks_mut(tile)
            .zip(partials.iter_mut())
            .enumerate()
            .collect();
        par_for_each_vec(jobs, true, |(c_idx, (chunk, dst))| {
            *dst = run_chunk(c_idx * tile, chunk);
        });
        partials
            .into_iter()
            .fold(PassStats::default(), PassStats::merge)
    } else {
        run_chunk(0, values)
    }
}

fn set_active_to_bound(
    values: &mut [f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    to_upper: bool,
    par: bool,
) {
    let n = values.len();
    let run_chunk = |base: usize, vals: &mut [f64]| {
        for (k, slot) in vals.iter_mut().enumerate() {
            let j = base + k;
            let v = *slot;
            let w = weights.get(j);
            let (lo, hi) = bounds.get(j);
            if is_active_cell(v, w, lo, hi) {
                let target = if to_upper { hi } else { lo };
                if target.is_finite() {
                    *slot = target;
                }
            }
        }
    };
    if par && should_parallelize(n) {
        let tile = target_tile_size();
        par_chunks_mut(values, tile, true, |start, chunk| run_chunk(start, chunk));
    } else {
        run_chunk(0, values);
    }
}

#[allow(clippy::too_many_arguments)]
fn caas_polish_loop(
    values: &mut [f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    mut dm: f64,
    mut cap_pos: f64,
    mut cap_neg: f64,
    mass_scale: f64,
    mut unb_w: f64,
    par: bool,
) {
    let eps_tol = 4.0 * f64::EPSILON * mass_scale;
    for _pass in 0..4 {
        if dm == 0.0 || dm.abs() <= eps_tol {
            break;
        }
        if dm > 0.0 {
            if cap_pos <= 0.0 {
                break;
            }
            if cap_pos.is_infinite() {
                if unb_w <= 0.0 {
                    break;
                }
                let st =
                    caas_apply_dir_pass(values, weights, bounds, 0.0, Some(dm / unb_w), true, par);
                let applied = st.applied.finish();
                if applied == 0.0 {
                    break;
                }
                dm -= applied;
                cap_pos = st.cap_pos;
                cap_neg = st.cap_neg;
                unb_w = if dm >= 0.0 {
                    st.w_unb_pos
                } else {
                    st.w_unb_neg
                };
            } else if dm >= cap_pos {
                set_active_to_bound(values, weights, bounds, true, par);
                break;
            } else {
                let alpha = (dm / cap_pos).clamp(0.0, 1.0);
                let st = caas_apply_dir_pass(values, weights, bounds, alpha, None, true, par);
                let applied = st.applied.finish();
                if applied == 0.0 {
                    break;
                }
                dm -= applied;
                cap_pos = st.cap_pos;
                cap_neg = st.cap_neg;
                unb_w = if dm >= 0.0 {
                    st.w_unb_pos
                } else {
                    st.w_unb_neg
                };
            }
        } else {
            let need = -dm;
            if cap_neg <= 0.0 {
                break;
            }
            if cap_neg.is_infinite() {
                if unb_w <= 0.0 {
                    break;
                }
                let st = caas_apply_dir_pass(
                    values,
                    weights,
                    bounds,
                    0.0,
                    Some(need / unb_w),
                    false,
                    par,
                );
                let applied = st.applied.finish();
                if applied == 0.0 {
                    break;
                }
                dm += applied;
                cap_pos = st.cap_pos;
                cap_neg = st.cap_neg;
                unb_w = if dm >= 0.0 {
                    st.w_unb_pos
                } else {
                    st.w_unb_neg
                };
            } else if need >= cap_neg {
                set_active_to_bound(values, weights, bounds, false, par);
                break;
            } else {
                let alpha = (need / cap_neg).clamp(0.0, 1.0);
                let st = caas_apply_dir_pass(values, weights, bounds, alpha, None, false, par);
                let applied = st.applied.finish();
                if applied == 0.0 {
                    break;
                }
                dm += applied;
                cap_pos = st.cap_pos;
                cap_neg = st.cap_neg;
                unb_w = if dm >= 0.0 {
                    st.w_unb_pos
                } else {
                    st.w_unb_neg
                };
            }
        }
    }
}

/// Apply CAAS (Clip-And-Assured-Sum, Bradley et al. 2019) in-place over `values` (`f64`).
fn caas_redistribute_in_place(
    values: &mut [f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    target_mass: Option<f64>,
    par: bool,
) {
    let (dm, cap_pos, cap_neg, mass_scale, unb_w) =
        caas_clip_and_measure(values, weights, bounds, target_mass, par);
    caas_polish_loop(
        values, weights, bounds, dm, cap_pos, cap_neg, mass_scale, unb_w, par,
    );
}

#[inline]
fn any_active_out_of_bounds(
    values: &[f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    par: bool,
) -> bool {
    let check_chunk = |base: usize, vals: &[f64]| -> bool {
        for (k, &v) in vals.iter().enumerate() {
            let j = base + k;
            let w = weights.get(j);
            let (lo, hi) = bounds.get(j);
            if is_active_cell(v, w, lo, hi) && (v < lo || v > hi) {
                return true;
            }
        }
        false
    };
    if par && should_parallelize(values.len()) {
        let tile = target_tile_size();
        par_any_range(values.len(), tile, true, |start, end| {
            check_chunk(start, &values[start..end])
        })
    } else {
        check_chunk(0, values)
    }
}

/// Apply balanced Zalesak (1979) Flux-Corrected Transport (FCT) between monotone `f_lo` and
/// high-order `f_hi`, overwriting `f_hi` with `f_lim` such that `lo <= f_lim <= hi` and
/// `sum(w_j * (f_lim - f_lo)) == 0` (`< 1e-14`).
fn fct_limit_in_place(
    f_lo: &mut [f64],
    f_hi: &mut [f64],
    weights: WeightSlice<'_>,
    bounds: BoundSlice<'_>,
    target_mass: Option<f64>,
    par: bool,
) {
    let n = f_hi.len();
    if target_mass.is_some() || any_active_out_of_bounds(f_lo, weights, bounds, par) {
        caas_redistribute_in_place(f_lo, weights, bounds, target_mass, par);
    }

    #[derive(Clone, Copy, Default)]
    struct FctFluxSums {
        p_pos: NeumaierSum,
        p_neg: NeumaierSum,
        scale: NeumaierSum,
    }

    impl FctFluxSums {
        fn merge(self, other: Self) -> Self {
            Self {
                p_pos: self.p_pos.merge(other.p_pos),
                p_neg: self.p_neg.merge(other.p_neg),
                scale: self.scale.merge(other.scale),
            }
        }
    }

    let subtile = runtime_config::fct_l1_subtile().max(1);
    let reduce_flux = |base: usize, lo_c: &[f64], hi_c: &[f64]| -> FctFluxSums {
        let mut s = FctFluxSums::default();
        let mut scratch = SubtileScratch::new(subtile, matches!(weights, WeightSlice::Uniform));
        let (lo_buf, hi_buf, ones_buf) = scratch.buffers();
        let mut off = 0_usize;
        for (lo_sub, hi_sub) in lo_c.chunks(subtile).zip(hi_c.chunks(subtile)) {
            let sub_len = lo_sub.len();
            let sub_base = base + off;
            off += sub_len;
            if lo_sub.iter().all(|v| v.is_finite())
                && hi_sub.iter().all(|v| v.is_finite())
                && weights.all_valid_subtile(sub_base, sub_len)
            {
                if let Some((lb, hb, _, _)) =
                    bounds.resolve_subtile(sub_base, sub_len, false, lo_buf, hi_buf)
                {
                    let ws = weights.subtile(sub_base, sub_len, ones_buf);
                    let mut sp = 0.0_f64;
                    let mut sn = 0.0_f64;
                    let mut sc = 0.0_f64;
                    for ((((&v_lo, &v_hi), &w), &lo), &hi) in lo_sub
                        .iter()
                        .zip(hi_sub.iter())
                        .zip(ws.iter())
                        .zip(lb.iter())
                        .zip(hb.iter())
                    {
                        sc += w * v_lo.abs().max(v_hi.abs());
                        let delta = v_hi - v_lo;
                        sp += w * delta.max(0.0).min((hi - v_lo).max(0.0));
                        sn += w * (-delta).max(0.0).min((v_lo - lo).max(0.0));
                    }
                    s.p_pos.add(sp);
                    s.p_neg.add(sn);
                    s.scale.add(sc);
                    continue;
                }
            }
            for (k, (&v_lo, &v_hi)) in lo_sub.iter().zip(hi_sub.iter()).enumerate() {
                let j = sub_base + k;
                let w = weights.get(j);
                let (lo, hi) = bounds.get(j);
                if !is_active_cell(v_lo, w, lo, hi) || !v_hi.is_finite() {
                    continue;
                }
                s.scale.add(w * v_lo.abs().max(v_hi.abs()));
                let delta = v_hi - v_lo;
                if delta > 0.0 {
                    let q_pos = (hi - v_lo).max(0.0);
                    s.p_pos.add(w * delta.min(q_pos));
                } else if delta < 0.0 {
                    let q_neg = (v_lo - lo).max(0.0);
                    s.p_neg.add(w * (-delta).min(q_neg));
                }
            }
        }
        s
    };

    let sums = if par && should_parallelize(n) {
        let tile = target_tile_size();
        let nchunks = n.div_ceil(tile);
        par_map_collect(nchunks, 1, true, |c_idx| {
            let base = c_idx * tile;
            let end = (base + tile).min(n);
            reduce_flux(base, &f_lo[base..end], &f_hi[base..end])
        })
        .into_iter()
        .fold(FctFluxSums::default(), FctFluxSums::merge)
    } else {
        reduce_flux(0, f_lo, f_hi)
    };

    let p_pos_val = sums.p_pos.finish();
    let p_neg_val = sums.p_neg.finish();
    let mass_scale = sums.scale.finish().max(1.0e-300);

    let (s_pos, s_neg) = if p_pos_val <= 0.0 || p_neg_val <= 0.0 {
        (0.0, 0.0)
    } else if p_pos_val > p_neg_val {
        ((p_neg_val / p_pos_val).clamp(0.0, 1.0), 1.0)
    } else {
        (1.0, (p_pos_val / p_neg_val).clamp(0.0, 1.0))
    };

    #[derive(Clone, Copy, Default)]
    struct FctApplyStats {
        dm: NeumaierSum,
        cap_pos: f64,
        cap_neg: f64,
        w_unb_pos: f64,
        w_unb_neg: f64,
    }

    impl FctApplyStats {
        fn merge(self, other: Self) -> Self {
            let mut cp = self.cap_pos;
            sum_cap(&mut cp, other.cap_pos);
            let mut cn = self.cap_neg;
            sum_cap(&mut cn, other.cap_neg);
            Self {
                dm: self.dm.merge(other.dm),
                cap_pos: cp,
                cap_neg: cn,
                w_unb_pos: self.w_unb_pos + other.w_unb_pos,
                w_unb_neg: self.w_unb_neg + other.w_unb_neg,
            }
        }
    }

    let apply_flux = |base: usize, lo_c: &[f64], hi_c: &mut [f64]| -> FctApplyStats {
        let mut st = FctApplyStats::default();
        let mut scratch = SubtileScratch::new(subtile, matches!(weights, WeightSlice::Uniform));
        let (lo_buf, hi_buf, ones_buf) = scratch.buffers();
        let mut off = 0_usize;
        for (lo_sub, hi_sub) in lo_c.chunks(subtile).zip(hi_c.chunks_mut(subtile)) {
            let sub_len = lo_sub.len();
            let sub_base = base + off;
            off += sub_len;
            if lo_sub.iter().all(|v| v.is_finite())
                && hi_sub.iter().all(|v| v.is_finite())
                && weights.all_valid_subtile(sub_base, sub_len)
            {
                if let Some((lb, hb, _, _)) =
                    bounds.resolve_subtile(sub_base, sub_len, true, lo_buf, hi_buf)
                {
                    let ws = weights.subtile(sub_base, sub_len, ones_buf);
                    let mut s_dm = 0.0_f64;
                    let mut s_cp = 0.0_f64;
                    let mut s_cn = 0.0_f64;
                    for ((((&v_lo, slot), &w), &lo), &hi) in lo_sub
                        .iter()
                        .zip(hi_sub.iter_mut())
                        .zip(ws.iter())
                        .zip(lb.iter())
                        .zip(hb.iter())
                    {
                        let delta = *slot - v_lo;
                        let d_lim = s_pos * delta.max(0.0).min((hi - v_lo).max(0.0))
                            - s_neg * (-delta).max(0.0).min((v_lo - lo).max(0.0));
                        let v_new = (v_lo + d_lim).clamp(lo, hi);
                        *slot = v_new;
                        s_dm += w * (v_lo - v_new);
                        s_cp += w * (hi - v_new).max(0.0);
                        s_cn += w * (v_new - lo).max(0.0);
                    }
                    st.dm.add(s_dm);
                    sum_cap(&mut st.cap_pos, s_cp);
                    sum_cap(&mut st.cap_neg, s_cn);
                    continue;
                }
            }
            for (k, (&v_lo, v_hi_slot)) in lo_sub.iter().zip(hi_sub.iter_mut()).enumerate() {
                let j = sub_base + k;
                let v_hi = *v_hi_slot;
                let w = weights.get(j);
                let (lo, hi) = bounds.get(j);
                if !is_active_cell(v_lo, w, lo, hi) || !v_hi.is_finite() {
                    continue;
                }
                let delta = v_hi - v_lo;
                let d_lim = if delta > 0.0 {
                    s_pos * delta.min((hi - v_lo).max(0.0))
                } else if delta < 0.0 {
                    -s_neg * (-delta).min((v_lo - lo).max(0.0))
                } else {
                    0.0
                };
                let v_new = (v_lo + d_lim).clamp(lo, hi);
                *v_hi_slot = v_new;
                st.dm.add(w * (v_lo - v_new));
                if hi.is_finite() {
                    sum_cap(&mut st.cap_pos, w * (hi - v_new).max(0.0));
                } else {
                    st.cap_pos = f64::INFINITY;
                    st.w_unb_pos += w;
                }
                if lo.is_finite() {
                    sum_cap(&mut st.cap_neg, w * (v_new - lo).max(0.0));
                } else {
                    st.cap_neg = f64::INFINITY;
                    st.w_unb_neg += w;
                }
            }
        }
        st
    };

    let post = if par && should_parallelize(n) {
        let tile = target_tile_size();
        let mut partials: Vec<FctApplyStats> = (0..n.div_ceil(tile))
            .map(|_| FctApplyStats::default())
            .collect();
        let jobs: Vec<_> = f_hi
            .chunks_mut(tile)
            .zip(partials.iter_mut())
            .enumerate()
            .collect();
        par_for_each_vec(jobs, true, |(c_idx, (hi_c, dst))| {
            let base = c_idx * tile;
            let end = base + hi_c.len();
            *dst = apply_flux(base, &f_lo[base..end], hi_c);
        });
        partials
            .into_iter()
            .fold(FctApplyStats::default(), FctApplyStats::merge)
    } else {
        apply_flux(0, f_lo, f_hi)
    };

    let dm = post.dm.finish();
    let unb_w = if dm >= 0.0 {
        post.w_unb_pos
    } else {
        post.w_unb_neg
    };
    caas_polish_loop(
        f_hi,
        weights,
        bounds,
        dm,
        post.cap_pos,
        post.cap_neg,
        mass_scale,
        unb_w,
        par,
    );
}

// ============================================================================
// Exact Overlap-Stencil Local Extrema Extraction (Zero CSR Materialization)
// ============================================================================

struct SepMinMaxZonalCache {
    keys: [Option<(usize, u32)>; 2],
    last_used: [u64; 2],
    clock: u64,
    z_min: [Vec<f64>; 2],
    z_max: [Vec<f64>; 2],
}

impl SepMinMaxZonalCache {
    fn new(max_nt: usize) -> Self {
        Self {
            keys: [None; 2],
            last_used: [0; 2],
            clock: 0,
            z_min: [vec![f64::INFINITY; max_nt], vec![f64::INFINITY; max_nt]],
            z_max: [
                vec![f64::NEG_INFINITY; max_nt],
                vec![f64::NEG_INFINITY; max_nt],
            ],
        }
    }

    #[inline]
    fn get_or_compute(
        &mut self,
        src_row_idx: usize,
        src_row: &[f64],
        src_mask_row: Option<&[bool]>,
        lon_table_idx: u32,
        table: &LonOverlapTable,
    ) -> (&[f64], &[f64]) {
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        let key = (src_row_idx, lon_table_idx);
        let nt = table.n_tgt_cols;

        if let Some(s) = self.keys.iter().position(|k| *k == Some(key)) {
            self.last_used[s] = now;
            return (&self.z_min[s][..nt], &self.z_max[s][..nt]);
        }

        let slot = usize::from(self.last_used[0] > self.last_used[1]);
        self.keys[slot] = Some(key);
        self.last_used[slot] = now;

        let z_min = &mut self.z_min[slot][..nt];
        let z_max = &mut self.z_max[slot][..nt];
        let row_valid = src_mask_row.is_none() && src_row.iter().all(|v| v.is_finite());

        match &table.kind {
            LonTableKind::Identity => {
                if row_valid {
                    z_min.copy_from_slice(&src_row[..nt]);
                    z_max.copy_from_slice(&src_row[..nt]);
                } else {
                    for ct in 0..nt {
                        let (ok, v) = sep_cell_valid_val(src_row, src_mask_row, ct);
                        if ok {
                            z_min[ct] = v;
                            z_max[ct] = v;
                        } else {
                            z_min[ct] = f64::INFINITY;
                            z_max[ct] = f64::NEG_INFINITY;
                        }
                    }
                }
            }
            LonTableKind::TwoTap { c0, c1, w0, w1 } => {
                if row_valid {
                    for ct in 0..nt {
                        let v0 = src_row[c0[ct] as usize];
                        if w1[ct] > 0.0 {
                            let v1 = src_row[c1[ct] as usize];
                            z_min[ct] = v0.min(v1);
                            z_max[ct] = v0.max(v1);
                        } else {
                            z_min[ct] = v0;
                            z_max[ct] = v0;
                        }
                    }
                } else {
                    for ct in 0..nt {
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        if w0[ct] > 0.0 {
                            let (ok, v) =
                                sep_cell_valid_val(src_row, src_mask_row, c0[ct] as usize);
                            if ok {
                                mn = mn.min(v);
                                mx = mx.max(v);
                            }
                        }
                        if w1[ct] > 0.0 {
                            let (ok, v) =
                                sep_cell_valid_val(src_row, src_mask_row, c1[ct] as usize);
                            if ok {
                                mn = mn.min(v);
                                mx = mx.max(v);
                            }
                        }
                        z_min[ct] = mn;
                        z_max[ct] = mx;
                    }
                }
            }
            LonTableKind::Csr {
                col_ptr,
                src_col,
                w_lon,
                ..
            } => {
                if row_valid {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        for k in start..end {
                            if w_lon[k] > 0.0 {
                                let v = src_row[src_col[k] as usize];
                                mn = mn.min(v);
                                mx = mx.max(v);
                            }
                        }
                        z_min[ct] = mn;
                        z_max[ct] = mx;
                    }
                } else {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        for k in start..end {
                            if w_lon[k] > 0.0 {
                                let (ok, v) =
                                    sep_cell_valid_val(src_row, src_mask_row, src_col[k] as usize);
                                if ok {
                                    mn = mn.min(v);
                                    mx = mx.max(v);
                                }
                            }
                        }
                        z_min[ct] = mn;
                        z_max[ct] = mx;
                    }
                }
            }
        }

        (&self.z_min[slot][..nt], &self.z_max[slot][..nt])
    }
}

struct SepMinMaxScratch {
    cache: SepMinMaxZonalCache,
    lo_buf: Vec<f64>,
    hi_buf: Vec<f64>,
}

impl SepMinMaxScratch {
    fn new(max_nt: usize) -> Self {
        Self {
            cache: SepMinMaxZonalCache::new(max_nt),
            lo_buf: vec![f64::INFINITY; max_nt],
            hi_buf: vec![f64::NEG_INFINITY; max_nt],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_separable_extrema_row(
    src: &[f64],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable],
    row: &SepLatTargetRow,
    lo_row: &mut [f64],
    hi_row: &mut [f64],
    min_val: Option<f64>,
    max_val: Option<f64>,
    scratch: &mut SepMinMaxScratch,
) {
    let nt = row.n_tgt_cols;
    if row.overlaps.is_empty() || row.dz_cov <= 0.0 {
        lo_row.fill(f64::NAN);
        hi_row.fill(f64::NAN);
        return;
    }

    let lo_b = &mut scratch.lo_buf[..nt];
    let hi_b = &mut scratch.hi_buf[..nt];
    lo_b.fill(f64::INFINITY);
    hi_b.fill(f64::NEG_INFINITY);

    for &(rs, s_off, s_n, dz_ov, tab_idx) in &row.overlaps {
        if dz_ov <= 0.0 {
            continue;
        }
        let s_row = &src[s_off..s_off + s_n];
        let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
        let (z_min, z_max) =
            scratch
                .cache
                .get_or_compute(rs, s_row, m_row, tab_idx, &lon_tables[tab_idx as usize]);
        for ct in 0..nt {
            if z_min[ct] < lo_b[ct] {
                lo_b[ct] = z_min[ct];
            }
            if z_max[ct] > hi_b[ct] {
                hi_b[ct] = z_max[ct];
            }
        }
    }

    for ct in 0..nt {
        let dst = if row.tgt_lon_reversed {
            nt - 1 - ct
        } else {
            ct
        };
        if lo_b[ct] <= hi_b[ct] {
            let (lo, hi) = intersect_bounds(lo_b[ct], hi_b[ct], min_val, max_val);
            lo_row[dst] = lo;
            hi_row[dst] = hi;
        } else {
            lo_row[dst] = f64::NAN;
            hi_row[dst] = f64::NAN;
        }
    }
}

type PairChunkFn<'a> = &'a (dyn Fn(usize, &mut [f64], &mut [f64]) + Sync);

fn run_pair_tiles(
    lo_out: &mut [f64],
    hi_out: &mut [f64],
    do_par: bool,
    run_chunk: PairChunkFn<'_>,
) {
    if do_par {
        let tile = target_tile_size();
        par_chunks_mut_2(lo_out, hi_out, tile, true, |base, lc, hc| {
            run_chunk(base, lc, hc);
        });
    } else {
        run_chunk(0, lo_out, hi_out);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_hp_target_rings_pair(
    t_hp: fullpos_core::HealpixGridSpec,
    lo_out: &mut [f64],
    hi_out: &mut [f64],
    par: bool,
    f: PairChunkFn<'_>,
) {
    if par && should_parallelize(t_hp.npoints) && t_hp.nrings > CONSERVATIVE_STRIP_ROWS {
        let mut ring_pairs: Vec<(&mut [f64], &mut [f64])> = Vec::with_capacity(t_hp.nrings);
        let mut rem_lo = lo_out;
        let mut rem_hi = hi_out;
        for j in 0..t_hp.nrings {
            let nl = t_hp.ring_nlon(j);
            let (hl, tl) = rem_lo.split_at_mut(nl);
            let (hh, th) = rem_hi.split_at_mut(nl);
            ring_pairs.push((hl, hh));
            rem_lo = tl;
            rem_hi = th;
        }
        par_chunks_mut(
            &mut ring_pairs,
            CONSERVATIVE_STRIP_ROWS,
            true,
            |base_j, chunk| {
                for (ly, (rl, rh)) in chunk.iter_mut().enumerate() {
                    f(base_j + ly, rl, rh);
                }
            },
        );
    } else {
        let mut rem_lo = lo_out;
        let mut rem_hi = hi_out;
        for j in 0..t_hp.nrings {
            let nl = t_hp.ring_nlon(j);
            let (rl, tl) = rem_lo.split_at_mut(nl);
            let (rh, th) = rem_hi.split_at_mut(nl);
            f(j, rl, rh);
            rem_lo = tl;
            rem_hi = th;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_quadtree_extrema_into(
    mode: &QuadtreeMode,
    src: &[f64],
    src_mask: Option<&[bool]>,
    lo_out: &mut [f64],
    hi_out: &mut [f64],
    min_val: Option<f64>,
    max_val: Option<f64>,
    par: bool,
) {
    let valid_val = |idx: usize| -> Option<f64> {
        if src_mask.is_some_and(|m| !m[idx]) {
            return None;
        }
        let v = src[idx];
        if v.is_finite() {
            Some(v)
        } else {
            None
        }
    };
    let write_pair = |v_opt: Option<f64>, lo_s: &mut f64, hi_s: &mut f64| match v_opt {
        Some(v) => {
            let (lo, hi) = intersect_bounds(v, v, min_val, max_val);
            *lo_s = lo;
            *hi_s = hi;
        }
        None => {
            *lo_s = f64::NAN;
            *hi_s = f64::NAN;
        }
    };

    match mode {
        QuadtreeMode::SameNside {
            src: s_hp,
            tgt: t_hp,
        } => {
            let do_par = par && should_parallelize(t_hp.npoints);
            match (s_hp.order, t_hp.order) {
                (HealpixOrder::Ring, HealpixOrder::Ring)
                | (HealpixOrder::Nested, HealpixOrder::Nested) => {
                    run_pair_tiles(lo_out, hi_out, do_par, &|base, lo_c, hi_c| {
                        for k in 0..lo_c.len() {
                            write_pair(valid_val(base + k), &mut lo_c[k], &mut hi_c[k]);
                        }
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Nested) => {
                    run_pair_tiles(lo_out, hi_out, do_par, &|base, lo_c, hi_c| {
                        for k in 0..lo_c.len() {
                            let s_idx = s_hp.nest_to_ring(base + k);
                            write_pair(valid_val(s_idx), &mut lo_c[k], &mut hi_c[k]);
                        }
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring) => {
                    let k_shift = s_hp.nside.trailing_zeros();
                    apply_hp_target_rings_pair(*t_hp, lo_out, hi_out, par, &|j_ring, rl, rh| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, ix, iy| {
                            let s_idx = hp_fij_to_nest(f, ix, iy, k_shift);
                            write_pair(valid_val(s_idx), &mut rl[k_lon], &mut rh[k_lon]);
                        });
                    });
                }
            }
        }
        QuadtreeMode::Refine {
            src: s_hp,
            tgt: t_hp,
            shift,
        } => {
            let lr = shift / 2;
            let do_par = par && should_parallelize(t_hp.npoints);
            match (s_hp.order, t_hp.order) {
                (HealpixOrder::Nested, HealpixOrder::Nested) => {
                    run_pair_tiles(lo_out, hi_out, do_par, &|base, lo_c, hi_c| {
                        for k in 0..lo_c.len() {
                            write_pair(valid_val((base + k) >> *shift), &mut lo_c[k], &mut hi_c[k]);
                        }
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Nested) => {
                    run_pair_tiles(lo_out, hi_out, do_par, &|base, lo_c, hi_c| {
                        for k in 0..lo_c.len() {
                            let s_idx = s_hp.nest_to_ring((base + k) >> *shift);
                            write_pair(valid_val(s_idx), &mut lo_c[k], &mut hi_c[k]);
                        }
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring) => {
                    let s_k = s_hp.nside.trailing_zeros();
                    apply_hp_target_rings_pair(*t_hp, lo_out, hi_out, par, &|j_ring, rl, rh| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let s_idx = hp_fij_to_nest(f, tx >> lr, ty >> lr, s_k);
                            write_pair(valid_val(s_idx), &mut rl[k_lon], &mut rh[k_lon]);
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Ring) => {
                    apply_hp_target_rings_pair(*t_hp, lo_out, hi_out, par, &|j_ring, rl, rh| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let s_idx = hp_fij_to_ring(*s_hp, f, tx >> lr, ty >> lr);
                            write_pair(valid_val(s_idx), &mut rl[k_lon], &mut rh[k_lon]);
                        });
                    });
                }
            }
        }
        QuadtreeMode::Coarsen {
            src: s_hp,
            tgt: t_hp,
            shift,
        } => {
            let lr = shift / 2;
            let ratio = 1_usize << lr;
            let n_children = 1_usize << shift;
            let do_par = par && should_parallelize(t_hp.npoints);

            let finish_minmax = |mn: f64, mx: f64, lo_s: &mut f64, hi_s: &mut f64| {
                if mn <= mx {
                    let (lo, hi) = intersect_bounds(mn, mx, min_val, max_val);
                    *lo_s = lo;
                    *hi_s = hi;
                } else {
                    *lo_s = f64::NAN;
                    *hi_s = f64::NAN;
                }
            };
            let slice_minmax = |c0: usize| -> (f64, f64) {
                let mut mn = f64::INFINITY;
                let mut mx = f64::NEG_INFINITY;
                for s_idx in c0..c0 + n_children {
                    if let Some(v) = valid_val(s_idx) {
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
                (mn, mx)
            };
            let ring_block_minmax = |f: usize, tx: usize, ty: usize| -> (f64, f64) {
                let sx0 = tx << lr;
                let sy0 = ty << lr;
                let mut mn = f64::INFINITY;
                let mut mx = f64::NEG_INFINITY;
                for sy in sy0..sy0 + ratio {
                    for sx in sx0..sx0 + ratio {
                        let s_idx = hp_fij_to_ring(*s_hp, f, sx, sy);
                        if let Some(v) = valid_val(s_idx) {
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                    }
                }
                (mn, mx)
            };

            match (s_hp.order, t_hp.order) {
                (HealpixOrder::Nested, HealpixOrder::Nested) => {
                    run_pair_tiles(lo_out, hi_out, do_par, &|base, lo_c, hi_c| {
                        for k in 0..lo_c.len() {
                            let (mn, mx) = slice_minmax((base + k) << *shift);
                            finish_minmax(mn, mx, &mut lo_c[k], &mut hi_c[k]);
                        }
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring) => {
                    let t_k = t_hp.nside.trailing_zeros();
                    apply_hp_target_rings_pair(*t_hp, lo_out, hi_out, par, &|j_ring, rl, rh| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let p_nest = hp_fij_to_nest(f, tx, ty, t_k);
                            let (mn, mx) = slice_minmax(p_nest << *shift);
                            finish_minmax(mn, mx, &mut rl[k_lon], &mut rh[k_lon]);
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Ring) => {
                    apply_hp_target_rings_pair(*t_hp, lo_out, hi_out, par, &|j_ring, rl, rh| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let (mn, mx) = ring_block_minmax(f, tx, ty);
                            finish_minmax(mn, mx, &mut rl[k_lon], &mut rh[k_lon]);
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Nested) => {
                    let t_k = t_hp.nside.trailing_zeros();
                    run_pair_tiles(lo_out, hi_out, do_par, &|base, lo_c, hi_c| {
                        for k in 0..lo_c.len() {
                            let (f, tx, ty) = hp_nest_to_fij(base + k, t_k);
                            let (mn, mx) = ring_block_minmax(f, tx, ty);
                            finish_minmax(mn, mx, &mut lo_c[k], &mut hi_c[k]);
                        }
                    });
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_heaviest_local_extrema(
    plan: &ConservativePlan,
    src: &[f64],
    src_mask: Option<&[bool]>,
    lo_out: &mut [f64],
    hi_out: &mut [f64],
    min_val: Option<f64>,
    max_val: Option<f64>,
    par: bool,
) {
    let n_tgt = plan.n_tgt;
    let mut f_tmp = vec![0.0_f64; n_tgt];
    let mut scratch = plan.new_scratch();
    plan.apply_field_into_with_scratch(
        src,
        src_mask,
        &mut f_tmp,
        MissingValueMode::Heaviest,
        &mut scratch,
        par,
    );
    for j in 0..n_tgt {
        if f_tmp[j].is_finite() {
            let (lo, hi) = intersect_bounds(f_tmp[j], f_tmp[j], min_val, max_val);
            lo_out[j] = lo;
            hi_out[j] = hi;
        } else {
            lo_out[j] = f64::NAN;
            hi_out[j] = f64::NAN;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_local_extrema_into(
    plan: &ConservativePlan,
    src: &[f64],
    src_mask: Option<&[bool]>,
    lo_out: &mut [f64],
    hi_out: &mut [f64],
    missing_mode: MissingValueMode,
    min_val: Option<f64>,
    max_val: Option<f64>,
    par: bool,
) {
    let n_tgt = plan.n_tgt;
    debug_assert_eq!(lo_out.len(), n_tgt);
    debug_assert_eq!(hi_out.len(), n_tgt);
    if n_tgt == 0 {
        return;
    }

    match &plan.kernel {
        ConservativeKernel::SeparableRings {
            rows,
            lon_tables,
            max_tgt_cols,
            is_regular_tgt,
            tgt_nlon,
        } => {
            if missing_mode == MissingValueMode::Heaviest {
                compute_heaviest_local_extrema(
                    plan, src, src_mask, lo_out, hi_out, min_val, max_val, par,
                );
                return;
            }

            let par_strips =
                par && should_parallelize(n_tgt) && rows.len() > CONSERVATIVE_STRIP_ROWS;
            let rows_in_user_order =
                rows.len() <= 1 || rows[0].tgt_user_off < rows[rows.len() - 1].tgt_user_off;

            if par_strips && *is_regular_tgt && rows_in_user_order {
                let strip_elems = CONSERVATIVE_STRIP_ROWS * (*tgt_nlon);
                let jobs: Vec<_> = lo_out
                    .chunks_mut(strip_elems)
                    .zip(hi_out.chunks_mut(strip_elems))
                    .enumerate()
                    .collect();
                par_for_each_vec_with_scratch(
                    jobs,
                    true,
                    || SepMinMaxScratch::new(*max_tgt_cols),
                    |(strip_idx, (lo_strip, hi_strip)), scratch| {
                        let base_rt = strip_idx * CONSERVATIVE_STRIP_ROWS;
                        for (ly, (lo_row, hi_row)) in lo_strip
                            .chunks_exact_mut(*tgt_nlon)
                            .zip(hi_strip.chunks_exact_mut(*tgt_nlon))
                            .enumerate()
                        {
                            eval_separable_extrema_row(
                                src,
                                src_mask,
                                lon_tables,
                                &rows[base_rt + ly],
                                lo_row,
                                hi_row,
                                min_val,
                                max_val,
                                scratch,
                            );
                        }
                    },
                );
            } else if par_strips {
                let mut lo_rows: Vec<&mut [f64]> = Vec::with_capacity(rows.len());
                let mut hi_rows: Vec<&mut [f64]> = Vec::with_capacity(rows.len());
                if rows_in_user_order {
                    let mut rem_l = lo_out;
                    let mut rem_h = hi_out;
                    for r in rows {
                        let (hl, tl) = rem_l.split_at_mut(r.n_tgt_cols);
                        let (hh, th) = rem_h.split_at_mut(r.n_tgt_cols);
                        lo_rows.push(hl);
                        hi_rows.push(hh);
                        rem_l = tl;
                        rem_h = th;
                    }
                } else {
                    let mut rem_l = lo_out;
                    let mut rem_h = hi_out;
                    for r in rows.iter().rev() {
                        let (hl, tl) = rem_l.split_at_mut(r.n_tgt_cols);
                        let (hh, th) = rem_h.split_at_mut(r.n_tgt_cols);
                        lo_rows.push(hl);
                        hi_rows.push(hh);
                        rem_l = tl;
                        rem_h = th;
                    }
                    lo_rows.reverse();
                    hi_rows.reverse();
                }
                let jobs: Vec<_> = lo_rows
                    .chunks_mut(CONSERVATIVE_STRIP_ROWS)
                    .zip(hi_rows.chunks_mut(CONSERVATIVE_STRIP_ROWS))
                    .enumerate()
                    .collect();
                par_for_each_vec_with_scratch(
                    jobs,
                    true,
                    || SepMinMaxScratch::new(*max_tgt_cols),
                    |(strip_idx, (lo_chunk, hi_chunk)), scratch| {
                        let base_rt = strip_idx * CONSERVATIVE_STRIP_ROWS;
                        for (ly, (lo_row, hi_row)) in
                            lo_chunk.iter_mut().zip(hi_chunk.iter_mut()).enumerate()
                        {
                            eval_separable_extrema_row(
                                src,
                                src_mask,
                                lon_tables,
                                &rows[base_rt + ly],
                                lo_row,
                                hi_row,
                                min_val,
                                max_val,
                                scratch,
                            );
                        }
                    },
                );
            } else {
                let mut scratch = SepMinMaxScratch::new(*max_tgt_cols);
                for row in rows {
                    let off = row.tgt_user_off;
                    let nt = row.n_tgt_cols;
                    eval_separable_extrema_row(
                        src,
                        src_mask,
                        lon_tables,
                        row,
                        &mut lo_out[off..off + nt],
                        &mut hi_out[off..off + nt],
                        min_val,
                        max_val,
                        &mut scratch,
                    );
                }
            }
        }
        ConservativeKernel::HealpixQuadtree(mode) => {
            if missing_mode == MissingValueMode::Heaviest {
                compute_heaviest_local_extrema(
                    plan, src, src_mask, lo_out, hi_out, min_val, max_val, par,
                );
                return;
            }
            compute_quadtree_extrema_into(
                mode, src, src_mask, lo_out, hi_out, min_val, max_val, par,
            );
        }
        ConservativeKernel::SparseCsr {
            row_ptr,
            col_idx,
            weights,
        } => {
            let eval_tile = |base: usize, lo_c: &mut [f64], hi_c: &mut [f64]| {
                if missing_mode == MissingValueMode::Heaviest {
                    for k in 0..lo_c.len() {
                        let t = base + k;
                        let start = row_ptr[t];
                        let end = row_ptr[t + 1];
                        let best = heaviest_weight_index(&weights[start..end]).and_then(|off| {
                            let c = col_idx[start + off] as usize;
                            if src_mask.is_none_or(|m| m[c]) && src[c].is_finite() {
                                Some(src[c])
                            } else {
                                None
                            }
                        });
                        match best {
                            Some(v) => {
                                let (lo, hi) = intersect_bounds(v, v, min_val, max_val);
                                lo_c[k] = lo;
                                hi_c[k] = hi;
                            }
                            None => {
                                lo_c[k] = f64::NAN;
                                hi_c[k] = f64::NAN;
                            }
                        }
                    }
                } else {
                    for k in 0..lo_c.len() {
                        let t = base + k;
                        let start = row_ptr[t];
                        let end = row_ptr[t + 1];
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        for j in start..end {
                            if weights[j] > 0.0 {
                                let c = col_idx[j] as usize;
                                if src_mask.is_none_or(|m| m[c]) {
                                    let v = src[c];
                                    if v.is_finite() {
                                        mn = mn.min(v);
                                        mx = mx.max(v);
                                    }
                                }
                            }
                        }
                        if mn <= mx {
                            let (lo, hi) = intersect_bounds(mn, mx, min_val, max_val);
                            lo_c[k] = lo;
                            hi_c[k] = hi;
                        } else {
                            lo_c[k] = f64::NAN;
                            hi_c[k] = f64::NAN;
                        }
                    }
                }
            };
            run_pair_tiles(lo_out, hi_out, par && should_parallelize(n_tgt), &eval_tile);
        }
    }
}

fn compute_global_extrema(
    src: &[f64],
    src_mask: Option<&[bool]>,
    min_val: Option<f64>,
    max_val: Option<f64>,
    par: bool,
) -> (f64, f64) {
    let subtile = runtime_config::fct_l1_subtile().max(1);
    let reduce_chunk = |s_c: &[f64], m_c: Option<&[bool]>| -> (f64, f64) {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        match m_c {
            Some(mask) => {
                for (sub, m_sub) in s_c.chunks(subtile).zip(mask.chunks(subtile)) {
                    if m_sub.iter().all(|&ok| ok) && sub.iter().all(|v| v.is_finite()) {
                        for &v in sub {
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                    } else {
                        for (&v, &ok) in sub.iter().zip(m_sub.iter()) {
                            if ok && v.is_finite() {
                                mn = mn.min(v);
                                mx = mx.max(v);
                            }
                        }
                    }
                }
            }
            None => {
                for sub in s_c.chunks(subtile) {
                    if sub.iter().all(|v| v.is_finite()) {
                        for &v in sub {
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                    } else {
                        for &v in sub {
                            if v.is_finite() {
                                mn = mn.min(v);
                                mx = mx.max(v);
                            }
                        }
                    }
                }
            }
        }
        (mn, mx)
    };
    let (mn, mx) = if par && should_parallelize(src.len()) {
        let tile = target_tile_size();
        let nchunks = src.len().div_ceil(tile);
        par_map_collect(nchunks, 1, true, |c_idx| {
            let base = c_idx * tile;
            let end = (base + tile).min(src.len());
            reduce_chunk(&src[base..end], src_mask.map(|m| &m[base..end]))
        })
        .into_iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a0, a1), (b0, b1)| {
            (a0.min(b0), a1.max(b1))
        })
    } else {
        reduce_chunk(src, src_mask)
    };
    if mn <= mx {
        intersect_bounds(mn, mx, min_val, max_val)
    } else {
        (f64::NAN, f64::NAN)
    }
}

// ============================================================================
// Cached Plan & Public Batch Entry Points
// ============================================================================

/// Reusable FCT/CAAS conservative remapping plan bundling cached 1st/2nd-order plans and
/// lazily computed target cell solid angles ([`grid_cell_areas`]).
#[derive(Debug)]
pub struct ConservativeFctPlan {
    plan_1st: Arc<ConservativePlan>,
    plan_2nd: Option<Arc<crate::conservative_2nd::Conservative2ndPlan>>,
    tgt_grid: ConservativeGrid,
    tgt_areas: OnceLock<std::result::Result<Vec<f64>, String>>,
}

impl ConservativeFctPlan {
    /// Build or reuse a [`ConservativeFctPlan`] from the global 1st/2nd-order plan caches.
    pub fn build(src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8) -> Result<Self> {
        let plan_1st = global_conservative_cache().get_or_build(src, tgt)?;
        let plan_2nd = match order {
            1 => None,
            2 => Some(
                crate::conservative_2nd::global_conservative_2nd_cache().get_or_build(src, tgt)?,
            ),
            other => {
                return Err(FullposError::InvalidArgument(format!(
                    "conservative remapping order must be 1 or 2, got {other}"
                )));
            }
        };
        Ok(Self {
            plan_1st,
            plan_2nd,
            tgt_grid: tgt.clone(),
            tgt_areas: OnceLock::new(),
        })
    }

    /// Number of source grid cells.
    #[inline]
    pub fn n_src(&self) -> usize {
        self.plan_1st.n_src
    }

    /// Number of target grid cells.
    #[inline]
    pub fn n_tgt(&self) -> usize {
        self.plan_1st.n_tgt
    }

    /// Estimate the heap and struct memory footprint of this FCT/CAAS conservative plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::vec_bytes;
        let tgt_grid_bytes = match &self.tgt_grid {
            ConservativeGrid::GaussianRings {
                lats_rad,
                nloen,
                lat_bounds_rad,
                ..
            } => {
                vec_bytes(lats_rad)
                    + vec_bytes(nloen)
                    + lat_bounds_rad.as_ref().map_or(0, vec_bytes)
            }
            ConservativeGrid::RegularLatLon {
                lats_rad, lons_rad, ..
            } => vec_bytes(lats_rad) + vec_bytes(lons_rad),
            ConservativeGrid::Healpix(_) => 0,
        };
        let plan_2nd_bytes = if self.plan_2nd.is_some() {
            core::mem::size_of::<crate::conservative_2nd::Conservative2ndPlan>()
        } else {
            0
        };
        let areas_bytes = self
            .tgt_areas
            .get()
            .and_then(|r| r.as_ref().ok())
            .map_or(0, vec_bytes);
        core::mem::size_of::<Self>()
            + self.plan_1st.estimated_bytes()
            + plan_2nd_bytes
            + tgt_grid_bytes
            + areas_bytes
    }

    fn target_areas(&self) -> Result<&[f64]> {
        let cached = self
            .tgt_areas
            .get_or_init(|| grid_cell_areas(&self.tgt_grid).map_err(|e| e.to_string()));
        match cached {
            Ok(v) => Ok(v.as_slice()),
            Err(msg) => Err(FullposError::InvalidGrid(msg.clone())),
        }
    }
}

#[derive(Debug)]
struct FctCacheKey {
    src_fp: Fingerprint,
    tgt_fp: Fingerprint,
    order: u8,
    src_grid: ConservativeGrid,
    tgt_grid: ConservativeGrid,
}

/// Thread-safe bounded-LRU cache for [`ConservativeFctPlan`] instances (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct ConservativeFctPlanCache {
    cache: BoundedLruCache<FctCacheKey, ConservativeFctPlan>,
}

impl ConservativeFctPlanCache {
    /// Create an empty bounded-LRU FCT/CAAS plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Retrieve a cached [`ConservativeFctPlan`] or build and insert one.
    pub fn get_or_build(
        &self,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        order: u8,
    ) -> Result<Arc<ConservativeFctPlan>> {
        let src_fp = src.fingerprint();
        let tgt_fp = tgt.fingerprint();
        if let Some(hit) = self.cache.get_by(|k| {
            k.order == order
                && k.src_fp == src_fp
                && k.tgt_fp == tgt_fp
                && k.src_grid.exact_eq(src)
                && k.tgt_grid.exact_eq(tgt)
        }) {
            return Ok(hit);
        }
        let plan = Arc::new(ConservativeFctPlan::build(src, tgt, order)?);
        let bytes = plan.estimated_bytes();
        let key = FctCacheKey {
            src_fp,
            tgt_fp,
            order,
            src_grid: src.clone(),
            tgt_grid: tgt.clone(),
        };
        Ok(self
            .cache
            .insert_or_get_with_bytes(key, plan, bytes, |a, b| {
                a.order == b.order
                    && a.src_fp == b.src_fp
                    && a.tgt_fp == b.tgt_fp
                    && a.src_grid.exact_eq(&b.src_grid)
                    && a.tgt_grid.exact_eq(&b.tgt_grid)
            }))
    }

    /// Evict all cached FCT/CAAS plans.
    pub fn clear(&self) {
        self.cache.clear();
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Update the byte budget and evict oldest entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.cache.set_limits(max_entries, max_bytes);
    }

    /// Return the estimated total cached bytes.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }
}

static GLOBAL_CONSERVATIVE_FCT_CACHE: OnceLock<ConservativeFctPlanCache> = OnceLock::new();

/// Access the process-wide [`ConservativeFctPlanCache`].
pub fn global_conservative_fct_cache() -> &'static ConservativeFctPlanCache {
    GLOBAL_CONSERVATIVE_FCT_CACHE.get_or_init(ConservativeFctPlanCache::new)
}

#[inline]
pub(crate) fn cached_conservative_fct_bytes() -> usize {
    GLOBAL_CONSERVATIVE_FCT_CACHE
        .get()
        .map_or(0, ConservativeFctPlanCache::total_bytes)
        .saturating_add(
            GLOBAL_TGT_AREA_CACHE
                .get()
                .map_or(0, BoundedLruCache::total_bytes),
        )
}

/// Clear all cached [`ConservativeFctPlan`] entries (also called by [`crate::clear_conservative_caches`]).
pub fn clear_conservative_fct_caches() {
    if let Some(cache) = GLOBAL_CONSERVATIVE_FCT_CACHE.get() {
        cache.clear();
    }
    if let Some(area_cache) = GLOBAL_TGT_AREA_CACHE.get() {
        area_cache.clear();
    }
}

pub(crate) fn sync_conservative_fct_cache_limit() {
    let cap = runtime_config::horizontal_plan_cache_size();
    let max_bytes = runtime_config::horizontal_cache_max_bytes();
    if let Some(cache) = GLOBAL_CONSERVATIVE_FCT_CACHE.get() {
        cache.set_limits(cap, max_bytes);
    }
    if let Some(area_cache) = GLOBAL_TGT_AREA_CACHE.get() {
        area_cache.set_limits(cap, max_bytes);
    }
}

#[derive(Debug)]
struct TgtAreaCacheKey {
    tgt_fp: Fingerprint,
    tgt_grid: ConservativeGrid,
}

static GLOBAL_TGT_AREA_CACHE: OnceLock<BoundedLruCache<TgtAreaCacheKey, Vec<f64>>> =
    OnceLock::new();

fn cached_target_areas(tgt: &ConservativeGrid) -> Result<Arc<Vec<f64>>> {
    let cache = GLOBAL_TGT_AREA_CACHE.get_or_init(BoundedLruCache::default);
    let fp = tgt.fingerprint();
    if let Some(areas) = cache.get_by(|k| k.tgt_fp == fp && k.tgt_grid.exact_eq(tgt)) {
        return Ok(areas);
    }
    let areas = Arc::new(grid_cell_areas(tgt)?);
    let bytes = crate::plan::vec_bytes(&areas);
    let key = TgtAreaCacheKey {
        tgt_fp: fp,
        tgt_grid: tgt.clone(),
    };
    Ok(cache.insert_or_get_with_bytes(key, areas, bytes, |a, b| {
        a.tgt_fp == b.tgt_fp && a.tgt_grid.exact_eq(&b.tgt_grid)
    }))
}

#[derive(Clone, Copy)]
pub(crate) enum FloatSliceIn<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

pub(crate) enum FloatSliceOut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

pub(crate) enum OwnedFloatVec {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl<'a> FloatSliceIn<'a> {
    #[inline]
    pub(crate) fn from_slice<T: ZeroAllocFloat>(slice: &'a [T]) -> Self {
        if let Some(s) = T::as_f32_slice(slice) {
            Self::F32(s)
        } else if let Some(s) = T::as_f64_slice(slice) {
            Self::F64(s)
        } else {
            unreachable!("ZeroAllocFloat must be f32 or f64")
        }
    }

    #[inline]
    pub(crate) fn is_f64(self) -> bool {
        matches!(self, Self::F64(_))
    }

    #[inline]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn slice(self, start: usize, end: usize) -> Self {
        match self {
            Self::F32(s) => Self::F32(&s[start..end]),
            Self::F64(s) => Self::F64(&s[start..end]),
        }
    }

    #[inline]
    pub(crate) fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => s[idx] as f64,
            Self::F64(s) => s[idx],
        }
    }

    fn copy_to_f64(self, dst: &mut [f64], par: bool) {
        let do_par = par && should_parallelize(self.len());
        match self {
            Self::F64(s) => {
                if do_par {
                    let tile = target_tile_size();
                    par_chunks_mut(dst, tile, true, |start, dc| {
                        let len = dc.len();
                        dc.copy_from_slice(&s[start..start + len]);
                    });
                } else {
                    dst.copy_from_slice(s);
                }
            }
            Self::F32(s) => {
                if do_par {
                    let tile = target_tile_size();
                    par_chunks_mut(dst, tile, true, |start, dc| {
                        let len = dc.len();
                        for (d, &v) in dc.iter_mut().zip(&s[start..start + len]) {
                            *d = v as f64;
                        }
                    });
                } else {
                    for (d, &v) in dst.iter_mut().zip(s.iter()) {
                        *d = v as f64;
                    }
                }
            }
        }
    }

    #[inline]
    fn borrow_f64(self, buf: &'a mut Vec<f64>, par: bool) -> &'a [f64] {
        match self {
            Self::F64(s) => s,
            Self::F32(s) => {
                if buf.len() != s.len() {
                    buf.resize(s.len(), 0.0);
                }
                self.copy_to_f64(buf, par);
                buf.as_slice()
            }
        }
    }
}

impl<'a> FloatSliceOut<'a> {
    #[inline]
    fn reborrow_mut(&mut self) -> FloatSliceOut<'_> {
        match self {
            Self::F32(s) => FloatSliceOut::F32(s),
            Self::F64(s) => FloatSliceOut::F64(s),
        }
    }

    #[inline]
    fn split_at_mut(self, mid: usize) -> (Self, Self) {
        match self {
            Self::F32(s) => {
                let (l, r) = s.split_at_mut(mid);
                (Self::F32(l), Self::F32(r))
            }
            Self::F64(s) => {
                let (l, r) = s.split_at_mut(mid);
                (Self::F64(l), Self::F64(r))
            }
        }
    }

    #[inline]
    fn as_f64_mut(&mut self) -> Option<&mut [f64]> {
        match self {
            Self::F64(s) => Some(*s),
            Self::F32(_) => None,
        }
    }

    fn store_f64(&mut self, src: &[f64], par: bool) {
        match self {
            Self::F64(out) => {
                if par && should_parallelize(out.len()) {
                    let tile = target_tile_size();
                    par_chunks_mut(out, tile, true, |start, oc| {
                        let len = oc.len();
                        oc.copy_from_slice(&src[start..start + len]);
                    });
                } else {
                    out.copy_from_slice(src);
                }
            }
            Self::F32(out) => {
                if par && should_parallelize(out.len()) {
                    let tile = target_tile_size();
                    par_chunks_mut(out, tile, true, |start, oc| {
                        let len = oc.len();
                        for (o, &v) in oc.iter_mut().zip(&src[start..start + len]) {
                            *o = v as f32;
                        }
                    });
                } else {
                    for (o, &v) in out.iter_mut().zip(src.iter()) {
                        *o = v as f32;
                    }
                }
            }
        }
    }
}

impl OwnedFloatVec {
    #[inline]
    pub(crate) fn zeroed(is_f64: bool, len: usize) -> Self {
        if is_f64 {
            Self::F64(f64::vec_zeroed(len))
        } else {
            Self::F32(f32::vec_zeroed(len))
        }
    }

    #[inline]
    pub(crate) fn as_out_mut(&mut self) -> FloatSliceOut<'_> {
        match self {
            Self::F32(v) => FloatSliceOut::F32(v.as_mut_slice()),
            Self::F64(v) => FloatSliceOut::F64(v.as_mut_slice()),
        }
    }

    #[inline]
    pub(crate) fn into_typed<T: ZeroAllocFloat>(self) -> Vec<T> {
        match self {
            Self::F32(v) => T::select_typed_vec(v, Vec::new()),
            Self::F64(v) => T::select_typed_vec(Vec::new(), v),
        }
    }
}

fn build_out_jobs<'a>(
    out: FloatSliceOut<'a>,
    nfields: usize,
    stride: usize,
) -> Vec<(usize, usize, FloatSliceOut<'a>)> {
    let n_jobs = (fullpos_core::active_rayon_threads() * 8).clamp(1, nfields);
    let base = nfields / n_jobs;
    let rem = nfields % n_jobs;
    let mut jobs = Vec::with_capacity(n_jobs);
    let mut cursor = out;
    let mut f0 = 0_usize;
    for j in 0..n_jobs {
        let count = base + usize::from(j < rem);
        let (head, tail) = cursor.split_at_mut(count * stride);
        cursor = tail;
        jobs.push((f0, count, head));
        f0 += count;
    }
    jobs
}

fn build_mw_jobs<'a>(
    q_out: FloatSliceOut<'a>,
    mut dp_out: Option<FloatSliceOut<'a>>,
    nfields: usize,
    stride: usize,
) -> Vec<(usize, usize, FloatSliceOut<'a>, Option<FloatSliceOut<'a>>)> {
    let n_jobs = (fullpos_core::active_rayon_threads() * 8).clamp(1, nfields);
    let base = nfields / n_jobs;
    let rem = nfields % n_jobs;
    let mut jobs = Vec::with_capacity(n_jobs);
    let mut q_cur = q_out;
    let mut f0 = 0_usize;
    for j in 0..n_jobs {
        let count = base + usize::from(j < rem);
        let elems = count * stride;
        let (qh, qt) = q_cur.split_at_mut(elems);
        q_cur = qt;
        let dp_head = dp_out.take().map(|d| {
            let (dh, dt) = d.split_at_mut(elems);
            dp_out = Some(dt);
            dh
        });
        jobs.push((f0, count, qh, dp_head));
        f0 += count;
    }
    jobs
}

struct FctFieldScratch {
    src_f64: Vec<f64>,
    f_hi: Vec<f64>,
    f_lo: Vec<f64>,
    lo_b: Vec<f64>,
    hi_b: Vec<f64>,
    plan1_scratch: ConservativePlanScratch,
    mw_remap: MassWeightRemapScratch,
}

#[allow(clippy::too_many_arguments)]
fn run_conservative_fct_core(
    plan: &ConservativeFctPlan,
    hi_mw_plan: &MassWeightPlan,
    tgt_areas: &[f64],
    src_f64: &[f64],
    mask_f: Option<&[bool]>,
    work_hi: &mut [f64],
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
    scratch: &mut FctFieldScratch,
    par_inner: bool,
) {
    let n_tgt = plan.n_tgt();
    if n_tgt == 0 {
        return;
    }

    // Compute bounds (either 2 scalars for Global or reusable lo_b/hi_b slices for Local).
    let global_bounds = match options.bounds {
        ExtremaBounds::Global => {
            let (glo, ghi) = compute_global_extrema(
                src_f64,
                mask_f,
                options.min_val,
                options.max_val,
                par_inner,
            );
            Some((glo, ghi))
        }
        ExtremaBounds::Local => {
            if scratch.lo_b.len() != n_tgt {
                scratch.lo_b.resize(n_tgt, 0.0);
                scratch.hi_b.resize(n_tgt, 0.0);
            }
            compute_local_extrema_into(
                &plan.plan_1st,
                src_f64,
                mask_f,
                &mut scratch.lo_b,
                &mut scratch.hi_b,
                missing_mode,
                options.min_val,
                options.max_val,
                par_inner,
            );
            None
        }
    };
    let bounds = match global_bounds {
        Some((lo, hi)) => BoundSlice::Global(lo, hi),
        None => BoundSlice::Local(&scratch.lo_b, &scratch.hi_b),
    };

    remap_field_with_scratch(
        hi_mw_plan,
        &mut scratch.mw_remap,
        src_f64,
        mask_f,
        work_hi,
        limiter,
        missing_mode,
        par_inner,
    );

    match options.mode {
        PropertyPreservation::None => {}
        PropertyPreservation::Caas => {
            caas_redistribute_in_place(
                work_hi,
                WeightSlice::Slice(tgt_areas),
                bounds,
                None,
                par_inner,
            );
        }
        PropertyPreservation::Fct => {
            if !hi_mw_plan.is_first_order() {
                if scratch.f_lo.len() != n_tgt {
                    scratch.f_lo.resize(n_tgt, 0.0);
                }
                plan.plan_1st.apply_field_into_with_scratch(
                    src_f64,
                    mask_f,
                    &mut scratch.f_lo,
                    missing_mode,
                    &mut scratch.plan1_scratch,
                    par_inner,
                );
                fct_limit_in_place(
                    &mut scratch.f_lo,
                    work_hi,
                    WeightSlice::Slice(tgt_areas),
                    bounds,
                    None,
                    par_inner,
                );
            } else {
                caas_redistribute_in_place(
                    work_hi,
                    WeightSlice::Slice(tgt_areas),
                    bounds,
                    None,
                    par_inner,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_conservative_fct_field(
    plan: &ConservativeFctPlan,
    hi_mw_plan: &MassWeightPlan,
    tgt_areas: &[f64],
    src_f: FloatSliceIn<'_>,
    mask_f: Option<&[bool]>,
    out_f: &mut FloatSliceOut<'_>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
    scratch: &mut FctFieldScratch,
    par_inner: bool,
) {
    let n_tgt = plan.n_tgt();
    if n_tgt == 0 {
        return;
    }

    let mut src_buf = core::mem::take(&mut scratch.src_f64);
    let src_f64 = src_f.borrow_f64(&mut src_buf, par_inner);
    if let Some(out_f64) = out_f.as_f64_mut() {
        run_conservative_fct_core(
            plan,
            hi_mw_plan,
            tgt_areas,
            src_f64,
            mask_f,
            out_f64,
            limiter,
            missing_mode,
            options,
            scratch,
            par_inner,
        );
    } else {
        if scratch.f_hi.len() != n_tgt {
            scratch.f_hi.resize(n_tgt, 0.0);
        }
        let mut work_hi = core::mem::take(&mut scratch.f_hi);
        run_conservative_fct_core(
            plan,
            hi_mw_plan,
            tgt_areas,
            src_f64,
            mask_f,
            &mut work_hi,
            limiter,
            missing_mode,
            options,
            scratch,
            par_inner,
        );
        out_f.store_f64(&work_hi, par_inner);
        scratch.f_hi = work_hi;
    }
    scratch.src_f64 = src_buf;
}

#[allow(clippy::too_many_arguments)]
fn apply_conservative_fct_impl(
    values: FloatSliceIn<'_>,
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
) -> Result<OwnedFloatVec> {
    let is_f64 = values.is_f64();
    let plan = global_conservative_fct_cache().get_or_build(src, tgt, order)?;
    let n_src = plan.n_src();
    let n_tgt = plan.n_tgt();

    let (out_len, per_field_mask) = validate_batch_and_mask(
        "conservative_fct",
        values.len(),
        n_src,
        n_tgt,
        nfields,
        src_mask,
        true,
    )?;
    if nfields == 0 {
        return Ok(OwnedFloatVec::zeroed(is_f64, 0));
    }

    let mut out = OwnedFloatVec::zeroed(is_f64, out_len);
    if n_tgt == 0 {
        return Ok(out);
    }

    let tgt_areas = plan.target_areas()?;
    let hi_mw_plan = MassWeightPlan::build(order, src, tgt)?;
    let f64_bytes = core::mem::size_of::<f64>();
    let coeffs_bytes = if hi_mw_plan.is_first_order() {
        0
    } else {
        n_src.saturating_mul(core::mem::size_of::<[f64; 4]>())
    };
    let dtype_conv_bytes = if is_f64 {
        0
    } else {
        n_src.saturating_add(n_tgt).saturating_mul(f64_bytes)
    };
    let bounds_bytes = match options.bounds {
        ExtremaBounds::Global => 0,
        ExtremaBounds::Local => n_tgt.saturating_mul(2 * f64_bytes),
    };
    let fct_lo_bytes = if options.mode == PropertyPreservation::Fct && !hi_mw_plan.is_first_order()
    {
        n_tgt.saturating_mul(f64_bytes)
    } else {
        0
    };
    let per_worker_bytes = coeffs_bytes
        .saturating_add(dtype_conv_bytes)
        .saturating_add(bounds_bytes)
        .saturating_add(fct_lo_bytes);

    let make_scratch = || FctFieldScratch {
        src_f64: Vec::new(),
        f_hi: Vec::new(),
        f_lo: Vec::new(),
        lo_b: Vec::new(),
        hi_b: Vec::new(),
        plan1_scratch: plan.plan_1st.new_scratch(),
        mw_remap: hi_mw_plan.new_remap_scratch(),
    };

    if allow_outer_batch_parallel(nfields, n_src, out_len, per_worker_bytes) {
        let jobs = build_out_jobs(out.as_out_mut(), nfields, n_tgt);
        par_for_each_vec_with_scratch(
            jobs,
            true,
            make_scratch,
            |(f0, count, mut out_chunk), scratch| {
                let mut rem = out_chunk.reborrow_mut();
                for k in 0..count {
                    let f = f0 + k;
                    let (mut out_f, next) = rem.split_at_mut(n_tgt);
                    rem = next;
                    let src_f = values.slice(f * n_src, (f + 1) * n_src);
                    let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                    process_conservative_fct_field(
                        &plan,
                        &hi_mw_plan,
                        tgt_areas,
                        src_f,
                        mask_f,
                        &mut out_f,
                        limiter,
                        missing_mode,
                        options,
                        scratch,
                        false,
                    );
                }
            },
        );
    } else {
        let par_inner = should_parallelize(out_len) || should_parallelize(n_src);
        let mut scratch = make_scratch();
        let mut rem = out.as_out_mut();
        for f in 0..nfields {
            let (mut out_f, next) = rem.split_at_mut(n_tgt);
            rem = next;
            let src_f = values.slice(f * n_src, (f + 1) * n_src);
            let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
            process_conservative_fct_field(
                &plan,
                &hi_mw_plan,
                tgt_areas,
                src_f,
                mask_f,
                &mut out_f,
                limiter,
                missing_mode,
                options,
                &mut scratch,
                par_inner,
            );
        }
    }

    Ok(out)
}

/// Batched conservative remapping `(nfields, n_src) -> (nfields, n_tgt)` with CAAS or FCT
/// property preservation (`bounds="local" | "global"`, optional `min_val`/`max_val`).
///
/// Supports `nfields == 0` empty batches, native `f32`/`f64`, Rayon parallelism, and
/// `ZeroAllocFloat` (`alloc_zeroed`/`calloc`) output allocations.
#[allow(clippy::too_many_arguments)]
pub fn apply_conservative_fct_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
) -> Result<Vec<T>> {
    options.validate()?;
    if options.mode == PropertyPreservation::None && nfields > 0 {
        let plan = global_conservative_fct_cache().get_or_build(src, tgt, order)?;
        return match order {
            1 => plan
                .plan_1st
                .apply_batch_with_mode(values, nfields, src_mask, missing_mode),
            2 => plan
                .plan_2nd
                .as_ref()
                .ok_or_else(|| {
                    FullposError::InvalidArgument("order=2 FCT plan missing".to_string())
                })?
                .apply_batch_with_mode(values, nfields, src_mask, limiter, missing_mode),
            _ => Err(FullposError::InvalidArgument(format!(
                "unsupported conservative FCT order {order}; expected 1 or 2"
            ))),
        };
    }
    apply_conservative_fct_impl(
        FloatSliceIn::from_slice(values),
        nfields,
        src,
        tgt,
        order,
        limiter,
        src_mask,
        missing_mode,
        options,
    )
    .map(OwnedFloatVec::into_typed)
}

// ============================================================================
// Mass-Weighted Conservative Remapping with CAAS / FCT
// ============================================================================

struct MwFctScratch {
    q_src_f64: Vec<f64>,
    dp_src_f64: Vec<f64>,
    m_src_f64: Vec<f64>,
    m_hi: Vec<f64>,
    dp_hi: Vec<f64>,
    m_lo: Vec<f64>,
    dp_lo: Vec<f64>,
    q_hi: Vec<f64>,
    q_lo: Vec<f64>,
    w_eff: Vec<f64>,
    lo_b: Vec<f64>,
    hi_b: Vec<f64>,
    hi_remap: MassWeightRemapScratch,
    lo_remap: MassWeightRemapScratch,
}

#[allow(clippy::too_many_arguments)]
fn run_mass_weighted_fct_core(
    plan_1st: &Arc<ConservativePlan>,
    hi_mw_plan: &MassWeightPlan,
    tgt_areas: &[f64],
    mask_f: Option<&[bool]>,
    q_hi_work: &mut [f64],
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
    empty_error: bool,
    empty_fill: f64,
    par_inner: bool,
    has_empty: &AtomicBool,
    scratch: &mut MwFctScratch,
) {
    let n_tgt = plan_1st.n_tgt;
    let global_bounds = match options.bounds {
        ExtremaBounds::Global => {
            let (glo, ghi) = compute_global_extrema(
                &scratch.q_src_f64,
                mask_f,
                options.min_val,
                options.max_val,
                par_inner,
            );
            Some((glo, ghi))
        }
        ExtremaBounds::Local => {
            if scratch.lo_b.len() != n_tgt {
                scratch.lo_b.resize(n_tgt, 0.0);
                scratch.hi_b.resize(n_tgt, 0.0);
            }
            compute_local_extrema_into(
                plan_1st,
                &scratch.q_src_f64,
                mask_f,
                &mut scratch.lo_b,
                &mut scratch.hi_b,
                missing_mode,
                options.min_val,
                options.max_val,
                par_inner,
            );
            None
        }
    };
    let bounds = match global_bounds {
        Some((lo, hi)) => BoundSlice::Global(lo, hi),
        None => BoundSlice::Local(&scratch.lo_b, &scratch.hi_b),
    };

    let divide_chunk =
        |base: usize, qh: &mut [f64], wf: &mut [f64], mh: &[f64], dh: &[f64]| -> NeumaierSum {
            let mut m_tot = NeumaierSum::default();
            let mut local_empty = false;
            for k in 0..qh.len() {
                let j = base + k;
                let m = mh[k];
                let d = dh[k];
                if m.is_finite() && d.is_finite() {
                    if d > 0.0 {
                        let qv = m / d;
                        let w = tgt_areas[j] * d;
                        qh[k] = qv;
                        wf[k] = w;
                        m_tot.add(w * qv);
                    } else {
                        local_empty = true;
                        qh[k] = empty_fill;
                        wf[k] = 0.0;
                    }
                } else {
                    local_empty = true;
                    qh[k] = f64::NAN;
                    wf[k] = 0.0;
                }
            }
            if empty_error && local_empty {
                has_empty.store(true, Ordering::Relaxed);
            }
            m_tot
        };

    let m_tgt_total = if par_inner && should_parallelize(n_tgt) {
        let tile = target_tile_size();
        let mut partials: Vec<NeumaierSum> = (0..n_tgt.div_ceil(tile))
            .map(|_| NeumaierSum::default())
            .collect();
        let jobs: Vec<_> = q_hi_work
            .chunks_mut(tile)
            .zip(scratch.w_eff.chunks_mut(tile))
            .zip(partials.iter_mut())
            .enumerate()
            .collect();
        par_for_each_vec(jobs, true, |(c_idx, ((qh, wf), dst))| {
            let base = c_idx * tile;
            let end = base + qh.len();
            *dst = divide_chunk(
                base,
                qh,
                wf,
                &scratch.m_hi[base..end],
                &scratch.dp_hi[base..end],
            );
        });
        partials
            .into_iter()
            .fold(NeumaierSum::default(), NeumaierSum::merge)
            .finish()
    } else {
        divide_chunk(
            0,
            q_hi_work,
            &mut scratch.w_eff,
            &scratch.m_hi,
            &scratch.dp_hi,
        )
        .finish()
    };

    match options.mode {
        PropertyPreservation::None => {}
        PropertyPreservation::Caas => {
            caas_redistribute_in_place(
                q_hi_work,
                WeightSlice::Slice(&scratch.w_eff),
                bounds,
                None,
                par_inner,
            );
        }
        PropertyPreservation::Fct => {
            if !hi_mw_plan.is_first_order() {
                if scratch.m_lo.len() != n_tgt {
                    scratch.m_lo.resize(n_tgt, 0.0);
                    scratch.dp_lo.resize(n_tgt, 0.0);
                    scratch.q_lo.resize(n_tgt, 0.0);
                }
                let lo_plan = MassWeightPlan::First(Arc::clone(plan_1st));
                remap_field_with_scratch(
                    &lo_plan,
                    &mut scratch.lo_remap,
                    &scratch.m_src_f64,
                    mask_f,
                    &mut scratch.m_lo,
                    SlopeLimiter::BarthJespersen,
                    missing_mode,
                    par_inner,
                );
                remap_field_with_scratch(
                    &lo_plan,
                    &mut scratch.lo_remap,
                    &scratch.dp_src_f64,
                    mask_f,
                    &mut scratch.dp_lo,
                    SlopeLimiter::BarthJespersen,
                    missing_mode,
                    par_inner,
                );
                let div_lo = |ql: &mut [f64], ml: &[f64], dl: &[f64], qh: &[f64]| {
                    for k in 0..ql.len() {
                        let m = ml[k];
                        let d = dl[k];
                        ql[k] = if m.is_finite() && d.is_finite() && d > 0.0 {
                            m / d
                        } else if qh[k].is_finite() {
                            qh[k]
                        } else {
                            f64::NAN
                        };
                    }
                };
                if par_inner && should_parallelize(n_tgt) {
                    let tile = target_tile_size();
                    par_chunks_mut(&mut scratch.q_lo, tile, true, |start, ql| {
                        let end = start + ql.len();
                        div_lo(
                            ql,
                            &scratch.m_lo[start..end],
                            &scratch.dp_lo[start..end],
                            &q_hi_work[start..end],
                        );
                    });
                } else {
                    div_lo(&mut scratch.q_lo, &scratch.m_lo, &scratch.dp_lo, q_hi_work);
                }
                fct_limit_in_place(
                    &mut scratch.q_lo,
                    q_hi_work,
                    WeightSlice::Slice(&scratch.w_eff),
                    bounds,
                    Some(m_tgt_total),
                    par_inner,
                );
            } else {
                caas_redistribute_in_place(
                    q_hi_work,
                    WeightSlice::Slice(&scratch.w_eff),
                    bounds,
                    None,
                    par_inner,
                );
            }
        }
    }
}

pub(crate) enum MwDpMeta<'a> {
    Explicit {
        dp_len: usize,
        shared: bool,
    },
    HybridSp {
        sp_len: usize,
        n_sp_fields: usize,
        da: &'a [f64],
        db: &'a [f64],
        nlev: usize,
        inner_stride: usize,
    },
}

pub(crate) enum MwDpErased<'a> {
    Explicit {
        dp: FloatSliceIn<'a>,
        shared: bool,
    },
    HybridSp {
        sp: FloatSliceIn<'a>,
        n_sp_fields: usize,
        da: &'a [f64],
        db: &'a [f64],
        nlev: usize,
        inner_stride: usize,
    },
}

impl<'a> MwDpErased<'a> {
    #[inline]
    pub(crate) fn from_dp_input<T: ZeroAllocFloat>(dp_input: MassWeightDpInput<'a, T>) -> Self {
        match dp_input {
            MassWeightDpInput::Explicit { dp, shared } => Self::Explicit {
                dp: FloatSliceIn::from_slice(dp),
                shared,
            },
            MassWeightDpInput::HybridSp {
                sp,
                n_sp_fields,
                da,
                db,
                nlev,
                inner_stride,
            } => Self::HybridSp {
                sp: FloatSliceIn::from_slice(sp),
                n_sp_fields,
                da,
                db,
                nlev,
                inner_stride,
            },
        }
    }

    #[inline]
    fn meta(&self) -> MwDpMeta<'a> {
        match self {
            Self::Explicit { dp, shared } => MwDpMeta::Explicit {
                dp_len: dp.len(),
                shared: *shared,
            },
            Self::HybridSp {
                sp,
                n_sp_fields,
                da,
                db,
                nlev,
                inner_stride,
            } => MwDpMeta::HybridSp {
                sp_len: sp.len(),
                n_sp_fields: *n_sp_fields,
                da,
                db,
                nlev: *nlev,
                inner_stride: *inner_stride,
            },
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_mw_inputs(
    ctx: &str,
    q_len: usize,
    dp_meta: &MwDpMeta<'_>,
    n_src: usize,
    n_tgt: usize,
    nfields: usize,
    src_mask: Option<&[bool]>,
    allow_empty_batch: bool,
) -> Result<(usize, bool)> {
    let (out_len, per_field_mask) = validate_batch_and_mask(
        ctx,
        q_len,
        n_src,
        n_tgt,
        nfields,
        src_mask,
        allow_empty_batch,
    )?;
    let expected = n_src * nfields;
    match dp_meta {
        MwDpMeta::Explicit { dp_len, shared } => {
            let need = if *shared { n_src } else { expected };
            if *dp_len != need {
                return Err(FullposError::dim_mismatch(
                    format!("{need} dp elements"),
                    format!("{dp_len} dp elements"),
                ));
            }
        }
        MwDpMeta::HybridSp {
            sp_len,
            n_sp_fields,
            da,
            db,
            nlev,
            inner_stride,
        } => {
            if *nlev == 0 || *inner_stride == 0 || *n_sp_fields == 0 {
                return Err(FullposError::InvalidArgument(
                    "hybrid mass-weighted dimensions must be positive".to_string(),
                ));
            }
            if da.len() != *nlev || db.len() != *nlev {
                return Err(FullposError::dim_mismatch(
                    format!("{nlev} hybrid deltas"),
                    format!("({}, {})", da.len(), db.len()),
                ));
            }
            let sp_need = n_src.checked_mul(*n_sp_fields).ok_or_else(|| {
                FullposError::InvalidArgument("surface pressure size overflows usize".to_string())
            })?;
            if *sp_len != sp_need {
                return Err(FullposError::dim_mismatch(
                    format!("{sp_need} surface_pressure elements"),
                    format!("{sp_len} elements"),
                ));
            }
            let lev_group = nlev.checked_mul(*inner_stride).ok_or_else(|| {
                FullposError::InvalidArgument("level stride overflows usize".to_string())
            })?;
            if !nfields.is_multiple_of(lev_group) {
                return Err(FullposError::dim_mismatch(
                    format!("multiple of {lev_group} fields"),
                    format!("{nfields} fields"),
                ));
            }
            let expected_sp = nfields / *nlev;
            if *n_sp_fields != 1 && *n_sp_fields != expected_sp {
                return Err(FullposError::dim_mismatch(
                    format!("1 or {expected_sp} surface_pressure fields"),
                    format!("{n_sp_fields} fields"),
                ));
            }
        }
    }
    Ok((out_len, per_field_mask))
}

/// Reject explicit mass weights `dp < 0` (NaN is allowed and treated as missing downstream).
///
/// A negative `dp` flips the sign of the mass-weighted numerator and denominator and can push
/// the recovered mixing ratio outside the source extrema, silently breaking CAAS/FCT bounds.
pub(crate) fn validate_mw_dp_non_negative<T: FullposFloat>(ctx: &str, dp: &[T]) -> Result<()> {
    let is_neg = |v: &T| v.to_f64() < 0.0;
    let found = if should_parallelize(dp.len()) {
        par_any_range(dp.len(), target_tile_size(), true, |start, end| {
            dp[start..end].iter().any(is_neg)
        })
    } else {
        dp.iter().any(is_neg)
    };
    if found {
        return Err(FullposError::InvalidArgument(format!(
            "{ctx}: dp must be non-negative (found dp < 0)"
        )));
    }
    Ok(())
}

fn fill_mw_pair_chunk(
    qc: &mut [f64],
    dc: &mut [f64],
    mc: &mut [f64],
    q_in: FloatSliceIn<'_>,
    aux_in: FloatSliceIn<'_>,
    hybrid: Option<(f64, f64)>,
) {
    let apply_elem =
        |k: usize, qv: f64, av: f64, qc: &mut [f64], dc: &mut [f64], mc: &mut [f64]| {
            if qv.is_finite() && av.is_finite() {
                let d = match hybrid {
                    Some((a_k, b_k)) => (a_k + b_k * av).abs(),
                    None => av,
                };
                if d == 0.0 {
                    // Zero-mass cells carry no information about `q`: mask them as missing so
                    // they cannot pollute the CAAS/FCT extrema bounds.
                    qc[k] = f64::NAN;
                    dc[k] = f64::NAN;
                    mc[k] = f64::NAN;
                } else {
                    qc[k] = qv;
                    dc[k] = d;
                    mc[k] = qv * d;
                }
            } else {
                qc[k] = f64::NAN;
                dc[k] = f64::NAN;
                mc[k] = f64::NAN;
            }
        };
    match (q_in, aux_in) {
        (FloatSliceIn::F64(qs), FloatSliceIn::F64(ds)) => {
            for k in 0..qc.len() {
                apply_elem(k, qs[k], ds[k], qc, dc, mc);
            }
        }
        (FloatSliceIn::F32(qs), FloatSliceIn::F32(ds)) => {
            for k in 0..qc.len() {
                apply_elem(k, qs[k] as f64, ds[k] as f64, qc, dc, mc);
            }
        }
        _ => {
            for k in 0..qc.len() {
                apply_elem(k, q_in.get_f64(k), aux_in.get_f64(k), qc, dc, mc);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_mass_weighted_fct_field(
    plan_1st: &Arc<ConservativePlan>,
    hi_mw_plan: &MassWeightPlan,
    tgt_areas: &[f64],
    q_f: FloatSliceIn<'_>,
    dp_input: &MwDpErased<'_>,
    field_idx: usize,
    mask_f: Option<&[bool]>,
    q_out_f: &mut FloatSliceOut<'_>,
    dp_out_opt: Option<&mut FloatSliceOut<'_>>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
    empty_error: bool,
    empty_fill: f64,
    par_inner: bool,
    has_empty: &AtomicBool,
    scratch: &mut MwFctScratch,
) {
    let n_src = plan_1st.n_src;
    let n_tgt = plan_1st.n_tgt;
    if scratch.q_src_f64.len() != n_src {
        scratch.q_src_f64.resize(n_src, 0.0);
        scratch.dp_src_f64.resize(n_src, 0.0);
        scratch.m_src_f64.resize(n_src, 0.0);
    }

    let (aux_in, hybrid) = match dp_input {
        MwDpErased::Explicit { dp, shared } => {
            let dp_f = if *shared {
                *dp
            } else {
                dp.slice(field_idx * n_src, (field_idx + 1) * n_src)
            };
            (dp_f, None)
        }
        MwDpErased::HybridSp {
            sp,
            n_sp_fields,
            da,
            db,
            nlev,
            inner_stride,
        } => {
            let lev = (field_idx / *inner_stride) % *nlev;
            let sp_raw = (field_idx / ((*nlev) * (*inner_stride))) * (*inner_stride)
                + (field_idx % *inner_stride);
            let sp_row = if *n_sp_fields == 1 { 0 } else { sp_raw };
            let sp_f = sp.slice(sp_row * n_src, (sp_row + 1) * n_src);
            (sp_f, Some((da[lev], db[lev])))
        }
    };

    if par_inner && should_parallelize(n_src) {
        let tile = target_tile_size();
        par_chunks_mut_3(
            &mut scratch.q_src_f64,
            &mut scratch.dp_src_f64,
            &mut scratch.m_src_f64,
            tile,
            true,
            |off, qc, dc, mc| {
                let end = off + qc.len();
                fill_mw_pair_chunk(
                    qc,
                    dc,
                    mc,
                    q_f.slice(off, end),
                    aux_in.slice(off, end),
                    hybrid,
                );
            },
        );
    } else {
        fill_mw_pair_chunk(
            &mut scratch.q_src_f64,
            &mut scratch.dp_src_f64,
            &mut scratch.m_src_f64,
            q_f,
            aux_in,
            hybrid,
        );
    }

    if scratch.m_hi.len() != n_tgt {
        scratch.m_hi.resize(n_tgt, 0.0);
        scratch.dp_hi.resize(n_tgt, 0.0);
        scratch.w_eff.resize(n_tgt, 0.0);
    }

    remap_field_with_scratch(
        hi_mw_plan,
        &mut scratch.hi_remap,
        &scratch.m_src_f64,
        mask_f,
        &mut scratch.m_hi,
        limiter,
        missing_mode,
        par_inner,
    );
    remap_field_with_scratch(
        hi_mw_plan,
        &mut scratch.hi_remap,
        &scratch.dp_src_f64,
        mask_f,
        &mut scratch.dp_hi,
        limiter,
        missing_mode,
        par_inner,
    );

    if let Some(dp_out_f) = dp_out_opt {
        dp_out_f.store_f64(&scratch.dp_hi, par_inner);
    }

    if let Some(out_f64) = q_out_f.as_f64_mut() {
        run_mass_weighted_fct_core(
            plan_1st,
            hi_mw_plan,
            tgt_areas,
            mask_f,
            out_f64,
            missing_mode,
            options,
            empty_error,
            empty_fill,
            par_inner,
            has_empty,
            scratch,
        );
    } else {
        if scratch.q_hi.len() != n_tgt {
            scratch.q_hi.resize(n_tgt, 0.0);
        }
        let mut q_hi_work = core::mem::take(&mut scratch.q_hi);
        run_mass_weighted_fct_core(
            plan_1st,
            hi_mw_plan,
            tgt_areas,
            mask_f,
            &mut q_hi_work,
            missing_mode,
            options,
            empty_error,
            empty_fill,
            par_inner,
            has_empty,
            scratch,
        );
        q_out_f.store_f64(&q_hi_work, par_inner);
        scratch.q_hi = q_hi_work;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_mass_weighted_conservative_fct_impl(
    q: FloatSliceIn<'_>,
    dp_input: MwDpErased<'_>,
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    empty_error: bool,
    empty_fill: f64,
    return_dp: bool,
    options: &PropertyPreservationOptions,
) -> Result<(OwnedFloatVec, Option<OwnedFloatVec>)> {
    let is_f64 = q.is_f64();
    let plan_1st = global_conservative_cache().get_or_build(src, tgt)?;
    let hi_mw_plan = MassWeightPlan::build(order, src, tgt)?;
    let n_src = plan_1st.n_src;
    let n_tgt = plan_1st.n_tgt;
    let dp_meta = dp_input.meta();
    if let MwDpErased::Explicit { dp, .. } = &dp_input {
        match *dp {
            FloatSliceIn::F32(s) => {
                validate_mw_dp_non_negative("mass-weighted conservative_fct", s)?;
            }
            FloatSliceIn::F64(s) => {
                validate_mw_dp_non_negative("mass-weighted conservative_fct", s)?;
            }
        }
    }
    let (out_len, per_field_mask) = validate_mw_inputs(
        "mass-weighted conservative_fct",
        q.len(),
        &dp_meta,
        n_src,
        n_tgt,
        nfields,
        src_mask,
        true,
    )?;
    if nfields == 0 {
        return Ok((
            OwnedFloatVec::zeroed(is_f64, 0),
            return_dp.then(|| OwnedFloatVec::zeroed(is_f64, 0)),
        ));
    }
    let mut q_out = OwnedFloatVec::zeroed(is_f64, out_len);
    let mut dp_out = return_dp.then(|| OwnedFloatVec::zeroed(is_f64, out_len));
    if n_tgt == 0 {
        return Ok((q_out, dp_out));
    }

    let tgt_areas = cached_target_areas(tgt)?;
    let has_empty = AtomicBool::new(false);
    let f64_bytes = core::mem::size_of::<f64>();
    let n_tgt_bufs = 2_usize
        + usize::from(!is_f64)
        + match options.bounds {
            ExtremaBounds::Global => 0,
            ExtremaBounds::Local => 2,
        }
        + if options.mode == PropertyPreservation::Fct && !hi_mw_plan.is_first_order() {
            3
        } else {
            0
        };
    let per_worker_bytes = hi_mw_plan
        .worker_scratch_bytes(f64_bytes, return_dp)
        .saturating_add(n_src.saturating_mul(f64_bytes))
        .saturating_add(n_tgt.saturating_mul(n_tgt_bufs * f64_bytes));

    let make_scratch = || MwFctScratch {
        q_src_f64: Vec::new(),
        dp_src_f64: Vec::new(),
        m_src_f64: Vec::new(),
        m_hi: Vec::new(),
        dp_hi: Vec::new(),
        m_lo: Vec::new(),
        dp_lo: Vec::new(),
        q_hi: Vec::new(),
        q_lo: Vec::new(),
        w_eff: Vec::new(),
        lo_b: Vec::new(),
        hi_b: Vec::new(),
        hi_remap: hi_mw_plan.new_remap_scratch(),
        lo_remap: MassWeightPlan::First(Arc::clone(&plan_1st)).new_remap_scratch(),
    };

    if allow_outer_batch_parallel(nfields, n_src, out_len, per_worker_bytes) {
        let jobs = build_mw_jobs(
            q_out.as_out_mut(),
            dp_out.as_mut().map(OwnedFloatVec::as_out_mut),
            nfields,
            n_tgt,
        );
        par_for_each_vec_with_scratch(
            jobs,
            true,
            make_scratch,
            |(f0, count, mut q_chunk, mut dp_chunk), scratch| {
                let mut q_rem = q_chunk.reborrow_mut();
                let mut dp_rem = dp_chunk.as_mut().map(FloatSliceOut::reborrow_mut);
                for k in 0..count {
                    let f = f0 + k;
                    let (mut q_out_f, q_next) = q_rem.split_at_mut(n_tgt);
                    q_rem = q_next;
                    let mut dp_out_f = dp_rem.take().map(|d| {
                        let (dh, dt) = d.split_at_mut(n_tgt);
                        dp_rem = Some(dt);
                        dh
                    });
                    let q_f = q.slice(f * n_src, (f + 1) * n_src);
                    let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                    process_mass_weighted_fct_field(
                        &plan_1st,
                        &hi_mw_plan,
                        &tgt_areas,
                        q_f,
                        &dp_input,
                        f,
                        mask_f,
                        &mut q_out_f,
                        dp_out_f.as_mut(),
                        limiter,
                        missing_mode,
                        options,
                        empty_error,
                        empty_fill,
                        false,
                        &has_empty,
                        scratch,
                    );
                }
            },
        );
    } else {
        let par_inner = should_parallelize(out_len) || should_parallelize(n_src);
        let mut scratch = make_scratch();
        let mut q_rem = q_out.as_out_mut();
        let mut dp_rem = dp_out.as_mut().map(OwnedFloatVec::as_out_mut);
        for f in 0..nfields {
            let (mut q_out_f, q_next) = q_rem.split_at_mut(n_tgt);
            q_rem = q_next;
            let mut dp_out_f = dp_rem.take().map(|d| {
                let (dh, dt) = d.split_at_mut(n_tgt);
                dp_rem = Some(dt);
                dh
            });
            let q_f = q.slice(f * n_src, (f + 1) * n_src);
            let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
            process_mass_weighted_fct_field(
                &plan_1st,
                &hi_mw_plan,
                &tgt_areas,
                q_f,
                &dp_input,
                f,
                mask_f,
                &mut q_out_f,
                dp_out_f.as_mut(),
                limiter,
                missing_mode,
                options,
                empty_error,
                empty_fill,
                par_inner,
                &has_empty,
                &mut scratch,
            );
        }
    }

    if empty_error && has_empty.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(
            "mass_weighted_conservative_interpolate encountered target cell(s) with non-positive or missing dp_tgt".to_string(),
        ));
    }
    Ok((q_out, dp_out))
}

/// Fused mass-weighted conservative remapping `(nfields, n_src) -> (nfields, n_tgt)` with
/// CAAS or FCT property preservation over target cell weights `w_j = A_j * dp_tgt_j`.
///
/// Remaps tracer mass `q * dp` conservatively using `order` (`1` or `2` with `limiter`),
/// normalizes by conservatively remapped target pressure thickness `dp_tgt`, and enforces
/// local/global bounds and optional `[min_val, max_val]` without sacrificing `< 1e-14`
/// global tracer mass conservation.
#[allow(clippy::too_many_arguments)]
pub fn apply_mass_weighted_conservative_fct_batch<T: ZeroAllocFloat>(
    q: &[T],
    dp_input: MassWeightDpInput<'_, T>,
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    empty_error: bool,
    empty_fill: f64,
    return_dp: bool,
    options: &PropertyPreservationOptions,
) -> Result<(Vec<T>, Option<Vec<T>>)> {
    options.validate()?;
    if options.mode == PropertyPreservation::None && nfields > 0 {
        return crate::conservative_2nd::apply_mass_weighted_conservative_batch(
            q,
            dp_input,
            nfields,
            src,
            tgt,
            order,
            limiter,
            src_mask,
            missing_mode,
            empty_error,
            empty_fill,
            return_dp,
        );
    }
    let dp_erased = MwDpErased::from_dp_input(dp_input);
    let (q_out, dp_out) = apply_mass_weighted_conservative_fct_impl(
        FloatSliceIn::from_slice(q),
        dp_erased,
        nfields,
        src,
        tgt,
        order,
        limiter,
        src_mask,
        missing_mode,
        empty_error,
        empty_fill,
        return_dp,
        options,
    )?;
    Ok((q_out.into_typed(), dp_out.map(OwnedFloatVec::into_typed)))
}

// ============================================================================
// Standalone CAAS Filter (`caas_filter`)
// ============================================================================

#[derive(Clone, Copy)]
pub enum CaasAuxSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> CaasAuxSlice<'a> {
    #[inline]
    fn into_slice_in(self) -> FloatSliceIn<'a> {
        match self {
            Self::F32(s) => FloatSliceIn::F32(s),
            Self::F64(s) => FloatSliceIn::F64(s),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_caas_filter_core(
    work: &mut [f64],
    w_f: WeightSlice<'_>,
    lo_src: Option<FloatSliceIn<'_>>,
    hi_src: Option<FloatSliceIn<'_>>,
    use_global_bounds: bool,
    min_val: Option<f64>,
    max_val: Option<f64>,
    lo_buf: &mut Vec<f64>,
    hi_buf: &mut Vec<f64>,
    par: bool,
) {
    let n_pts = work.len();
    let bounds = if lo_src.is_some() || hi_src.is_some() {
        if lo_buf.len() != n_pts {
            lo_buf.resize(n_pts, f64::NEG_INFINITY);
            hi_buf.resize(n_pts, f64::INFINITY);
        }
        let (glo, ghi) = if use_global_bounds && (lo_src.is_none() || hi_src.is_none()) {
            compute_global_extrema(work, None, None, None, par)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        for j in 0..n_pts {
            let l0 = lo_src.map_or(glo, |a| a.get_f64(j));
            let h0 = hi_src.map_or(ghi, |a| a.get_f64(j));
            if !l0.is_nan() && !h0.is_nan() {
                let (lo, hi) = intersect_bounds(l0, h0, min_val, max_val);
                lo_buf[j] = lo;
                hi_buf[j] = hi;
            } else {
                lo_buf[j] = f64::NAN;
                hi_buf[j] = f64::NAN;
            }
        }
        BoundSlice::Local(lo_buf.as_slice(), hi_buf.as_slice())
    } else if use_global_bounds {
        let (glo, ghi) = compute_global_extrema(work, None, min_val, max_val, par);
        BoundSlice::Global(glo, ghi)
    } else {
        let (glo, ghi) = intersect_bounds(f64::NEG_INFINITY, f64::INFINITY, min_val, max_val);
        BoundSlice::Global(glo, ghi)
    };
    caas_redistribute_in_place(work, w_f, bounds, None, par);
}

#[allow(clippy::too_many_arguments)]
fn apply_caas_filter_impl(
    values: FloatSliceIn<'_>,
    nfields: usize,
    n_pts: usize,
    weights: Option<FloatSliceIn<'_>>,
    lo_arr: Option<FloatSliceIn<'_>>,
    hi_arr: Option<FloatSliceIn<'_>>,
    use_global_bounds: bool,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> Result<OwnedFloatVec> {
    let is_f64 = values.is_f64();
    PropertyPreservationOptions {
        mode: PropertyPreservation::Caas,
        bounds: ExtremaBounds::Global,
        min_val,
        max_val,
    }
    .validate()?;

    let expected = n_pts.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument("caas_filter batch size overflows usize".to_string())
    })?;
    if values.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} elements ({nfields} fields x {n_pts} pts)"),
            format!("{} elements", values.len()),
        ));
    }
    let check_opt = |arr: Option<FloatSliceIn<'_>>, name: &str| -> Result<bool> {
        match arr {
            None => Ok(false),
            Some(s) if s.len() == n_pts => Ok(false),
            Some(s) if s.len() == expected => Ok(true),
            Some(s) => Err(FullposError::dim_mismatch(
                format!("{n_pts} or {expected} {name}"),
                format!("{} {name}", s.len()),
            )),
        }
    };
    let per_field_w = check_opt(weights, "weights")?;
    let per_field_lo = check_opt(lo_arr, "lower bounds")?;
    let per_field_hi = check_opt(hi_arr, "upper bounds")?;

    if nfields == 0 {
        return Ok(OwnedFloatVec::zeroed(is_f64, 0));
    }
    let mut out = OwnedFloatVec::zeroed(is_f64, expected);
    if n_pts == 0 {
        return Ok(out);
    }

    let process_one = |f: usize,
                       src_f: FloatSliceIn<'_>,
                       out_f: &mut FloatSliceOut<'_>,
                       work_buf: &mut Vec<f64>,
                       w_buf: &mut Vec<f64>,
                       lo_buf: &mut Vec<f64>,
                       hi_buf: &mut Vec<f64>,
                       par: bool| {
        let w_f = match weights.map(|s| {
            if per_field_w {
                s.slice(f * n_pts, (f + 1) * n_pts)
            } else {
                s
            }
        }) {
            None => WeightSlice::Uniform,
            Some(FloatSliceIn::F64(w)) => WeightSlice::Slice(w),
            Some(FloatSliceIn::F32(w)) => {
                if w_buf.len() != n_pts {
                    w_buf.resize(n_pts, 0.0);
                }
                FloatSliceIn::F32(w).copy_to_f64(w_buf.as_mut_slice(), par);
                WeightSlice::Slice(w_buf.as_slice())
            }
        };
        let lo_src = lo_arr.map(|s| {
            if per_field_lo {
                s.slice(f * n_pts, (f + 1) * n_pts)
            } else {
                s
            }
        });
        let hi_src = hi_arr.map(|s| {
            if per_field_hi {
                s.slice(f * n_pts, (f + 1) * n_pts)
            } else {
                s
            }
        });

        if let Some(out_f64) = out_f.as_f64_mut() {
            src_f.copy_to_f64(out_f64, par);
            run_caas_filter_core(
                out_f64,
                w_f,
                lo_src,
                hi_src,
                use_global_bounds,
                min_val,
                max_val,
                lo_buf,
                hi_buf,
                par,
            );
        } else {
            if work_buf.len() != n_pts {
                work_buf.resize(n_pts, 0.0);
            }
            src_f.copy_to_f64(work_buf.as_mut_slice(), par);
            run_caas_filter_core(
                work_buf.as_mut_slice(),
                w_f,
                lo_src,
                hi_src,
                use_global_bounds,
                min_val,
                max_val,
                lo_buf,
                hi_buf,
                par,
            );
            out_f.store_f64(work_buf.as_slice(), par);
        }
    };

    let n_threads = fullpos_core::active_rayon_threads();
    if nfields > 1 && should_parallelize(expected) && nfields >= n_threads {
        let jobs = build_out_jobs(out.as_out_mut(), nfields, n_pts);
        par_for_each_vec_with_scratch(
            jobs,
            true,
            || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            |(f0, count, mut out_chunk), (wb, w_b, lb, hb)| {
                let mut rem = out_chunk.reborrow_mut();
                for k in 0..count {
                    let f = f0 + k;
                    let (mut out_f, next) = rem.split_at_mut(n_pts);
                    rem = next;
                    let src_f = values.slice(f * n_pts, (f + 1) * n_pts);
                    process_one(f, src_f, &mut out_f, wb, w_b, lb, hb, false);
                }
            },
        );
    } else {
        let par_inner = should_parallelize(expected);
        let (mut wb, mut w_b, mut lb, mut hb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut rem = out.as_out_mut();
        for f in 0..nfields {
            let (mut out_f, next) = rem.split_at_mut(n_pts);
            rem = next;
            let src_f = values.slice(f * n_pts, (f + 1) * n_pts);
            process_one(
                f, src_f, &mut out_f, &mut wb, &mut w_b, &mut lb, &mut hb, par_inner,
            );
        }
    }

    Ok(out)
}

/// Standalone Clip-And-Assured-Sum (CAAS) mass-conserving bounds filter over a batch of
/// fields `(nfields, n_pts)` accepting native `f32`/`f64` auxiliary slices.
#[allow(clippy::too_many_arguments)]
pub fn apply_caas_filter_batch_slices<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    n_pts: usize,
    weights: Option<CaasAuxSlice<'_>>,
    lo_arr: Option<CaasAuxSlice<'_>>,
    hi_arr: Option<CaasAuxSlice<'_>>,
    use_global_bounds: bool,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> Result<Vec<T>> {
    apply_caas_filter_impl(
        FloatSliceIn::from_slice(values),
        nfields,
        n_pts,
        weights.map(CaasAuxSlice::into_slice_in),
        lo_arr.map(CaasAuxSlice::into_slice_in),
        hi_arr.map(CaasAuxSlice::into_slice_in),
        use_global_bounds,
        min_val,
        max_val,
    )
    .map(OwnedFloatVec::into_typed)
}

/// Standalone Clip-And-Assured-Sum (CAAS) mass-conserving bounds filter over a batch of
/// fields `(nfields, n_pts)`.
///
/// - `weights`: `None` (uniform `1.0`), shared `(n_pts,)`, or per-field `(nfields, n_pts)`.
/// - `lo_arr` / `hi_arr`: optional explicit per-cell bounds (`(n_pts,)` or `(nfields, n_pts)`).
/// - `use_global_bounds`: when `true`, computes field `[min, max]` over active finite cells and
///   intersects with `min_val`/`max_val`; when `false`, uses `[min_val or -inf, max_val or +inf]`.
#[allow(clippy::too_many_arguments)]
pub fn apply_caas_filter_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    n_pts: usize,
    weights: Option<&[f64]>,
    lo_arr: Option<&[f64]>,
    hi_arr: Option<&[f64]>,
    use_global_bounds: bool,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> Result<Vec<T>> {
    apply_caas_filter_impl(
        FloatSliceIn::from_slice(values),
        nfields,
        n_pts,
        weights.map(FloatSliceIn::F64),
        lo_arr.map(FloatSliceIn::F64),
        hi_arr.map(FloatSliceIn::F64),
        use_global_bounds,
        min_val,
        max_val,
    )
    .map(OwnedFloatVec::into_typed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conservative::{grid_cell_areas, ConservativeGrid};
    use fullpos_core::{HealpixGridSpec, HealpixOrder};

    fn make_ll_grid(nlat: usize, nlon: usize) -> ConservativeGrid {
        let dlat = core::f64::consts::PI / (nlat as f64);
        let dlon = (2.0 * core::f64::consts::PI) / (nlon as f64);
        let lats_rad: Vec<f64> = (0..nlat)
            .map(|j| 0.5 * core::f64::consts::PI - (j as f64 + 0.5) * dlat)
            .collect();
        let lons_rad: Vec<f64> = (0..nlon).map(|i| (i as f64) * dlon).collect();
        ConservativeGrid::RegularLatLon {
            lats_rad,
            lons_rad,
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        }
    }

    #[test]
    fn test_caas_and_fct_positivity_and_conservation() {
        let src = make_ll_grid(18, 36);
        let tgt = make_ll_grid(24, 48);
        let src_areas = grid_cell_areas(&src).unwrap();
        let tgt_areas = grid_cell_areas(&tgt).unwrap();

        // Sharp step tracer [0.0, 1.0]: unlimited 2nd-order undershoots < 0, CAAS/FCT fixes 100%.
        let mut vals = vec![0.0_f64; src.npoints()];
        for j in 5..12 {
            for i in 10..20 {
                vals[j * 36 + i] = 1.0;
            }
        }
        let src_mass: f64 = vals.iter().zip(&src_areas).map(|(v, a)| v * a).sum();

        let opts_none = PropertyPreservationOptions::default();
        let raw_2nd = apply_conservative_fct_batch(
            &vals,
            1,
            &src,
            &tgt,
            2,
            SlopeLimiter::None,
            None,
            MissingValueMode::Renormalize,
            &opts_none,
        )
        .unwrap();
        assert!(raw_2nd.iter().copied().fold(f64::INFINITY, f64::min) < -1.0e-4);

        for mode in [PropertyPreservation::Caas, PropertyPreservation::Fct] {
            for bounds in [ExtremaBounds::Local, ExtremaBounds::Global] {
                let opts = PropertyPreservationOptions {
                    mode,
                    bounds,
                    min_val: Some(0.0),
                    max_val: Some(1.0),
                };
                let out = apply_conservative_fct_batch(
                    &vals,
                    1,
                    &src,
                    &tgt,
                    2,
                    SlopeLimiter::None,
                    None,
                    MissingValueMode::Renormalize,
                    &opts,
                )
                .unwrap();
                let mn = out.iter().copied().fold(f64::INFINITY, f64::min);
                let mx = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                assert!(mn >= 0.0, "{mode:?} {bounds:?}: min={mn}");
                assert!(mx <= 1.0, "{mode:?} {bounds:?}: max={mx}");
                let tgt_mass: f64 = out.iter().zip(&tgt_areas).map(|(v, a)| v * a).sum();
                let rel = (tgt_mass - src_mass).abs() / src_mass;
                assert!(rel < 1.0e-14, "{mode:?} {bounds:?}: rel={rel}");
            }
        }
    }

    #[test]
    fn test_mass_weighted_fct_rejects_negative_dp_and_masks_zero_dp() {
        let src = make_ll_grid(18, 36);
        let tgt = make_ll_grid(12, 24);
        let n = src.npoints();
        let mut q: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) / 6.0).collect();
        let mut dp = vec![50.0_f64; n];
        let opts = PropertyPreservationOptions {
            mode: PropertyPreservation::Fct,
            bounds: ExtremaBounds::Global,
            min_val: None,
            max_val: None,
        };
        let run = |q: &[f64], dp: &[f64], order: u8| {
            apply_mass_weighted_conservative_fct_batch(
                q,
                MassWeightDpInput::Explicit { dp, shared: true },
                1,
                &src,
                &tgt,
                order,
                SlopeLimiter::None,
                None,
                MissingValueMode::Renormalize,
                false,
                f64::NAN,
                false,
                &opts,
            )
        };

        dp[3] = -95.0;
        for order in [1_u8, 2] {
            let err = run(&q, &dp, order).unwrap_err();
            assert!(matches!(err, FullposError::InvalidArgument(_)), "{err:?}");
        }
        let err_plain = apply_mass_weighted_conservative_fct_batch(
            &q,
            MassWeightDpInput::Explicit {
                dp: &dp,
                shared: true,
            },
            1,
            &src,
            &tgt,
            2,
            SlopeLimiter::None,
            None,
            MissingValueMode::Renormalize,
            false,
            f64::NAN,
            false,
            &PropertyPreservationOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err_plain, FullposError::InvalidArgument(_)));

        // A zero-mass cell carrying an outlier value must not widen the global bounds.
        dp[3] = 0.0;
        q[3] = 50.0;
        let (out, _) = run(&q, &dp, 2).unwrap();
        let mx = out
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let mn = out
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min);
        assert!(mx <= 1.0 + 1.0e-12, "max={mx}");
        assert!(mn >= -1.0e-12, "min={mn}");
    }

    #[test]
    fn test_healpix_nan_empty_and_f32() {
        let src = ConservativeGrid::Healpix(HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap());
        let tgt = make_ll_grid(12, 24);
        let mut vals = vec![1.5_f32; src.npoints()];
        vals[0] = f32::NAN;
        let opts = PropertyPreservationOptions {
            mode: PropertyPreservation::Fct,
            bounds: ExtremaBounds::Local,
            min_val: Some(0.0),
            max_val: None,
        };
        // Empty batch nfields=0
        let empty = apply_conservative_fct_batch::<f32>(
            &[],
            0,
            &src,
            &tgt,
            2,
            SlopeLimiter::None,
            None,
            MissingValueMode::Renormalize,
            &opts,
        )
        .unwrap();
        assert!(empty.is_empty());

        let out = apply_conservative_fct_batch(
            &vals,
            1,
            &src,
            &tgt,
            2,
            SlopeLimiter::None,
            None,
            MissingValueMode::MissingIfAny,
            &opts,
        )
        .unwrap();
        assert!(out.iter().any(|v| v.is_nan()));
        assert!(out.iter().filter(|v| v.is_finite()).all(|&v| v >= 0.0));
    }

    #[test]
    fn test_hybrid_sp_n_sp_fields_validation() {
        let src = make_ll_grid(8, 16);
        let tgt = make_ll_grid(8, 16);
        let n_src = src.npoints();
        let nlev = 2_usize;
        let inner_stride = 1_usize;
        let nfields = 8_usize; // expected_sp = 4
        let vals = vec![1.5_f64; nfields * n_src];
        let da = vec![5000.0_f64, 5000.0_f64];
        let db = vec![0.4_f64, 0.6_f64];
        let opts = PropertyPreservationOptions::default();

        for bad_sp_fields in [2_usize, 5_usize] {
            let sp = vec![101325.0_f64; bad_sp_fields * n_src];
            let err_2nd = crate::conservative_2nd::apply_mass_weighted_conservative_batch(
                &vals,
                MassWeightDpInput::HybridSp {
                    sp: &sp,
                    n_sp_fields: bad_sp_fields,
                    da: &da,
                    db: &db,
                    nlev,
                    inner_stride,
                },
                nfields,
                &src,
                &tgt,
                1,
                SlopeLimiter::None,
                None,
                MissingValueMode::Renormalize,
                false,
                f64::NAN,
                false,
            )
            .unwrap_err();
            assert!(
                matches!(err_2nd, FullposError::DimensionMismatch { .. }),
                "expected DimensionMismatch for n_sp_fields={bad_sp_fields}, got {err_2nd:?}"
            );

            let err_fct = apply_mass_weighted_conservative_fct_batch(
                &vals,
                MassWeightDpInput::HybridSp {
                    sp: &sp,
                    n_sp_fields: bad_sp_fields,
                    da: &da,
                    db: &db,
                    nlev,
                    inner_stride,
                },
                nfields,
                &src,
                &tgt,
                2,
                SlopeLimiter::None,
                None,
                MissingValueMode::Renormalize,
                false,
                f64::NAN,
                false,
                &opts,
            )
            .unwrap_err();
            assert!(
                matches!(err_fct, FullposError::DimensionMismatch { .. }),
                "expected DimensionMismatch for n_sp_fields={bad_sp_fields}, got {err_fct:?}"
            );
        }

        for good_sp_fields in [1_usize, 4_usize] {
            let sp = vec![101325.0_f64; good_sp_fields * n_src];
            let (q_2nd, _) = crate::conservative_2nd::apply_mass_weighted_conservative_batch(
                &vals,
                MassWeightDpInput::HybridSp {
                    sp: &sp,
                    n_sp_fields: good_sp_fields,
                    da: &da,
                    db: &db,
                    nlev,
                    inner_stride,
                },
                nfields,
                &src,
                &tgt,
                1,
                SlopeLimiter::None,
                None,
                MissingValueMode::Renormalize,
                false,
                f64::NAN,
                false,
            )
            .unwrap();
            assert_eq!(q_2nd.len(), nfields * tgt.npoints());
            assert!(q_2nd.iter().all(|v| (v - 1.5).abs() < 1e-12));

            let (q_fct, _) = apply_mass_weighted_conservative_fct_batch(
                &vals,
                MassWeightDpInput::HybridSp {
                    sp: &sp,
                    n_sp_fields: good_sp_fields,
                    da: &da,
                    db: &db,
                    nlev,
                    inner_stride,
                },
                nfields,
                &src,
                &tgt,
                2,
                SlopeLimiter::None,
                None,
                MissingValueMode::Renormalize,
                false,
                f64::NAN,
                false,
                &opts,
            )
            .unwrap();
            assert_eq!(q_fct.len(), nfields * tgt.npoints());
            assert!(q_fct.iter().all(|v| (v - 1.5).abs() < 1e-12));
        }
    }
}

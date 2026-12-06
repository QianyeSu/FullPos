//! Authentic ECMWF `MIR 1.30.2` `VoronoiMethod` & `VoronoiStatistics` horizontal regridding.
//!
//! Ported from unmodified upstream `ecmwf/mir` (`v1.30.2`):
//! - `src/mir/method/voronoi/VoronoiMethod.cc` — two-pass Voronoi assignment (input-to-target
//!   k-d tree partition + optional output-to-input nearest fallback for unassigned target cells)
//! - `src/mir/method/voronoi/VoronoiStatistics.cc` & `src/mir/method/solver/Statistics.cc` —
//!   per-cell reduction statistics (`Mean`, `WeightedMean`, `Sum`, `Min`, `Max`, `Count`,
//!   `Variance`, `StdDev`, `Median`, `MedianIntegral`, `Mode`, `ModeIntegral`, `ModeBoolean`)
//! - `src/mir/stats/detail/{CentralMomentsT.h,Counter.cc,ModeT.h,ModeT.cc}` — exact Pébay/Welford
//!   unbiased sample variance (`M2 / (n - 1)`), `lround` binning, and `disambiguate_max` tie rules
//! - `src/mir/method/MethodWeighted.cc` (`applyMasks`) — coastal LSM weight adjustment
//! - `src/mir/method/knn/pick/NClosestOrNearest.cc` — optional equidistant tie tolerance
//!
//! # Memory & Performance Design
//! - Parallel `O(N_src log N_tgt)` build using [`SphereKdTree`] with reusable [`KdScratch`]
//!   (zero per-point heap allocations during search) and counting-sort CSR assembly
//!   (zero per-cell `Vec` allocations, source indices strictly sorted ascending per target cell).
//! - Compact `u32` CSR storage (`row_ptr: Vec<u32>`, `src_idx: Vec<u32>` = **4 B/source** when
//!   unweighted; row-normalized `weights: Vec<f64>` allocated only when `src_weights` or
//!   `lsm_weight_adjustment` is active).
//! - Branch-minimal IEEE-754 fast paths on NaN-free cells (zero per-element `is_finite()` branch
//!   and zero divisions for `WeightedMean`), with exact missing-value renormalization fallback.
//! - Native `f32`/`f64` streaming with Rayon parallelization and `for_each_init` thread-local
//!   reusable scratch for order/mode statistics (`0` per-cell or per-field allocations).
//! - Strictly bounded LRU [`VoronoiPlanCache`] (`MAX_CACHED_PLANS = 8`) with compact 256-bit
//!   fingerprints (`~96 B` key RAM, zero full-coordinate copies), cleared by [`clear_voronoi_caches`].

use std::sync::{Arc, Mutex, OnceLock};

use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{should_parallelize, MAX_CACHED_PLANS};
use crate::spatial::{
    approx_eq_d2, arc_m_to_unit_chord2, chord_m_to_unit_chord2, latlon_to_unit_xyz, KdScratch,
    SphereKdTree, EARTH_RADIUS_M,
};

/// Target-cell tile size for single/few-field parallel execution.
const VORONOI_TARGET_TILE: usize = 4_096;

/// Source-point chunk size for parallel Pass 1 k-d tree queries.
const VORONOI_BUILD_CHUNK: usize = 4_096;

/// Small-cell cutoff below which sorting in L1 cache beats quickselect for `Median`.
const MEDIAN_SORT_CUTOFF: usize = 32;

/// Statistical reduction supported by [`VoronoiPlan::apply_stats_single`] and
/// [`VoronoiPlan::apply_stats_batch`], matching ECMWF `MIR 1.30.2` `VoronoiStatistics` &
/// `mir/stats/field/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoronoiStat {
    /// Unweighted arithmetic mean over valid (finite) source points (`NaN` if 0 valid).
    Mean,
    /// Normalized source-weight / area-weighted mean (`NaN` if 0 valid weight; equals `Mean` when
    /// the plan has no explicit source weights or LSM weight adjustment).
    WeightedMean,
    /// Sum of valid source points (`NaN` if 0 valid, matching `MIR CentralMomentStats::Sum`).
    Sum,
    /// Minimum valid source point (`NaN` if 0 valid, matching `MIR CounterStats::Minimum`).
    Min,
    /// Maximum valid source point (`NaN` if 0 valid, matching `MIR CounterStats::Maximum`).
    Max,
    /// Count of valid (finite) source points as `f64` (`0.0` if empty or all `NaN`, matching
    /// `MIR CounterStats::Count`).
    Count,
    /// Unbiased sample variance `s^2 = M2 / (n - 1)` via Pébay/Welford one-pass algorithm
    /// (`MIR CentralMomentsT::variance`: `n == 0 => NaN`, `n == 1 => 0.0`).
    Variance,
    /// Sample standard deviation `sqrt(Variance)` (`MIR CentralMomentsT::standardDeviation`:
    /// `n == 0 => NaN`, `n == 1 => 0.0`).
    StdDev,
    /// Continuous floating-point median (`n == 0 => NaN`, odd `n => s[n/2]`,
    /// even `n => 0.5 * (s[n/2 - 1] + s[n/2])`).
    Median,
    /// Authentic `MIR 1.30.2` `median-integral` (`ModeT.cc:149-180`): rounds valid values with
    /// halfway-away-from-zero `round()` (`std::lround`) and resolves even-count ties via
    /// `disambiguate_max`.
    MedianIntegral,
    /// Discrete mode over finite values (`-0.0` normalized to `+0.0`), resolving frequency ties
    /// via `disambiguate_max` (`true` => larger value wins, matching `MIR Mode::bin()`).
    Mode,
    /// Authentic `MIR 1.30.2` `mode-integral` (`ModeT.h:715`): rounds valid values with `round()`
    /// (`std::lround`) and resolves frequency ties via `disambiguate_max`.
    ModeIntegral,
    /// Authentic `MIR 1.30.2` `mode-boolean` (`ModeT.h:135`, `ModeT.cc:139-145`): Boyer–Moore
    /// majority vote against `0.5` (`>= 0.5 => 1`, else `0`), breaking exact ties via
    /// `disambiguate_max`.
    ModeBoolean,
}

impl VoronoiStat {
    /// Parse a user-facing statistic name (case-insensitive, `-` and `_` normalized).
    pub fn parse(name: &str) -> Result<Self> {
        let key = name.trim().to_ascii_lowercase().replace('-', "_");
        match key.as_str() {
            "mean" | "average" | "avg" => Ok(Self::Mean),
            "weighted_mean" | "weighted" | "area_mean" => Ok(Self::WeightedMean),
            "sum" => Ok(Self::Sum),
            "min" | "minimum" => Ok(Self::Min),
            "max" | "maximum" => Ok(Self::Max),
            "count" => Ok(Self::Count),
            "variance" | "var" => Ok(Self::Variance),
            "stddev" | "std" | "standard_deviation" => Ok(Self::StdDev),
            "median" => Ok(Self::Median),
            "median_integral" => Ok(Self::MedianIntegral),
            "mode" => Ok(Self::Mode),
            "mode_integral" => Ok(Self::ModeIntegral),
            "mode_boolean" | "median_boolean" => Ok(Self::ModeBoolean),
            _ => Err(FullposError::InvalidArgument(format!(
                "unknown Voronoi statistic '{name}' (expected one of: mean, weighted_mean, sum, min, max, count, variance, stddev, median, median_integral, mode, mode_integral, mode_boolean)"
            ))),
        }
    }

    /// Canonical snake_case identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::WeightedMean => "weighted_mean",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Count => "count",
            Self::Variance => "variance",
            Self::StdDev => "stddev",
            Self::Median => "median",
            Self::MedianIntegral => "median_integral",
            Self::Mode => "mode",
            Self::ModeIntegral => "mode_integral",
            Self::ModeBoolean => "mode_boolean",
        }
    }

    #[inline]
    const fn needs_f64_scratch(self) -> bool {
        matches!(self, Self::Median | Self::Mode)
    }

    #[inline]
    const fn needs_i64_scratch(self) -> bool {
        matches!(self, Self::MedianIntegral | Self::ModeIntegral)
    }
}

/// Configuration for [`VoronoiPlan::build`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoronoiConfig {
    /// Optional maximum great-circle distance [m] for source-to-target assignment.
    /// Source points farther than `max_distance_m` from their nearest target cell are ignored.
    pub max_distance_m: Option<f64>,
    /// If `true`, run authentic `MIR 1.30.2` `VoronoiMethod::assemble` Pass 2 fallback: any target
    /// cell with zero assigned source points after Pass 1 is assigned its nearest source point(s)
    /// via a [`SphereKdTree`] built on the source grid.
    /// If `false` (default), unassigned target cells remain empty (`NaN`, or `0.0` for `Count`),
    /// preserving strict 1:1 Voronoi partition conservation.
    pub fill_unassigned_nearest: bool,
    /// Optional `MIR 1.30.2` `NClosestOrNearest(1, distance_tolerance_m)` equidistant tie tolerance
    /// [m]. When `None` (default), assigns each source point strictly to its single lowest-index
    /// nearest target cell (`SphereKdTree::nearest`). When `Some(tol_m)` (e.g. `Some(1.0)`),
    /// includes all equidistant points within `sqrt(d2_2) + tol_m` whenever the 1st and 2nd
    /// nearest squared chord distances agree within `tol_m^2` (verbatim `NClosestOrNearest.cc`).
    pub mir_tie_tolerance_m: Option<f64>,
    /// Coastal LSM policy when `src_lsm` and `tgt_lsm` are supplied:
    /// - `None` (default): strict coastal separation — land source points only partition over land
    ///   target cells and ocean source points only partition over ocean target cells (zero
    ///   land-sea leakage and exact per-mask conservation).
    /// - `Some(adj)` (e.g. `Some(0.2)`): verbatim `MIR 1.30.2` `MethodWeighted::applyMasks` —
    ///   build unified Voronoi cells, downweight mismatched-mask entries by `adj`, and renormalize
    ///   weights per target cell.
    pub lsm_weight_adjustment: Option<f64>,
    /// Tie-breaking rule for `MedianIntegral`, `Mode`, `ModeIntegral`, and `ModeBoolean`
    /// (`true` = larger value wins, matching `MIR 1.30.2` `mode-disambiguate-max = true`).
    pub disambiguate_max: bool,
}

impl Default for VoronoiConfig {
    fn default() -> Self {
        Self {
            max_distance_m: None,
            fill_unassigned_nearest: false,
            mir_tie_tolerance_m: None,
            lsm_weight_adjustment: None,
            disambiguate_max: true,
        }
    }
}

impl VoronoiConfig {
    /// Verbatim `ECMWF MIR 1.30.2` `VoronoiMethod` / `VoronoiStatistics` defaults:
    /// Pass 2 output-based fallback enabled, `distance-tolerance = 1.0 m`,
    /// `lsm-weight-adjustment = 0.2`, `mode-disambiguate-max = true`.
    pub fn mir_default() -> Self {
        Self {
            max_distance_m: None,
            fill_unassigned_nearest: true,
            mir_tie_tolerance_m: Some(1.0),
            lsm_weight_adjustment: Some(0.2),
            disambiguate_max: true,
        }
    }

    fn validate(&self) -> Result<()> {
        if let Some(d) = self.max_distance_m {
            if !d.is_finite() || d < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "voronoi max_distance_m must be finite and >= 0, got {d}"
                )));
            }
        }
        if let Some(tol) = self.mir_tie_tolerance_m {
            if !tol.is_finite() || tol < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "voronoi mir_tie_tolerance_m must be finite and >= 0, got {tol}"
                )));
            }
        }
        if let Some(adj) = self.lsm_weight_adjustment {
            if !adj.is_finite() || adj < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "voronoi lsm_weight_adjustment must be finite and >= 0, got {adj}"
                )));
            }
        }
        Ok(())
    }
}

/// Reusable, compact CSR Voronoi aggregation plan mapping `n_src` source points to `n_tgt` target
/// Voronoi cells.
#[derive(Debug, Clone)]
pub struct VoronoiPlan {
    pub(crate) n_src: usize,
    pub(crate) n_tgt: usize,
    /// CSR row offsets of length `n_tgt + 1`.
    pub(crate) row_ptr: Vec<u32>,
    /// Compact `u32` source point indices grouped by target cell (sorted ascending per cell).
    pub(crate) src_idx: Vec<u32>,
    /// Row-normalized per-entry weights (empty when unweighted).
    pub(crate) weights: Vec<f64>,
    /// True only when `weights` is non-empty and at least one populated cell has zero total weight
    /// (allows hoisting the `sum_w > 0.0` guard completely out of the 99.99% fast `WeightedMean` loop).
    has_zero_weight_row: bool,
    /// Number of target cells with `>= 1` assigned source point.
    n_populated: usize,
    /// Tie-breaking rule carried from [`VoronoiConfig::disambiguate_max`].
    disambiguate_max: bool,
}

/// Pick target index/indices for query `q` using either strict lowest-index `nearest` or
/// authentic `MIR 1.30.2` `NClosestOrNearest(1, tol_m)`.
#[inline]
fn pick_nearest_or_mir_ties(
    tree: &SphereKdTree,
    q: [f64; 3],
    max_chord2: f64,
    mir_tol_unit: Option<(f64, f64)>, // (tol_unit, tol2_unit)
    scratch: &mut KdScratch,
    buf: &mut Vec<(u32, f64)>,
) {
    buf.clear();
    if let Some((tol_u, tol2_u)) = mir_tol_unit {
        let k_req = if tree.len() >= 2 { 2 } else { 1 };
        tree.k_nearest(q, k_req, scratch, buf);
        if buf.is_empty() || buf[0].1 > max_chord2 {
            buf.clear();
            return;
        }
        if buf.len() == 2
            && ((buf[1].1 - buf[0].1).abs() <= tol2_u || approx_eq_d2(buf[0].1, buf[1].1))
        {
            let rad = buf[1].1.sqrt() + tol_u;
            let rad2 = (rad * rad).max(buf[1].1).min(max_chord2);
            tree.within_chord2_unsorted(q, rad2, scratch, buf);
            return;
        }
        buf.truncate(1);
    } else if let Some((idx, d2)) = tree.nearest(q, scratch) {
        if d2 <= max_chord2 {
            buf.push((idx, d2));
        }
    }
}

/// Build a sub-tree over points where `mask[i] == want` and return `(tree, local_to_global_u32)`.
fn build_masked_subtree(
    lats: &[f64],
    lons: &[f64],
    mask: &[bool],
    want: bool,
) -> Result<Option<(SphereKdTree, Vec<u32>)>> {
    let n_want = mask.iter().filter(|&&b| b == want).count();
    if n_want == 0 {
        return Ok(None);
    }
    let mut map = Vec::with_capacity(n_want);
    for (i, &m) in mask.iter().enumerate() {
        if m == want {
            map.push(i as u32);
        }
    }
    let coords: Vec<[f64; 3]> = if should_parallelize(mask.len()) {
        map.par_iter()
            .map(|&i| latlon_to_unit_xyz(lats[i as usize], lons[i as usize]))
            .collect()
    } else {
        map.iter()
            .map(|&i| latlon_to_unit_xyz(lats[i as usize], lons[i as usize]))
            .collect()
    };
    let tree = SphereKdTree::build_from_xyz(coords)?;
    Ok(Some((tree, map)))
}

/// Output of Pass 1 source-to-target assignment: primary target per source (`u32::MAX` if
/// unassigned) plus optional overflow `(tgt_idx, src_idx)` pairs from MIR equidistant ties.
type Pass1Assignment = (Vec<u32>, Vec<(u32, u32)>);

/// Run Pass 1 + optional Pass 2 queries over a unified or mask-filtered pair of point sets,
/// storing primary target in `assigned_tgt[j]` (or `u32::MAX`) and any rare equidistant overflow
/// pairs in `overflow_pairs` (empty unless `mir_tol_unit.is_some()`).
#[allow(clippy::too_many_arguments)]
fn assign_pass1_unified(
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_tree: &SphereKdTree,
    max_chord2: f64,
    mir_tol_unit: Option<(f64, f64)>,
) -> Pass1Assignment {
    let n_src = src_lats.len();
    let mut assigned_tgt = vec![u32::MAX; n_src];

    if mir_tol_unit.is_none() {
        // Ultra-fast strict 1:1 Voronoi path: zero overflow Vec, zero `buf` allocs!
        let run_chunk = |scratch: &mut KdScratch, start: usize, dst: &mut [u32]| {
            for (local_j, slot) in dst.iter_mut().enumerate() {
                let j = start + local_j;
                let q = latlon_to_unit_xyz(src_lats[j], src_lons[j]);
                if let Some((ti, d2)) = tgt_tree.nearest(q, scratch) {
                    if d2 <= max_chord2 {
                        *slot = ti;
                    }
                }
            }
        };
        if should_parallelize(n_src) {
            assigned_tgt
                .par_chunks_mut(VORONOI_BUILD_CHUNK)
                .enumerate()
                .for_each_init(KdScratch::new, |scratch, (ci, chunk)| {
                    run_chunk(scratch, ci * VORONOI_BUILD_CHUNK, chunk)
                });
        } else {
            let mut scratch = KdScratch::new();
            run_chunk(&mut scratch, 0, &mut assigned_tgt);
        }
        return (assigned_tgt, Vec::new());
    }

    // MIR `NClosestOrNearest(1, tol_m)` tie-tolerance path: primary goes in `assigned_tgt`,
    // rare equidistant extras collected lock-free per chunk.
    let overflow: Vec<(u32, u32)> = if should_parallelize(n_src) {
        assigned_tgt
            .par_chunks_mut(VORONOI_BUILD_CHUNK)
            .enumerate()
            .map_init(
                || (KdScratch::new(), Vec::<(u32, f64)>::with_capacity(8)),
                |(scratch, buf), (ci, chunk)| {
                    let start = ci * VORONOI_BUILD_CHUNK;
                    let mut local_extra = Vec::new();
                    for (local_j, slot) in chunk.iter_mut().enumerate() {
                        let j = start + local_j;
                        let q = latlon_to_unit_xyz(src_lats[j], src_lons[j]);
                        pick_nearest_or_mir_ties(
                            tgt_tree,
                            q,
                            max_chord2,
                            mir_tol_unit,
                            scratch,
                            buf,
                        );
                        if let Some(&(first_ti, _)) = buf.first() {
                            *slot = first_ti;
                            for &(extra_ti, _) in &buf[1..] {
                                local_extra.push((extra_ti, j as u32));
                            }
                        }
                    }
                    local_extra
                },
            )
            .flatten()
            .collect()
    } else {
        let mut scratch = KdScratch::new();
        let mut buf = Vec::with_capacity(8);
        let mut extra = Vec::new();
        for (j, slot) in assigned_tgt.iter_mut().enumerate() {
            let q = latlon_to_unit_xyz(src_lats[j], src_lons[j]);
            pick_nearest_or_mir_ties(
                tgt_tree,
                q,
                max_chord2,
                mir_tol_unit,
                &mut scratch,
                &mut buf,
            );
            if let Some(&(first_ti, _)) = buf.first() {
                *slot = first_ti;
                for &(extra_ti, _) in &buf[1..] {
                    extra.push((extra_ti, j as u32));
                }
            }
        }
        extra
    };

    (assigned_tgt, overflow)
}

/// Pass 1 assignment with strict coastal LSM separation (`lsm_weight_adjustment == None`):
/// land source points partition exclusively onto land target cells, and sea source points
/// partition exclusively onto sea target cells.
#[allow(clippy::too_many_arguments)]
fn assign_pass1_strict_lsm(
    src_lats: &[f64],
    src_lons: &[f64],
    src_lsm: &[bool],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    tgt_lsm: &[bool],
    max_chord2: f64,
    mir_tol_unit: Option<(f64, f64)>,
) -> Result<Pass1Assignment> {
    let need_land = src_lsm.iter().any(|&b| b);
    let need_sea = src_lsm.iter().any(|&b| !b);
    let land_tgt = if need_land {
        build_masked_subtree(tgt_lats, tgt_lons, tgt_lsm, true)?
    } else {
        None
    };
    let sea_tgt = if need_sea {
        build_masked_subtree(tgt_lats, tgt_lons, tgt_lsm, false)?
    } else {
        None
    };

    let n_src = src_lats.len();
    let mut assigned_tgt = vec![u32::MAX; n_src];

    let query_one = |j: usize,
                     scratch: &mut KdScratch,
                     buf: &mut Vec<(u32, f64)>,
                     slot: &mut u32,
                     extra: &mut Vec<(u32, u32)>| {
        let pair = if src_lsm[j] {
            land_tgt.as_ref()
        } else {
            sea_tgt.as_ref()
        };
        let Some((tree, map)) = pair else {
            return;
        };
        let q = latlon_to_unit_xyz(src_lats[j], src_lons[j]);
        if mir_tol_unit.is_none() {
            if let Some((local_ti, d2)) = tree.nearest(q, scratch) {
                if d2 <= max_chord2 {
                    *slot = map[local_ti as usize];
                }
            }
        } else {
            pick_nearest_or_mir_ties(tree, q, max_chord2, mir_tol_unit, scratch, buf);
            if let Some(&(first_local, _)) = buf.first() {
                *slot = map[first_local as usize];
                for &(extra_local, _) in &buf[1..] {
                    extra.push((map[extra_local as usize], j as u32));
                }
            }
        }
    };

    let overflow: Vec<(u32, u32)> = if should_parallelize(n_src) {
        assigned_tgt
            .par_chunks_mut(VORONOI_BUILD_CHUNK)
            .enumerate()
            .map_init(
                || (KdScratch::new(), Vec::<(u32, f64)>::with_capacity(8)),
                |(scratch, buf), (ci, chunk)| {
                    let start = ci * VORONOI_BUILD_CHUNK;
                    let mut local_extra = Vec::new();
                    for (local_j, slot) in chunk.iter_mut().enumerate() {
                        query_one(start + local_j, scratch, buf, slot, &mut local_extra);
                    }
                    local_extra
                },
            )
            .flatten()
            .collect()
    } else {
        let mut scratch = KdScratch::new();
        let mut buf = Vec::with_capacity(8);
        let mut extra = Vec::new();
        for (j, slot) in assigned_tgt.iter_mut().enumerate() {
            query_one(j, &mut scratch, &mut buf, slot, &mut extra);
        }
        extra
    };

    Ok((assigned_tgt, overflow))
}

/// Pass 2 fallback (`VoronoiMethod.cc:92-123`): for every target cell `ti` in `unassigned_tgts`
/// that received 0 source points in Pass 1, query a [`SphereKdTree`] on the source grid.
#[allow(clippy::too_many_arguments)]
fn assign_pass2_unassigned(
    unassigned_tgts: &[u32],
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    strict_lsm: Option<(&[bool], &[bool])>,
    max_chord2: f64,
    mir_tol_unit: Option<(f64, f64)>,
) -> Result<Vec<(u32, u32)>> {
    if unassigned_tgts.is_empty() {
        return Ok(Vec::new());
    }

    if let Some((src_lsm, tgt_lsm)) = strict_lsm {
        let need_land = unassigned_tgts.iter().any(|&ti| tgt_lsm[ti as usize]);
        let need_sea = unassigned_tgts.iter().any(|&ti| !tgt_lsm[ti as usize]);
        let land_src = if need_land {
            build_masked_subtree(src_lats, src_lons, src_lsm, true)?
        } else {
            None
        };
        let sea_src = if need_sea {
            build_masked_subtree(src_lats, src_lons, src_lsm, false)?
        } else {
            None
        };

        let run_one = |ti: u32,
                       scratch: &mut KdScratch,
                       buf: &mut Vec<(u32, f64)>,
                       out: &mut Vec<(u32, u32)>| {
            let pair = if tgt_lsm[ti as usize] {
                land_src.as_ref()
            } else {
                sea_src.as_ref()
            };
            let Some((tree, map)) = pair else {
                return;
            };
            let q = latlon_to_unit_xyz(tgt_lats[ti as usize], tgt_lons[ti as usize]);
            pick_nearest_or_mir_ties(tree, q, max_chord2, mir_tol_unit, scratch, buf);
            for &(local_j, _) in buf.iter() {
                out.push((ti, map[local_j as usize]));
            }
        };

        let pairs: Vec<(u32, u32)> = if should_parallelize(unassigned_tgts.len()) {
            unassigned_tgts
                .par_chunks(VORONOI_BUILD_CHUNK)
                .map_init(
                    || (KdScratch::new(), Vec::<(u32, f64)>::with_capacity(8)),
                    |(scratch, buf), chunk| {
                        let mut local = Vec::with_capacity(chunk.len());
                        for &ti in chunk {
                            run_one(ti, scratch, buf, &mut local);
                        }
                        local
                    },
                )
                .flatten()
                .collect()
        } else {
            let mut scratch = KdScratch::new();
            let mut buf = Vec::with_capacity(8);
            let mut pairs = Vec::with_capacity(unassigned_tgts.len());
            for &ti in unassigned_tgts {
                run_one(ti, &mut scratch, &mut buf, &mut pairs);
            }
            pairs
        };
        return Ok(pairs);
    }

    // Unified source k-d tree (verbatim MIR VoronoiMethod.cc:98-122)
    let src_tree = SphereKdTree::build(src_lats, src_lons)?;
    let pairs: Vec<(u32, u32)> = if should_parallelize(unassigned_tgts.len()) {
        unassigned_tgts
            .par_chunks(VORONOI_BUILD_CHUNK)
            .map_init(
                || (KdScratch::new(), Vec::<(u32, f64)>::with_capacity(8)),
                |(scratch, buf), chunk| {
                    let mut local = Vec::with_capacity(chunk.len());
                    for &ti in chunk {
                        let q = latlon_to_unit_xyz(tgt_lats[ti as usize], tgt_lons[ti as usize]);
                        pick_nearest_or_mir_ties(
                            &src_tree,
                            q,
                            max_chord2,
                            mir_tol_unit,
                            scratch,
                            buf,
                        );
                        for &(j, _) in buf.iter() {
                            local.push((ti, j));
                        }
                    }
                    local
                },
            )
            .flatten()
            .collect()
    } else {
        let mut scratch = KdScratch::new();
        let mut buf = Vec::with_capacity(8);
        let mut pairs = Vec::with_capacity(unassigned_tgts.len());
        for &ti in unassigned_tgts {
            let q = latlon_to_unit_xyz(tgt_lats[ti as usize], tgt_lons[ti as usize]);
            pick_nearest_or_mir_ties(
                &src_tree,
                q,
                max_chord2,
                mir_tol_unit,
                &mut scratch,
                &mut buf,
            );
            for &(j, _) in buf.iter() {
                pairs.push((ti, j));
            }
        }
        pairs
    };
    Ok(pairs)
}

impl VoronoiPlan {
    /// Build a compact, reusable CSR Voronoi plan mapping source points `(src_lats_rad,
    /// src_lons_rad)` onto target Voronoi cells `(tgt_lats_rad, tgt_lons_rad)`.
    ///
    /// Uses `O(N_src log N_tgt)` parallel [`SphereKdTree`] lookup and counting-sort CSR assembly
    /// with zero per-cell `Vec` allocations during build.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        src_weights: Option<&[f64]>,
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        config: &VoronoiConfig,
    ) -> Result<Self> {
        config.validate()?;
        let n_src = src_lats_rad.len();
        let n_tgt = tgt_lats_rad.len();
        if n_src == 0 || n_tgt == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "voronoi requires non-empty source and target point sets, got ({n_src}, {n_tgt})"
            )));
        }
        if src_lons_rad.len() != n_src {
            return Err(FullposError::dim_mismatch(
                format!("src_lons_rad length {n_src}"),
                src_lons_rad.len().to_string(),
            ));
        }
        if tgt_lons_rad.len() != n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("tgt_lons_rad length {n_tgt}"),
                tgt_lons_rad.len().to_string(),
            ));
        }
        if n_src > u32::MAX as usize || n_tgt > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "voronoi point count exceeds u32::MAX".to_string(),
            ));
        }
        if let Some(w) = src_weights {
            if w.len() != n_src {
                return Err(FullposError::dim_mismatch(
                    format!("src_weights length {n_src}"),
                    w.len().to_string(),
                ));
            }
            for (j, &wj) in w.iter().enumerate() {
                if !wj.is_finite() || wj < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "voronoi src_weights[{j}] must be finite and >= 0, got {wj}"
                    )));
                }
            }
        }
        let lsm_pair = match (src_lsm, tgt_lsm) {
            (None, None) => None,
            (Some(sl), Some(tl)) => {
                if sl.len() != n_src || tl.len() != n_tgt {
                    return Err(FullposError::dim_mismatch(
                        format!("LSM lengths ({n_src}, {n_tgt})"),
                        format!("({}, {})", sl.len(), tl.len()),
                    ));
                }
                Some((sl, tl))
            }
            _ => {
                return Err(FullposError::InvalidArgument(
                    "voronoi requires either both src_lsm and tgt_lsm or neither".to_string(),
                ));
            }
        };

        // Validate finite source coordinates (SphereKdTree::build validates target coordinates).
        for (j, (&lat, &lon)) in src_lats_rad.iter().zip(src_lons_rad.iter()).enumerate() {
            if !lat.is_finite() || !lon.is_finite() {
                return Err(FullposError::InvalidGrid(format!(
                    "voronoi non-finite source coordinate at index {j}: ({lat}, {lon})"
                )));
            }
        }

        let max_chord2 = config
            .max_distance_m
            .map_or(f64::INFINITY, arc_m_to_unit_chord2);
        let mir_tol_unit = config
            .mir_tie_tolerance_m
            .map(|tol_m| (tol_m / EARTH_RADIUS_M, chord_m_to_unit_chord2(tol_m)));

        // Strict LSM separation when LSM provided without MIR weight adjustment;
        // unified Voronoi + `MethodWeighted::applyMasks` when `lsm_weight_adjustment.is_some()`.
        let strict_lsm = if config.lsm_weight_adjustment.is_none() {
            lsm_pair
        } else {
            None
        };

        // 1. Pass 1: Input-to-target Voronoi assignment
        let (assigned_tgt, overflow_p1) = if let Some((sl, tl)) = strict_lsm {
            // Also validate target coordinates up front since build_masked_subtree only inserts
            // finite coords via latlon_to_unit_xyz.
            for (i, (&lat, &lon)) in tgt_lats_rad.iter().zip(tgt_lons_rad.iter()).enumerate() {
                if !lat.is_finite() || !lon.is_finite() {
                    return Err(FullposError::InvalidGrid(format!(
                        "voronoi non-finite target coordinate at index {i}: ({lat}, {lon})"
                    )));
                }
            }
            assign_pass1_strict_lsm(
                src_lats_rad,
                src_lons_rad,
                sl,
                tgt_lats_rad,
                tgt_lons_rad,
                tl,
                max_chord2,
                mir_tol_unit,
            )?
        } else {
            let tgt_tree = SphereKdTree::build(tgt_lats_rad, tgt_lons_rad)?;
            assign_pass1_unified(
                src_lats_rad,
                src_lons_rad,
                &tgt_tree,
                max_chord2,
                mir_tol_unit,
            )
        };

        // 2. Count per-target degrees (O(n_src + overflow_p1))
        let mut counts = vec![0_u32; n_tgt];
        for &ti in &assigned_tgt {
            if ti != u32::MAX {
                counts[ti as usize] += 1;
            }
        }
        for &(ti, _) in &overflow_p1 {
            counts[ti as usize] += 1;
        }

        // 3. Optional Pass 2 (authentic MIR 1.30.2 `VoronoiMethod::assemble` output fallback)
        let mut fallback_p2 = Vec::new();
        if config.fill_unassigned_nearest {
            let unassigned: Vec<u32> = counts
                .iter()
                .enumerate()
                .filter_map(|(i, &c)| if c == 0 { Some(i as u32) } else { None })
                .collect();
            if !unassigned.is_empty() {
                fallback_p2 = assign_pass2_unassigned(
                    &unassigned,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    strict_lsm,
                    max_chord2,
                    mir_tol_unit,
                )?;
                for &(ti, _) in &fallback_p2 {
                    counts[ti as usize] += 1;
                }
            }
        }

        // 4. Counting-sort CSR prefix sum (`row_ptr: Vec<u32>`, zero per-cell `Vec` allocs!)
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0_u32);
        let mut total_nnz = 0_usize;
        let mut n_populated = 0_usize;
        for &c in &counts {
            if c > 0 {
                n_populated += 1;
            }
            total_nnz = total_nnz
                .checked_add(c as usize)
                .ok_or_else(|| FullposError::InvalidGrid("voronoi nnz overflow".to_string()))?;
            if total_nnz > u32::MAX as usize {
                return Err(FullposError::InvalidGrid(
                    "voronoi nnz exceeds u32::MAX".to_string(),
                ));
            }
            row_ptr.push(total_nnz as u32);
        }

        // Reuse `counts` buffer as write cursor initialized to `row_ptr[..n_tgt]`!
        counts.copy_from_slice(&row_ptr[..n_tgt]);
        let mut src_idx = vec![0_u32; total_nnz];

        // Scatter Pass 1 in ascending `j` order -> every cell's slice is ALREADY sorted ascending!
        for (j, &ti) in assigned_tgt.iter().enumerate() {
            if ti != u32::MAX {
                let pos = counts[ti as usize] as usize;
                counts[ti as usize] += 1;
                src_idx[pos] = j as u32;
            }
        }
        let has_overflow_or_p2 = !overflow_p1.is_empty() || !fallback_p2.is_empty();
        for &(ti, j) in &overflow_p1 {
            let pos = counts[ti as usize] as usize;
            counts[ti as usize] += 1;
            src_idx[pos] = j;
        }
        for &(ti, j) in &fallback_p2 {
            let pos = counts[ti as usize] as usize;
            counts[ti as usize] += 1;
            src_idx[pos] = j;
        }
        drop(counts);
        drop(assigned_tgt);

        // If Pass 1 overflow or Pass 2 added multiple entries to a row, ensure ascending `src_idx`
        // (deterministic summation & matches MIR `std::set<Biplet>` order bit-for-bit).
        if has_overflow_or_p2 {
            for i in 0..n_tgt {
                let s = row_ptr[i] as usize;
                let e = row_ptr[i + 1] as usize;
                if e - s > 1 {
                    let slice = &mut src_idx[s..e];
                    if slice.windows(2).any(|w| w[0] > w[1]) {
                        slice.sort_unstable();
                    }
                }
            }
        }

        // 5. Optional row-normalized weights (`src_weights` and/or MIR `lsm_weight_adjustment`).
        //    Skip allocating `weights` when `src_weights` is `None` and either `lsm_adj == 1.0`
        //    or zero rows contain any LSM mismatch (saves 8 B/nnz on e.g. ocean-only ORCA->ocean).
        let lsm_adj = if lsm_pair.is_some() {
            config.lsm_weight_adjustment.filter(|&a| a != 1.0)
        } else {
            None
        };
        let has_lsm_mismatch = match (lsm_pair, lsm_adj) {
            (Some((sl, tl)), Some(_)) if src_weights.is_none() => (0..n_tgt).any(|i| {
                let s = row_ptr[i] as usize;
                let e = row_ptr[i + 1] as usize;
                let t_flag = tl[i];
                src_idx[s..e].iter().any(|&j| sl[j as usize] != t_flag)
            }),
            _ => lsm_adj.is_some(),
        };
        let need_weights = src_weights.is_some() || has_lsm_mismatch;
        let mut has_zero_weight_row = false;
        let weights = if need_weights {
            let mut w_out = vec![0.0_f64; total_nnz];
            for i in 0..n_tgt {
                let s = row_ptr[i] as usize;
                let e = row_ptr[i + 1] as usize;
                if s == e {
                    continue;
                }
                let mut row_sum = 0.0_f64;
                for p in s..e {
                    let j = src_idx[p] as usize;
                    let mut w = src_weights.map_or(1.0, |sw| sw[j]);
                    if let (Some((sl, tl)), Some(adj)) = (lsm_pair, lsm_adj) {
                        if sl[j] != tl[i] {
                            w *= adj;
                        }
                    }
                    w_out[p] = w;
                    row_sum += w;
                }
                if row_sum > 0.0 {
                    let inv_sum = 1.0 / row_sum;
                    for wk in &mut w_out[s..e] {
                        *wk *= inv_sum;
                    }
                } else {
                    has_zero_weight_row = true;
                }
            }
            w_out
        } else {
            Vec::new()
        };

        Ok(Self {
            n_src,
            n_tgt,
            row_ptr,
            src_idx,
            weights,
            has_zero_weight_row,
            n_populated,
            disambiguate_max: config.disambiguate_max,
        })
    }

    /// Number of source grid points.
    #[inline]
    pub fn n_src(&self) -> usize {
        self.n_src
    }

    /// Number of target Voronoi cells.
    #[inline]
    pub fn n_tgt(&self) -> usize {
        self.n_tgt
    }

    /// Total number of source-to-target CSR assignments.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.src_idx.len()
    }

    /// Number of target Voronoi cells that received at least one source point.
    #[inline]
    pub fn n_populated(&self) -> usize {
        self.n_populated
    }

    /// Return `true` when explicit source weights or MIR LSM weight adjustment are stored.
    #[inline]
    pub fn is_weighted(&self) -> bool {
        !self.weights.is_empty()
    }

    /// CSR row offsets of length `n_tgt + 1`.
    #[inline]
    pub fn row_ptr(&self) -> &[u32] {
        &self.row_ptr
    }

    /// Compact `u32` source indices grouped by target cell.
    #[inline]
    pub fn src_idx(&self) -> &[u32] {
        &self.src_idx
    }

    /// Row-normalized per-entry weights (empty when unweighted).
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Source indices assigned to target Voronoi cell `tgt_idx`.
    #[inline]
    pub fn cell_sources(&self, tgt_idx: usize) -> &[u32] {
        let s = self.row_ptr[tgt_idx] as usize;
        let e = self.row_ptr[tgt_idx + 1] as usize;
        &self.src_idx[s..e]
    }

    /// Apply default Voronoi aggregation to a single field (`WeightedMean` when weighted, else `Mean`).
    pub fn apply_single<T: FullposFloat>(&self, values: &[T]) -> Result<Vec<T>> {
        self.apply_single_with_mode(values, MissingValueMode::Renormalize)
    }

    /// Apply default Voronoi aggregation to a single field with an explicit [`MissingValueMode`].
    pub fn apply_single_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        let stat = if self.is_weighted() {
            VoronoiStat::WeightedMean
        } else {
            VoronoiStat::Mean
        };
        self.apply_stats_single_with_mode(values, stat, missing_mode)
    }

    /// Apply default Voronoi aggregation to a C-contiguous batch `(nfields, n_src) -> (nfields, n_tgt)`.
    pub fn apply_batch<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        self.apply_batch_with_mode(values, nfields, MissingValueMode::Renormalize)
    }

    /// Apply default Voronoi aggregation to a C-contiguous batch `(nfields, n_src) -> (nfields, n_tgt)`
    /// with an explicit [`MissingValueMode`].
    pub fn apply_batch_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        let stat = if self.is_weighted() {
            VoronoiStat::WeightedMean
        } else {
            VoronoiStat::Mean
        };
        self.apply_stats_batch_with_mode(values, nfields, stat, missing_mode)
    }

    /// Apply a specific [`VoronoiStat`] reduction to a single field `(n_src,) -> (n_tgt,)`.
    pub fn apply_stats_single<T: FullposFloat>(
        &self,
        values: &[T],
        stat: VoronoiStat,
    ) -> Result<Vec<T>> {
        self.apply_stats_single_with_mode(values, stat, MissingValueMode::Renormalize)
    }

    /// Apply a specific [`VoronoiStat`] reduction to a single field with an explicit [`MissingValueMode`].
    pub fn apply_stats_single_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        stat: VoronoiStat,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        if values.len() != self.n_src {
            return Err(FullposError::dim_mismatch(
                format!("values length {}", self.n_src),
                values.len().to_string(),
            ));
        }
        let mut out = vec![T::ZERO; self.n_tgt];
        let eff_stat = if stat == VoronoiStat::WeightedMean && self.weights.is_empty() {
            VoronoiStat::Mean
        } else {
            stat
        };
        let work = self.n_tgt.max(self.src_idx.len());
        self.apply_field_into(
            values,
            &mut out,
            eff_stat,
            missing_mode,
            should_parallelize(work),
        );
        Ok(out)
    }

    /// Apply a specific [`VoronoiStat`] reduction to a C-contiguous field-major batch
    /// `(nfields, n_src) -> (nfields, n_tgt)`.
    pub fn apply_stats_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        stat: VoronoiStat,
    ) -> Result<Vec<T>> {
        self.apply_stats_batch_with_mode(values, nfields, stat, MissingValueMode::Renormalize)
    }

    /// Apply a specific [`VoronoiStat`] reduction to a C-contiguous field-major batch
    /// `(nfields, n_src) -> (nfields, n_tgt)` with an explicit [`MissingValueMode`].
    pub fn apply_stats_batch_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        stat: VoronoiStat,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        if nfields == 0 {
            return Err(FullposError::InvalidArgument(
                "voronoi apply_stats_batch requires nfields >= 1".to_string(),
            ));
        }
        let expected = self.n_src.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("voronoi batch input size overflows usize".to_string())
        })?;
        if values.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{expected} elements ({nfields} fields x {} src)",
                    self.n_src
                ),
                values.len().to_string(),
            ));
        }
        let out_len = self.n_tgt.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("voronoi batch output size overflows usize".to_string())
        })?;
        let mut out = vec![T::ZERO; out_len];
        let eff_stat = if stat == VoronoiStat::WeightedMean && self.weights.is_empty() {
            VoronoiStat::Mean
        } else {
            stat
        };

        let n_threads = rayon::current_num_threads();
        let field_work = self.n_tgt.max(self.src_idx.len());
        let total_work = field_work.saturating_mul(nfields);

        let eff_mode_for_field = |src_f: &[T]| -> MissingValueMode {
            if !missing_mode.is_renormalize()
                && missing_mode != MissingValueMode::Heaviest
                && src_f.iter().all(|v| v.is_finite())
            {
                MissingValueMode::Renormalize
            } else {
                missing_mode
            }
        };

        if nfields > 1 && should_parallelize(total_work) {
            let par_inner = nfields < n_threads && field_work >= PAR_WORK_THRESHOLD;
            if par_inner {
                out.par_chunks_exact_mut(self.n_tgt)
                    .zip(values.par_chunks_exact(self.n_src))
                    .for_each(|(out_f, src_f)| {
                        self.apply_field_into(src_f, out_f, eff_stat, missing_mode, true);
                    });
            } else {
                // Allocate per-worker scratch ONCE across all fields in the batch!
                out.par_chunks_exact_mut(self.n_tgt)
                    .zip(values.par_chunks_exact(self.n_src))
                    .for_each_init(
                        || StatScratch::for_stat(eff_stat),
                        |scratch, (out_f, src_f)| {
                            let mode = eff_mode_for_field(src_f);
                            self.eval_range_with_mode(src_f, out_f, 0, eff_stat, mode, scratch);
                        },
                    );
            }
        } else if nfields > 1 {
            let mut scratch = StatScratch::for_stat(eff_stat);
            for (out_f, src_f) in out
                .chunks_exact_mut(self.n_tgt)
                .zip(values.chunks_exact(self.n_src))
            {
                let mode = eff_mode_for_field(src_f);
                self.eval_range_with_mode(src_f, out_f, 0, eff_stat, mode, &mut scratch);
            }
        } else {
            self.apply_field_into(
                values,
                &mut out,
                eff_stat,
                missing_mode,
                should_parallelize(field_work),
            );
        }

        Ok(out)
    }

    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        out: &mut [T],
        stat: VoronoiStat,
        missing_mode: MissingValueMode,
        par_tiles: bool,
    ) {
        let eff_mode = if !missing_mode.is_renormalize()
            && missing_mode != MissingValueMode::Heaviest
            && src.iter().all(|v| v.is_finite())
        {
            MissingValueMode::Renormalize
        } else {
            missing_mode
        };
        if par_tiles && self.n_tgt > 1 {
            // Adaptive tile size so coarse target grids with high source degree (e.g. ORCA025 -> 5 deg)
            // still fan out cleanly across all Rayon threads with zero extra memory.
            let avg_deg = (self.src_idx.len() / self.n_tgt.max(1)).max(1);
            let min_tile = (256 / avg_deg).max(1);
            let tile = (self.n_tgt / (rayon::current_num_threads() * 4).max(1))
                .clamp(min_tile, VORONOI_TARGET_TILE);
            if self.n_tgt > tile {
                out.par_chunks_mut(tile).enumerate().for_each_init(
                    || StatScratch::for_stat(stat),
                    |scratch, (ti, chunk)| {
                        self.eval_range_with_mode(src, chunk, ti * tile, stat, eff_mode, scratch);
                    },
                );
                return;
            }
        }
        let mut scratch = StatScratch::for_stat(stat);
        self.eval_range_with_mode(src, out, 0, stat, eff_mode, &mut scratch);
    }

    #[inline]
    fn eval_range_with_mode<T: FullposFloat>(
        &self,
        src: &[T],
        dst: &mut [T],
        row_start: usize,
        stat: VoronoiStat,
        missing_mode: MissingValueMode,
        scratch: &mut StatScratch,
    ) {
        if missing_mode.is_renormalize() {
            self.eval_range_with_scratch(src, dst, row_start, stat, scratch);
            return;
        }
        if missing_mode == MissingValueMode::Heaviest {
            let row_ptr = &self.row_ptr;
            let src_idx = &self.src_idx;
            let weights = &self.weights;
            let nan = T::from_f64(f64::NAN);
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i] as usize;
                let e = row_ptr[i + 1] as usize;
                if s == e {
                    *out_cell = if stat == VoronoiStat::Count {
                        T::ZERO
                    } else {
                        nan
                    };
                    continue;
                }
                let best_off = if weights.is_empty() {
                    0
                } else {
                    heaviest_weight_index(&weights[s..e]).unwrap_or(0)
                };
                let v = src[src_idx[s + best_off] as usize];
                let vf = v.to_f64();
                *out_cell = if !vf.is_finite() {
                    if stat == VoronoiStat::Count {
                        T::ZERO
                    } else {
                        nan
                    }
                } else {
                    match stat {
                        VoronoiStat::Count => T::from_f64(1.0),
                        VoronoiStat::Variance | VoronoiStat::StdDev => T::ZERO,
                        VoronoiStat::MedianIntegral | VoronoiStat::ModeIntegral => {
                            T::from_f64((vf.round() as i64) as f64)
                        }
                        VoronoiStat::Mode => T::from_f64(if vf == 0.0 { 0.0 } else { vf }),
                        VoronoiStat::ModeBoolean => T::from_f64(if vf >= 0.5 { 1.0 } else { 0.0 }),
                        _ => v,
                    }
                };
            }
            return;
        }

        self.eval_range_with_scratch(src, dst, row_start, stat, scratch);
        let row_ptr = &self.row_ptr;
        let src_idx = &self.src_idx;
        let weights = &self.weights;
        let nan = T::from_f64(f64::NAN);
        match missing_mode {
            MissingValueMode::MissingIfAny => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let any_missing = if weights.is_empty() {
                        src_idx[s..e]
                            .iter()
                            .any(|&j| !src[j as usize].to_f64().is_finite())
                    } else {
                        src_idx[s..e]
                            .iter()
                            .zip(&weights[s..e])
                            .any(|(&j, &w)| w > 0.0 && !src[j as usize].to_f64().is_finite())
                    };
                    if any_missing {
                        *out_cell = nan;
                    }
                }
            }
            MissingValueMode::MissingIfHeaviest => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    if s == e {
                        continue;
                    }
                    let best_off = if weights.is_empty() {
                        0
                    } else {
                        heaviest_weight_index(&weights[s..e]).unwrap_or(0)
                    };
                    if !src[src_idx[s + best_off] as usize].to_f64().is_finite() {
                        *out_cell = nan;
                    }
                }
            }
            MissingValueMode::Renormalize
            | MissingValueMode::MissingIfAll
            | MissingValueMode::Heaviest => unreachable!(),
        }
    }

    #[inline]
    fn eval_range_with_scratch<T: FullposFloat>(
        &self,
        src: &[T],
        dst: &mut [T],
        row_start: usize,
        stat: VoronoiStat,
        scratch: &mut StatScratch,
    ) {
        let row_ptr = &self.row_ptr;
        let src_idx = &self.src_idx;
        let weights = &self.weights;
        let disambiguate_max = self.disambiguate_max;

        match stat {
            VoronoiStat::Mean => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let len = e - s;
                    if len == 0 {
                        *out_cell = T::from_f64(f64::NAN);
                        continue;
                    }
                    let cols = &src_idx[s..e];
                    if len == 1 {
                        let v = src[cols[0] as usize].to_f64();
                        *out_cell = T::from_f64(if v.is_finite() { v } else { f64::NAN });
                        continue;
                    }
                    // Branch-free fast path on NaN-free cells; exact NaN-skipping fallback
                    let mut sum = 0.0_f64;
                    for &j in cols {
                        sum += src[j as usize].to_f64();
                    }
                    if sum.is_finite() {
                        *out_cell = T::from_f64(sum / (len as f64));
                    } else {
                        let mut fsum = 0.0_f64;
                        let mut cnt = 0_usize;
                        for &j in cols {
                            let v = src[j as usize].to_f64();
                            if v.is_finite() {
                                fsum += v;
                                cnt += 1;
                            }
                        }
                        *out_cell = T::from_f64(if cnt > 0 {
                            fsum / (cnt as f64)
                        } else {
                            f64::NAN
                        });
                    }
                }
            }
            VoronoiStat::WeightedMean => {
                let check_zero_row = self.has_zero_weight_row;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let len = e - s;
                    if len == 0 {
                        *out_cell = T::from_f64(f64::NAN);
                        continue;
                    }
                    let cols = &src_idx[s..e];
                    let ws = &weights[s..e];
                    if len == 1 && !check_zero_row {
                        let v = src[cols[0] as usize].to_f64();
                        *out_cell = T::from_f64(if v.is_finite() { v } else { f64::NAN });
                        continue;
                    }
                    if !check_zero_row {
                        // Zero-branch fast dot product (weights pre-normalized to sum == 1.0)
                        let mut sum_wv = 0.0_f64;
                        for (&j, &w) in cols.iter().zip(ws.iter()) {
                            sum_wv += w * src[j as usize].to_f64();
                        }
                        if sum_wv.is_finite() {
                            *out_cell = T::from_f64(sum_wv);
                            continue;
                        }
                    } else {
                        let mut sum_wv = 0.0_f64;
                        let mut sum_w = 0.0_f64;
                        for (&j, &w) in cols.iter().zip(ws.iter()) {
                            sum_wv += w * src[j as usize].to_f64();
                            sum_w += w;
                        }
                        if sum_wv.is_finite() && sum_w > 0.0 {
                            *out_cell = T::from_f64(sum_wv);
                            continue;
                        }
                    }
                    let mut fsum_wv = 0.0_f64;
                    let mut fsum_w = 0.0_f64;
                    for (&j, &w) in cols.iter().zip(ws.iter()) {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() && w > 0.0 {
                            fsum_wv += w * v;
                            fsum_w += w;
                        }
                    }
                    *out_cell = T::from_f64(if fsum_w > 0.0 {
                        fsum_wv / fsum_w
                    } else {
                        f64::NAN
                    });
                }
            }
            VoronoiStat::Sum => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    if s == e {
                        *out_cell = T::from_f64(f64::NAN);
                        continue;
                    }
                    let cols = &src_idx[s..e];
                    let mut sum = 0.0_f64;
                    for &j in cols {
                        sum += src[j as usize].to_f64();
                    }
                    if sum.is_finite() {
                        *out_cell = T::from_f64(sum);
                    } else {
                        let mut fsum = 0.0_f64;
                        let mut cnt = 0_usize;
                        for &j in cols {
                            let v = src[j as usize].to_f64();
                            if v.is_finite() {
                                fsum += v;
                                cnt += 1;
                            }
                        }
                        *out_cell = T::from_f64(if cnt > 0 { fsum } else { f64::NAN });
                    }
                }
            }
            VoronoiStat::Min => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let mut best = f64::INFINITY;
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() && v < best {
                            best = v;
                        }
                    }
                    *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
                }
            }
            VoronoiStat::Max => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let mut best = f64::NEG_INFINITY;
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() && v > best {
                            best = v;
                        }
                    }
                    *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
                }
            }
            VoronoiStat::Count => {
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let mut cnt = 0_usize;
                    for &j in &src_idx[s..e] {
                        cnt += usize::from(src[j as usize].to_f64().is_finite());
                    }
                    *out_cell = T::from_f64(cnt as f64);
                }
            }
            VoronoiStat::Variance | VoronoiStat::StdDev => {
                let take_sqrt = stat == VoronoiStat::StdDev;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let len = e - s;
                    if len == 0 {
                        *out_cell = T::from_f64(f64::NAN);
                        continue;
                    }
                    let cols = &src_idx[s..e];
                    if len == 1 {
                        let v = src[cols[0] as usize].to_f64();
                        *out_cell = T::from_f64(if v.is_finite() { 0.0 } else { f64::NAN });
                        continue;
                    }
                    if len == 2 {
                        let v0 = src[cols[0] as usize].to_f64();
                        let v1 = src[cols[1] as usize].to_f64();
                        let d = v0 - v1;
                        let val = if d.is_finite() {
                            let var = 0.5 * d * d;
                            if take_sqrt {
                                var.sqrt()
                            } else {
                                var
                            }
                        } else if v0.is_finite() || v1.is_finite() {
                            0.0
                        } else {
                            f64::NAN
                        };
                        *out_cell = T::from_f64(val);
                        continue;
                    }

                    // Branch-free Chan compensated two-pass unbiased sample variance (`M2 / (n - 1)`,
                    // O(eps * var) <= 1e-14 rel vs `MIR CentralMomentsT::variance()` with 1 div/cell).
                    let mut sum = 0.0_f64;
                    for &j in cols {
                        sum += src[j as usize].to_f64();
                    }
                    if sum.is_finite() {
                        let inv_n = 1.0 / (len as f64);
                        let mean = sum * inv_n;
                        let mut s2 = 0.0_f64;
                        let mut s1 = 0.0_f64;
                        for &j in cols {
                            let d = src[j as usize].to_f64() - mean;
                            s2 += d * d;
                            s1 += d;
                        }
                        let m2 = (s2 - (s1 * s1) * inv_n).max(0.0);
                        let var = m2 / ((len - 1) as f64);
                        *out_cell = T::from_f64(if take_sqrt { var.sqrt() } else { var });
                    } else {
                        // NaN-skipping compensated two-pass fallback
                        let mut fsum = 0.0_f64;
                        let mut cnt = 0_usize;
                        for &j in cols {
                            let v = src[j as usize].to_f64();
                            if v.is_finite() {
                                fsum += v;
                                cnt += 1;
                            }
                        }
                        let val = if cnt == 0 {
                            f64::NAN
                        } else if cnt == 1 {
                            0.0
                        } else {
                            let inv_n = 1.0 / (cnt as f64);
                            let mean = fsum * inv_n;
                            let mut s2 = 0.0_f64;
                            let mut s1 = 0.0_f64;
                            for &j in cols {
                                let v = src[j as usize].to_f64();
                                if v.is_finite() {
                                    let d = v - mean;
                                    s2 += d * d;
                                    s1 += d;
                                }
                            }
                            let m2 = (s2 - (s1 * s1) * inv_n).max(0.0);
                            let var = m2 / ((cnt - 1) as f64);
                            if take_sqrt {
                                var.sqrt()
                            } else {
                                var
                            }
                        };
                        *out_cell = T::from_f64(val);
                    }
                }
            }
            VoronoiStat::Median => {
                let buf = &mut scratch.f64_buf;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    buf.clear();
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() {
                            buf.push(v);
                        }
                    }
                    let n = buf.len();
                    let val = if n == 0 {
                        f64::NAN
                    } else if n == 1 {
                        buf[0]
                    } else if n <= MEDIAN_SORT_CUTOFF {
                        buf.sort_unstable_by(f64::total_cmp);
                        let mid = n / 2;
                        if n % 2 == 1 {
                            buf[mid]
                        } else {
                            0.5 * (buf[mid - 1] + buf[mid])
                        }
                    } else {
                        let mid = n / 2;
                        let (_, &mut hi, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
                        if n % 2 == 1 {
                            hi
                        } else {
                            let lo = buf[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            0.5 * (lo + hi)
                        }
                    };
                    *out_cell = T::from_f64(val);
                }
            }
            VoronoiStat::MedianIntegral => {
                let buf = &mut scratch.i64_buf;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    buf.clear();
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() {
                            // `f64::round()` rounds halfway away from zero, matching C++ `std::lround`.
                            buf.push(v.round() as i64);
                        }
                    }
                    let n = buf.len();
                    let val = if n == 0 {
                        f64::NAN
                    } else if n == 1 {
                        buf[0] as f64
                    } else {
                        // Exact match to `MIR MedianIntegral::median()` (`ModeT.cc:149-180`):
                        // odd n -> sorted[n/2]; even n -> upper middle (n/2) if disambiguate_max
                        // else lower middle (n/2 - 1).
                        let target_pos = if n % 2 == 1 || disambiguate_max {
                            n / 2
                        } else {
                            n / 2 - 1
                        };
                        if n <= MEDIAN_SORT_CUTOFF {
                            buf.sort_unstable();
                            buf[target_pos] as f64
                        } else {
                            let (_, &mut med, _) = buf.select_nth_unstable(target_pos);
                            med as f64
                        }
                    };
                    *out_cell = T::from_f64(val);
                }
            }
            VoronoiStat::Mode => {
                let buf = &mut scratch.f64_buf;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    buf.clear();
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() {
                            // Normalize -0.0 -> +0.0 so both merge into a single run.
                            buf.push(if v == 0.0 { 0.0 } else { v });
                        }
                    }
                    let val = if buf.is_empty() {
                        f64::NAN
                    } else if buf.len() == 1 {
                        buf[0]
                    } else {
                        buf.sort_unstable_by(f64::total_cmp);
                        let mut best_val = buf[0];
                        let mut best_cnt = 1_usize;
                        let mut cur_val = buf[0];
                        let mut cur_cnt = 1_usize;
                        for &v in &buf[1..] {
                            if v == cur_val {
                                cur_cnt += 1;
                            } else {
                                if cur_cnt > best_cnt || (cur_cnt == best_cnt && disambiguate_max) {
                                    best_cnt = cur_cnt;
                                    best_val = cur_val;
                                }
                                cur_val = v;
                                cur_cnt = 1;
                            }
                        }
                        if cur_cnt > best_cnt || (cur_cnt == best_cnt && disambiguate_max) {
                            best_val = cur_val;
                        }
                        best_val
                    };
                    *out_cell = T::from_f64(val);
                }
            }
            VoronoiStat::ModeIntegral => {
                let buf = &mut scratch.i64_buf;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    buf.clear();
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() {
                            buf.push(v.round() as i64);
                        }
                    }
                    let val = if buf.is_empty() {
                        f64::NAN
                    } else if buf.len() == 1 {
                        buf[0] as f64
                    } else {
                        buf.sort_unstable();
                        let mut best_val = buf[0];
                        let mut best_cnt = 1_usize;
                        let mut cur_val = buf[0];
                        let mut cur_cnt = 1_usize;
                        for &v in &buf[1..] {
                            if v == cur_val {
                                cur_cnt += 1;
                            } else {
                                if cur_cnt > best_cnt || (cur_cnt == best_cnt && disambiguate_max) {
                                    best_cnt = cur_cnt;
                                    best_val = cur_val;
                                }
                                cur_val = v;
                                cur_cnt = 1;
                            }
                        }
                        if cur_cnt > best_cnt || (cur_cnt == best_cnt && disambiguate_max) {
                            best_val = cur_val;
                        }
                        best_val as f64
                    };
                    *out_cell = T::from_f64(val);
                }
            }
            VoronoiStat::ModeBoolean => {
                // Verbatim `MIR ModeBoolean` (`ModeT.h:135` `min_ <= value`, `ModeT.cc:139-145`):
                // threshold = 0.5 (`v >= 0.5 => true/1`, `v < 0.5 => false/0`).
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let mut majority = 0_i64;
                    let mut any = false;
                    for &j in &src_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v.is_finite() {
                            any = true;
                            if v >= 0.5 {
                                majority += 1;
                            } else {
                                majority -= 1;
                            }
                        }
                    }
                    let val = if !any {
                        f64::NAN
                    } else if majority > 0 || (majority == 0 && disambiguate_max) {
                        1.0
                    } else {
                        0.0
                    };
                    *out_cell = T::from_f64(val);
                }
            }
        }
    }
}

/// Thread-local reusable buffer for order/mode statistics (`0` per-cell or per-field allocs).
struct StatScratch {
    f64_buf: Vec<f64>,
    i64_buf: Vec<i64>,
}

impl StatScratch {
    #[inline]
    fn for_stat(stat: VoronoiStat) -> Self {
        Self {
            f64_buf: if stat.needs_f64_scratch() {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
            i64_buf: if stat.needs_i64_scratch() {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
        }
    }
}

// ===========================================================================
// Bounded LRU Plan Cache (`VoronoiPlanCache`) with Compact 256-bit Keys
// ===========================================================================

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VoronoiKey {
    digest: [u64; 4],
    n_src_lat: usize,
    n_src_lon: usize,
    n_tgt_lat: usize,
    n_tgt_lon: usize,
    n_weights: usize,
    n_src_lsm: usize,
    n_tgt_lsm: usize,
    max_dist_bits: Option<u64>,
    fill_unassigned: bool,
    mir_tie_bits: Option<u64>,
    lsm_adj_bits: Option<u64>,
    disambiguate_max: bool,
}

#[allow(clippy::too_many_arguments)]
fn compute_voronoi_key(
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    cfg: &VoronoiConfig,
) -> VoronoiKey {
    let mut h0 = mix64(0x564f_524f_4e4f_4930 ^ (src_lats.len() as u64));
    let mut h1 = mix64(0x564f_524f_4e4f_4931 ^ (tgt_lats.len() as u64));
    let mut h2 = mix64(0x564f_524f_4e4f_4932 ^ ((src_weights.is_some() as u64) << 1));
    let mut h3 = mix64(0x564f_524f_4e4f_4933 ^ ((src_lsm.is_some() as u64) << 2));

    let feed_f64_pair = |a: &[f64], b: &[f64], s0: &mut u64, s1: &mut u64| {
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let ba = va.to_bits();
            let bb = vb.to_bits();
            *s0 = s0
                .rotate_left(13)
                .wrapping_add(ba)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ bb;
            *s1 = s1
                .rotate_left(7)
                .wrapping_add(bb)
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ ba.rotate_left(29);
        }
    };
    feed_f64_pair(src_lats, src_lons, &mut h0, &mut h1);
    feed_f64_pair(tgt_lats, tgt_lons, &mut h2, &mut h3);

    if let Some(w) = src_weights {
        for &wv in w {
            let bw = wv.to_bits();
            h0 = h0.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bw;
            h2 = h2.wrapping_add(mix64(bw));
        }
    }
    if let (Some(sl), Some(tl)) = (src_lsm, tgt_lsm) {
        for chunk in sl.chunks(64) {
            let mut word = 0_u64;
            for (bit, &b) in chunk.iter().enumerate() {
                if b {
                    word |= 1_u64 << bit;
                }
            }
            h1 = h1.rotate_left(11).wrapping_mul(0x517c_c1b7_2722_0a95) ^ word;
        }
        for chunk in tl.chunks(64) {
            let mut word = 0_u64;
            for (bit, &b) in chunk.iter().enumerate() {
                if b {
                    word |= 1_u64 << bit;
                }
            }
            h3 = h3.rotate_left(19).wrapping_mul(0x94d0_49bb_1331_11eb) ^ word;
        }
    }

    VoronoiKey {
        digest: [mix64(h0), mix64(h1), mix64(h2), mix64(h3)],
        n_src_lat: src_lats.len(),
        n_src_lon: src_lons.len(),
        n_tgt_lat: tgt_lats.len(),
        n_tgt_lon: tgt_lons.len(),
        n_weights: src_weights.map_or(0, <[f64]>::len),
        n_src_lsm: src_lsm.map_or(0, <[bool]>::len),
        n_tgt_lsm: tgt_lsm.map_or(0, <[bool]>::len),
        max_dist_bits: cfg.max_distance_m.map(f64::to_bits),
        fill_unassigned: cfg.fill_unassigned_nearest,
        mir_tie_bits: cfg.mir_tie_tolerance_m.map(f64::to_bits),
        lsm_adj_bits: cfg.lsm_weight_adjustment.map(f64::to_bits),
        disambiguate_max: cfg.disambiguate_max,
    }
}

#[derive(Debug)]
struct CachedVoronoiEntry {
    key: VoronoiKey,
    last_used: u64,
    plan: Arc<VoronoiPlan>,
}

#[derive(Debug, Default)]
struct VoronoiCacheInner {
    clock: u64,
    entries: Vec<CachedVoronoiEntry>,
}

/// Strictly bounded LRU cache (`MAX_CACHED_PLANS = 8`) for [`VoronoiPlan`].
#[derive(Debug, Default)]
pub struct VoronoiPlanCache {
    inner: Mutex<VoronoiCacheInner>,
}

impl VoronoiPlanCache {
    /// Create an empty bounded LRU Voronoi plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of currently cached plans.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    /// Return `true` when the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`VoronoiPlan`] or build and insert a new one.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build(
        &self,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        src_weights: Option<&[f64]>,
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        config: &VoronoiConfig,
    ) -> Result<Arc<VoronoiPlan>> {
        let key = compute_voronoi_key(
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            src_weights,
            src_lsm,
            tgt_lsm,
            config,
        );

        if let Ok(mut guard) = self.inner.lock() {
            if let Some(pos) = guard.entries.iter().position(|e| e.key == key) {
                guard.clock = guard.clock.wrapping_add(1);
                let tick = guard.clock;
                guard.entries[pos].last_used = tick;
                return Ok(Arc::clone(&guard.entries[pos].plan));
            }
        }

        let plan = Arc::new(VoronoiPlan::build(
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            src_weights,
            src_lsm,
            tgt_lsm,
            config,
        )?);

        if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(existing) = guard.entries.iter_mut().find(|e| e.key == key) {
                existing.last_used = tick;
                return Ok(Arc::clone(&existing.plan));
            }
            if guard.entries.len() >= MAX_CACHED_PLANS {
                if let Some((evict_idx, _)) = guard
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                {
                    guard.entries.swap_remove(evict_idx);
                }
            }
            guard.entries.push(CachedVoronoiEntry {
                key,
                last_used: tick,
                plan: Arc::clone(&plan),
            });
        }

        Ok(plan)
    }

    /// Evict all cached [`VoronoiPlan`] entries.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.entries.clear();
        }
    }
}

static GLOBAL_VORONOI_CACHE: OnceLock<VoronoiPlanCache> = OnceLock::new();

/// Access the process-wide bounded LRU [`VoronoiPlanCache`].
pub fn global_voronoi_cache() -> &'static VoronoiPlanCache {
    GLOBAL_VORONOI_CACHE.get_or_init(VoronoiPlanCache::new)
}

/// Clear all cached Voronoi plans (called by `crate::plan::clear_caches()`).
pub fn clear_voronoi_caches() {
    if let Some(cache) = GLOBAL_VORONOI_CACHE.get() {
        cache.clear();
    }
}

// ===========================================================================
// High-Level Cached Entrypoints (Single & Batch, Default & Statistics)
// ===========================================================================

/// Single-field Voronoi aggregation (`WeightedMean` when weighted, else `Mean`) using the global
/// bounded [`VoronoiPlanCache`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_single<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
) -> Result<Vec<T>> {
    apply_voronoi_single_with_mode(
        values,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
        MissingValueMode::Renormalize,
    )
}

/// Single-field Voronoi aggregation with explicit [`MissingValueMode`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_single_with_mode<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_voronoi_cache().get_or_build(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
    )?;
    plan.apply_single_with_mode(values, missing_mode)
}

/// Multi-field Voronoi aggregation `(nfields, n_src) -> (nfields, n_tgt)` using the global
/// bounded [`VoronoiPlanCache`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
) -> Result<Vec<T>> {
    apply_voronoi_batch_with_mode(
        values,
        nfields,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
        MissingValueMode::Renormalize,
    )
}

/// Multi-field Voronoi aggregation with explicit [`MissingValueMode`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_batch_with_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_voronoi_cache().get_or_build(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
    )?;
    plan.apply_batch_with_mode(values, nfields, missing_mode)
}

/// Single-field [`VoronoiStat`] reduction (`VoronoiStatistics`) using the global bounded
/// [`VoronoiPlanCache`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_stats_single<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    stat: VoronoiStat,
) -> Result<Vec<T>> {
    apply_voronoi_stats_single_with_mode(
        values,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
        stat,
        MissingValueMode::Renormalize,
    )
}

/// Single-field [`VoronoiStat`] reduction with explicit [`MissingValueMode`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_stats_single_with_mode<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    stat: VoronoiStat,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_voronoi_cache().get_or_build(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
    )?;
    plan.apply_stats_single_with_mode(values, stat, missing_mode)
}

/// Multi-field [`VoronoiStat`] reduction `(nfields, n_src) -> (nfields, n_tgt)` using the global
/// bounded [`VoronoiPlanCache`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_stats_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    stat: VoronoiStat,
) -> Result<Vec<T>> {
    apply_voronoi_stats_batch_with_mode(
        values,
        nfields,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
        stat,
        MissingValueMode::Renormalize,
    )
}

/// Multi-field [`VoronoiStat`] reduction with explicit [`MissingValueMode`].
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_stats_batch_with_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    stat: VoronoiStat,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_voronoi_cache().get_or_build(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_weights,
        src_lsm,
        tgt_lsm,
        config,
    )?;
    plan.apply_stats_batch_with_mode(values, nfields, stat, missing_mode)
}

// ===========================================================================
// Unit Tests (Tiny Synthetic Grids Only)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial::dist2_xyz;
    use core::f64::consts::PI;

    fn deg2rad(d: f64) -> f64 {
        d * (PI / 180.0)
    }

    fn make_latlon_points(lats_deg: &[f64], lons_deg: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut out_lat = Vec::with_capacity(lats_deg.len() * lons_deg.len());
        let mut out_lon = Vec::with_capacity(lats_deg.len() * lons_deg.len());
        for &la in lats_deg {
            for &lo in lons_deg {
                out_lat.push(deg2rad(la));
                out_lon.push(deg2rad(lo));
            }
        }
        (out_lat, out_lon)
    }

    /// Brute-force O(N_src * N_tgt) Voronoi cell assignment with exact lowest-index tie-break.
    fn brute_force_cells(
        src_lats: &[f64],
        src_lons: &[f64],
        tgt_lats: &[f64],
        tgt_lons: &[f64],
    ) -> Vec<Vec<usize>> {
        let mut cells = vec![Vec::new(); tgt_lats.len()];
        let t_xyz: Vec<[f64; 3]> = tgt_lats
            .iter()
            .zip(tgt_lons.iter())
            .map(|(&la, &lo)| latlon_to_unit_xyz(la, lo))
            .collect();
        for j in 0..src_lats.len() {
            let q = latlon_to_unit_xyz(src_lats[j], src_lons[j]);
            let mut best_i = 0_usize;
            let mut best_d2 = f64::INFINITY;
            for (i, &tx) in t_xyz.iter().enumerate() {
                let d2 = dist2_xyz(q, tx);
                if !best_d2.is_finite() || (d2 < best_d2 && !approx_eq_d2(d2, best_d2)) {
                    best_d2 = d2;
                    best_i = i;
                }
            }
            cells[best_i].push(j);
        }
        cells
    }

    #[test]
    fn test_voronoi_conservation_unweighted_and_area_weighted() {
        // Fine 16x32 source grid -> coarse 4x8 target grid (downsampling)
        let s_lats_deg: Vec<f64> = (0..16).map(|i| -75.0 + 10.0 * (i as f64)).collect();
        let s_lons_deg: Vec<f64> = (0..32).map(|j| 5.625 + 11.25 * (j as f64)).collect();
        let t_lats_deg: Vec<f64> = (0..4).map(|i| -60.0 + 40.0 * (i as f64)).collect();
        let t_lons_deg: Vec<f64> = (0..8).map(|j| 22.5 + 45.0 * (j as f64)).collect();
        let (slat, slon) = make_latlon_points(&s_lats_deg, &s_lons_deg);
        let (tlat, tlon) = make_latlon_points(&t_lats_deg, &t_lons_deg);

        let n_src = slat.len();
        let field: Vec<f64> = (0..n_src)
            .map(|j| 270.0 + 15.0 * slat[j].sin() + 7.5 * (2.0 * slon[j]).cos())
            .collect();
        // Area-proportional source weights cos(lat)
        let areas: Vec<f64> = slat.iter().map(|&la| la.cos().max(1e-3)).collect();

        // 1. Unweighted strict partition conservation: sum_i (count_i * mean_i) == sum_j field_j
        let cfg = VoronoiConfig::default();
        let plan_unw =
            VoronoiPlan::build(&slat, &slon, &tlat, &tlon, None, None, None, &cfg).unwrap();
        assert_eq!(plan_unw.nnz(), n_src);
        assert!(!plan_unw.is_weighted());

        let mean = plan_unw.apply_single(&field).unwrap();
        let counts = plan_unw
            .apply_stats_single(&field, VoronoiStat::Count)
            .unwrap();
        let sums = plan_unw
            .apply_stats_single(&field, VoronoiStat::Sum)
            .unwrap();

        let src_total: f64 = field.iter().sum();
        let tgt_total_from_mean: f64 = mean.iter().zip(counts.iter()).map(|(&m, &c)| m * c).sum();
        let tgt_total_from_sum: f64 = sums.iter().sum();
        let total_cnt: f64 = counts.iter().sum();
        assert_eq!(total_cnt as usize, n_src);
        assert!((tgt_total_from_mean - src_total).abs() <= 1e-11 * src_total.abs());
        assert!((tgt_total_from_sum - src_total).abs() <= 1e-11 * src_total.abs());

        // 2. Area-weighted conservation: sum_i (A_tgt_i * weighted_mean_i) == sum_j (A_src_j * field_j)
        let plan_w =
            VoronoiPlan::build(&slat, &slon, &tlat, &tlon, Some(&areas), None, None, &cfg).unwrap();
        assert!(plan_w.is_weighted());
        let wmean = plan_w.apply_single(&field).unwrap();
        let tgt_areas = plan_w.apply_stats_single(&areas, VoronoiStat::Sum).unwrap();
        let src_integral: f64 = areas.iter().zip(field.iter()).map(|(&a, &f)| a * f).sum();
        let tgt_integral: f64 = tgt_areas
            .iter()
            .zip(wmean.iter())
            .map(|(&a, &f)| a * f)
            .sum();
        assert!(
            (tgt_integral - src_integral).abs() <= 1e-12 * src_integral.abs(),
            "area-weighted conservation diff: {:.3e}",
            (tgt_integral - src_integral).abs()
        );

        // Constant field preservation
        let ones = vec![42.5_f64; n_src];
        let c_out = plan_w.apply_single(&ones).unwrap();
        for &v in &c_out {
            assert!((v - 42.5).abs() <= 1e-13);
        }
    }

    #[test]
    fn test_voronoi_all_stats_against_brute_force_and_f32_parity() {
        // Unstructured source points around 4 target cells (1 empty cell, 1 single-point cell,
        // 2 multi-point cells including NaNs, ties, negative values, and boolean values!)
        let tlat = vec![deg2rad(0.0), deg2rad(0.0), deg2rad(60.0), deg2rad(-60.0)];
        let tlon = vec![deg2rad(0.0), deg2rad(90.0), deg2rad(0.0), deg2rad(180.0)];

        // Cell 0 (around 0,0): 7 points (1 NaN, 6 finite -> even count for median/mode tie tests!)
        // Cell 1 (around 0,90): 5 points (odd count!)
        // Cell 2 (around 60,0): 1 point (tests variance == 0.0 on n=1!)
        // Cell 3 (around -60,180): 0 points (tests empty cell NaN / Count == 0.0!)
        let slat = vec![
            deg2rad(0.1),
            deg2rad(-0.1),
            deg2rad(0.2),
            deg2rad(-0.2),
            deg2rad(0.3),
            deg2rad(-0.3),
            deg2rad(0.4),
            deg2rad(0.1),
            deg2rad(-0.1),
            deg2rad(0.2),
            deg2rad(-0.2),
            deg2rad(0.3),
            deg2rad(60.1),
        ];
        let slon = vec![
            deg2rad(0.1),
            deg2rad(0.1),
            deg2rad(-0.1),
            deg2rad(-0.1),
            deg2rad(0.2),
            deg2rad(-0.2),
            deg2rad(0.0),
            deg2rad(90.1),
            deg2rad(90.2),
            deg2rad(89.9),
            deg2rad(89.8),
            deg2rad(90.0),
            deg2rad(0.1),
        ];
        // Cell 0 finite values: [2.0, 2.0, 4.0, 4.0, 1.0, 5.0] + NaN -> tie between 2.0 and 4.0!
        //   sorted = [1, 2, 2, 4, 4, 5], mean = 3.0, sum = 18.0, min = 1.0, max = 5.0, cnt = 6
        //   sample var = ((4+1+1+1+1+4)/5) = 12/5 = 2.4, median = 3.0,
        //   median_integral(max=true) = 4.0, median_integral(max=false) = 2.0,
        //   mode(max=true) = 4.0, mode(max=false) = 2.0
        // Cell 1 finite values: [10.0, 20.0, 20.0, 30.0, 40.0] -> odd n=5, mean=24, sum=120,
        //   min=10, max=40, var=130.0, median=20, mode=20
        // Cell 2 finite values: [7.5] -> n=1, mean=7.5, sum=7.5, var=0.0, stddev=0.0, median=7.5, mode=7.5
        // Cell 3: empty -> NaN (except Count == 0.0)
        let values = vec![
            2.0,
            2.0,
            f64::NAN,
            4.0,
            4.0,
            1.0,
            5.0,
            10.0,
            20.0,
            20.0,
            30.0,
            40.0,
            7.5,
        ];
        let weights = vec![
            1.0, 2.0, 5.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0,
        ];

        // Verify cell assignment matches brute-force O(N^2) bit-for-bit
        let bf = brute_force_cells(&slat, &slon, &tlat, &tlon);
        let cfg_max = VoronoiConfig {
            disambiguate_max: true,
            ..VoronoiConfig::default()
        };
        let plan_max = VoronoiPlan::build(
            &slat,
            &slon,
            &tlat,
            &tlon,
            Some(&weights),
            None,
            None,
            &cfg_max,
        )
        .unwrap();
        for (i, bf_cell) in bf.iter().enumerate() {
            let got_u32: Vec<usize> = plan_max
                .cell_sources(i)
                .iter()
                .map(|&u| u as usize)
                .collect();
            assert_eq!(got_u32, *bf_cell, "cell {i} assignment mismatch");
        }
        assert_eq!(plan_max.n_populated(), 3);

        // Check every VoronoiStat for disambiguate_max = true
        let mean = plan_max
            .apply_stats_single(&values, VoronoiStat::Mean)
            .unwrap();
        assert!((mean[0] - 3.0).abs() <= 1e-14);
        assert!((mean[1] - 24.0).abs() <= 1e-14);
        assert!((mean[2] - 7.5).abs() <= 1e-14);
        assert!(mean[3].is_nan());

        // WeightedMean in cell 0 ignores NaN (weight 5.0 dropped):
        // num = 1*2 + 2*2 + 3*4 + 1*4 + 1*1 + 2*5 = 2+4+12+4+1+10 = 33, den = 1+2+3+1+1+2 = 10 => 3.3
        let wmean = plan_max
            .apply_stats_single(&values, VoronoiStat::WeightedMean)
            .unwrap();
        assert!((wmean[0] - 3.3).abs() <= 1e-14);
        assert!((wmean[1] - 24.0).abs() <= 1e-14);
        assert!((wmean[2] - 7.5).abs() <= 1e-14);
        assert!(wmean[3].is_nan());

        let sum = plan_max
            .apply_stats_single(&values, VoronoiStat::Sum)
            .unwrap();
        assert!((sum[0] - 18.0).abs() <= 1e-14);
        assert!((sum[1] - 120.0).abs() <= 1e-14);
        assert!((sum[2] - 7.5).abs() <= 1e-14);
        assert!(sum[3].is_nan());

        let min = plan_max
            .apply_stats_single(&values, VoronoiStat::Min)
            .unwrap();
        assert_eq!(min[0], 1.0);
        assert_eq!(min[1], 10.0);
        assert_eq!(min[2], 7.5);
        assert!(min[3].is_nan());

        let max = plan_max
            .apply_stats_single(&values, VoronoiStat::Max)
            .unwrap();
        assert_eq!(max[0], 5.0);
        assert_eq!(max[1], 40.0);
        assert_eq!(max[2], 7.5);
        assert!(max[3].is_nan());

        let cnt = plan_max
            .apply_stats_single(&values, VoronoiStat::Count)
            .unwrap();
        assert_eq!(cnt, vec![6.0, 5.0, 1.0, 0.0]);

        let var = plan_max
            .apply_stats_single(&values, VoronoiStat::Variance)
            .unwrap();
        assert!((var[0] - 2.4).abs() <= 1e-13);
        assert!((var[1] - 130.0).abs() <= 1e-12);
        assert_eq!(var[2], 0.0);
        assert!(var[3].is_nan());

        let std = plan_max
            .apply_stats_single(&values, VoronoiStat::StdDev)
            .unwrap();
        assert!((std[0] - 2.4_f64.sqrt()).abs() <= 1e-13);
        assert!((std[1] - 130.0_f64.sqrt()).abs() <= 1e-12);
        assert_eq!(std[2], 0.0);
        assert!(std[3].is_nan());

        let med = plan_max
            .apply_stats_single(&values, VoronoiStat::Median)
            .unwrap();
        assert_eq!(med[0], 3.0);
        assert_eq!(med[1], 20.0);
        assert_eq!(med[2], 7.5);
        assert!(med[3].is_nan());

        let med_int_max = plan_max
            .apply_stats_single(&values, VoronoiStat::MedianIntegral)
            .unwrap();
        assert_eq!(med_int_max[0], 4.0);
        assert_eq!(med_int_max[1], 20.0);
        assert_eq!(med_int_max[2], 8.0); // round(7.5) == 8 (halfway away from zero, std::lround)
        assert!(med_int_max[3].is_nan());

        let mode_max = plan_max
            .apply_stats_single(&values, VoronoiStat::Mode)
            .unwrap();
        assert_eq!(mode_max[0], 4.0);
        assert_eq!(mode_max[1], 20.0);
        assert_eq!(mode_max[2], 7.5);
        assert!(mode_max[3].is_nan());

        let mode_int_max = plan_max
            .apply_stats_single(&values, VoronoiStat::ModeIntegral)
            .unwrap();
        assert_eq!(mode_int_max[0], 4.0);
        assert_eq!(mode_int_max[1], 20.0);
        assert_eq!(mode_int_max[2], 8.0);
        assert!(mode_int_max[3].is_nan());

        // Check disambiguate_max = false flips both MedianIntegral and Mode ties to 2.0
        let cfg_min = VoronoiConfig {
            disambiguate_max: false,
            ..VoronoiConfig::default()
        };
        let plan_min =
            VoronoiPlan::build(&slat, &slon, &tlat, &tlon, None, None, None, &cfg_min).unwrap();
        assert_eq!(
            plan_min
                .apply_stats_single(&values, VoronoiStat::MedianIntegral)
                .unwrap()[0],
            2.0
        );
        assert_eq!(
            plan_min
                .apply_stats_single(&values, VoronoiStat::Mode)
                .unwrap()[0],
            2.0
        );

        // ModeBoolean: 3 zeros and 3 ones in cell 0 -> tie!
        let bool_vals = vec![
            0.0,
            0.0,
            f64::NAN,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.2,
        ];
        let mb_max = plan_max
            .apply_stats_single(&bool_vals, VoronoiStat::ModeBoolean)
            .unwrap();
        let mb_min = plan_min
            .apply_stats_single(&bool_vals, VoronoiStat::ModeBoolean)
            .unwrap();
        assert_eq!(mb_max[0], 1.0);
        assert_eq!(mb_min[0], 0.0);
        assert_eq!(mb_max[1], 0.0);
        assert_eq!(mb_max[2], 0.0);
        assert!(mb_max[3].is_nan());

        // Native f32 & batch parity across all stats
        let values_f32: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let mut batch_f32 = Vec::with_capacity(values_f32.len() * 4);
        for f in 0..4 {
            for &v in &values_f32 {
                batch_f32.push(v + (f as f32));
            }
        }
        for &st in &[
            VoronoiStat::Mean,
            VoronoiStat::WeightedMean,
            VoronoiStat::Sum,
            VoronoiStat::Min,
            VoronoiStat::Max,
            VoronoiStat::Count,
            VoronoiStat::Variance,
            VoronoiStat::StdDev,
            VoronoiStat::Median,
            VoronoiStat::Mode,
        ] {
            let b_out = plan_max.apply_stats_batch(&batch_f32, 4, st).unwrap();
            for f in 0..4 {
                let s_in = &batch_f32[f * values_f32.len()..(f + 1) * values_f32.len()];
                let s_out = plan_max.apply_stats_single(s_in, st).unwrap();
                let b_slice = &b_out[f * 4..(f + 1) * 4];
                for i in 0..4 {
                    if s_out[i].is_nan() {
                        assert!(b_slice[i].is_nan());
                    } else {
                        assert!((s_out[i] - b_slice[i]).abs() <= 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn test_voronoi_coastal_lsm_strict_and_mir_weight_adjustment() {
        // Two target cells: cell 0 = ocean (false) at (0, 0), cell 1 = land (true) at (0, 1 deg).
        // Four source points:
        //   0: ocean (false) at (0, 0.1 deg)   value = 10.0 (nearest to ocean cell 0)
        //   1: ocean (false) at (0, 0.8 deg)   value = 20.0 (closer to land cell 1, but is ocean!)
        //   2: land  (true)  at (0, 0.9 deg)   value = 100.0 (nearest to land cell 1)
        //   3: land  (true)  at (0, 1.1 deg)   value = 200.0 (nearest to land cell 1)
        let tlat = vec![deg2rad(0.0), deg2rad(0.0)];
        let tlon = vec![deg2rad(0.0), deg2rad(1.0)];
        let tgt_lsm = vec![false, true];

        let slat = vec![deg2rad(0.0); 4];
        let slon = vec![deg2rad(0.1), deg2rad(0.8), deg2rad(0.9), deg2rad(1.1)];
        let src_lsm = vec![false, false, true, true];
        let vals = vec![10.0, 20.0, 100.0, 200.0];

        // 1. Strict coastal LSM separation (default lsm_weight_adjustment = None):
        //    ocean point 1 goes to ocean cell 0 -> cell 0 = mean(10, 20) = 15, cell 1 = mean(100, 200) = 150
        let strict = apply_voronoi_single(
            &vals,
            &slat,
            &slon,
            &tlat,
            &tlon,
            None,
            Some(&src_lsm),
            Some(&tgt_lsm),
            &VoronoiConfig::default(),
        )
        .unwrap();
        assert!((strict[0] - 15.0).abs() <= 1e-14);
        assert!((strict[1] - 150.0).abs() <= 1e-14);

        // 2. Authentic MIR 1.30.2 MethodWeighted::applyMasks (lsm_weight_adjustment = Some(0.2)):
        //    unified Voronoi puts point 0 in cell 0 (ocean, match -> w=1),
        //    and points 1(ocean, mismatch -> w=0.2), 2(land, w=1), 3(land, w=1) in cell 1:
        //    cell 1 = (0.2*20 + 1*100 + 1*200) / 2.2 = 304 / 2.2
        let cfg_mir_lsm = VoronoiConfig {
            lsm_weight_adjustment: Some(0.2),
            ..VoronoiConfig::default()
        };
        let mir_out = apply_voronoi_single(
            &vals,
            &slat,
            &slon,
            &tlat,
            &tlon,
            None,
            Some(&src_lsm),
            Some(&tgt_lsm),
            &cfg_mir_lsm,
        )
        .unwrap();
        assert!((mir_out[0] - 10.0).abs() <= 1e-14);
        assert!((mir_out[1] - 304.0 / 2.2).abs() <= 1e-13);
    }

    #[test]
    fn test_voronoi_duplicate_distance_lowest_index_and_mir_pass2_and_max_dist() {
        // Two target cells equidistant from source point at (0, 0):
        // target 0 at (0, +1 deg), target 1 at (0, -1 deg), target 2 far away at (0, 30 deg).
        let tlat = vec![deg2rad(0.0), deg2rad(0.0), deg2rad(0.0)];
        let tlon = vec![deg2rad(1.0), deg2rad(-1.0), deg2rad(30.0)];
        let slat = vec![deg2rad(0.0)];
        let slon = vec![deg2rad(0.0)];
        let vals = vec![99.0_f64];

        // 1. Strict lowest-index tie-breaker assigns source 0 ONLY to target 0; targets 1 & 2 empty (NaN).
        let p_strict = VoronoiPlan::build(
            &slat,
            &slon,
            &tlat,
            &tlon,
            None,
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();
        assert_eq!(p_strict.cell_sources(0), &[0]);
        assert!(p_strict.cell_sources(1).is_empty());
        assert!(p_strict.cell_sources(2).is_empty());
        let o_strict = p_strict.apply_single(&vals).unwrap();
        assert_eq!(o_strict[0], 99.0);
        assert!(o_strict[1].is_nan());
        assert!(o_strict[2].is_nan());

        // 2. Authentic MIR 1.30.2 `VoronoiConfig::mir_default()` (`fill_unassigned_nearest = true`,
        //    `mir_tie_tolerance_m = Some(1.0)`): Pass 1 assigns source 0 to BOTH equidistant targets
        //    0 & 1 (`NClosestOrNearest(1, 1.0)`), and Pass 2 fills unassigned target 2 with source 0!
        let p_mir = VoronoiPlan::build(
            &slat,
            &slon,
            &tlat,
            &tlon,
            None,
            None,
            None,
            &VoronoiConfig::mir_default(),
        )
        .unwrap();
        assert_eq!(p_mir.cell_sources(0), &[0]);
        assert_eq!(p_mir.cell_sources(1), &[0]);
        assert_eq!(p_mir.cell_sources(2), &[0]);
        let o_mir = p_mir.apply_single(&vals).unwrap();
        assert_eq!(o_mir, vec![99.0, 99.0, 99.0]);

        // 3. `max_distance_m` cuts off source points beyond 50 km (1 deg ~ 111.2 km > 50 km!)
        let cfg_cut = VoronoiConfig {
            max_distance_m: Some(50_000.0),
            ..VoronoiConfig::default()
        };
        let p_cut =
            VoronoiPlan::build(&slat, &slon, &tlat, &tlon, None, None, None, &cfg_cut).unwrap();
        assert_eq!(p_cut.nnz(), 0);
        assert_eq!(p_cut.n_populated(), 0);
        let o_cut = p_cut.apply_single(&vals).unwrap();
        assert!(o_cut.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn test_voronoi_cache_lru_and_clear_and_large_cell_quickselect() {
        // Test quickselect branch (`n > MEDIAN_SORT_CUTOFF = 32`) on a 64-point cell
        let tlat = vec![deg2rad(0.0)];
        let tlon = vec![deg2rad(0.0)];
        let slat: Vec<f64> = (0..64)
            .map(|j| deg2rad(-0.5 + 0.015 * (j as f64)))
            .collect();
        let slon: Vec<f64> = (0..64)
            .map(|j| deg2rad(-0.5 + 0.015 * (j as f64)))
            .collect();
        // Shuffled deterministic permutation of 1.0..=64.0 -> median = 32.5, median_integral = 33
        let vals: Vec<f64> = (0..64).map(|j| (((j * 37 + 13) % 64) + 1) as f64).collect();

        let cache = VoronoiPlanCache::new();
        assert!(cache.is_empty());
        let p1 = cache
            .get_or_build(
                &slat,
                &slon,
                &tlat,
                &tlon,
                None,
                None,
                None,
                &VoronoiConfig::default(),
            )
            .unwrap();
        let p2 = cache
            .get_or_build(
                &slat,
                &slon,
                &tlat,
                &tlon,
                None,
                None,
                None,
                &VoronoiConfig::default(),
            )
            .unwrap();
        assert!(Arc::ptr_eq(&p1, &p2), "cache hit must return same Arc");
        assert_eq!(cache.len(), 1);

        assert_eq!(
            p1.apply_stats_single(&vals, VoronoiStat::Median).unwrap()[0],
            32.5
        );
        assert_eq!(
            p1.apply_stats_single(&vals, VoronoiStat::MedianIntegral)
                .unwrap()[0],
            33.0
        );

        cache.clear();
        assert!(cache.is_empty());
        clear_voronoi_caches();
        assert!(global_voronoi_cache().is_empty());

        // Stat parser round-trip
        for name in [
            "mean",
            "weighted_mean",
            "sum",
            "min",
            "max",
            "count",
            "variance",
            "stddev",
            "median",
            "median-integral",
            "mode",
            "mode-integral",
            "mode-boolean",
        ] {
            assert!(VoronoiStat::parse(name).is_ok(), "failed to parse {name}");
        }
    }

    #[test]
    fn test_voronoi_parallel_ocean_lsm_and_zero_weight_edge_cases() {
        // 4096 ocean-only source points (exercises parallel Rayon Pass 1 & batch paths!)
        let s_lats_deg: Vec<f64> = (0..64).map(|i| -78.0 + 2.4 * (i as f64)).collect();
        let s_lons_deg: Vec<f64> = (0..64).map(|j| 2.5 + 5.6 * (j as f64)).collect();
        let (slat, slon) = make_latlon_points(&s_lats_deg, &s_lons_deg);
        let n_src = slat.len();
        let src_lsm = vec![false; n_src]; // pure ocean source (like ORCA!)

        // 16x16 target grid: half land (true), half ocean (false)
        let t_lats_deg: Vec<f64> = (0..16).map(|i| -75.0 + 10.0 * (i as f64)).collect();
        let t_lons_deg: Vec<f64> = (0..16).map(|j| 10.0 + 22.0 * (j as f64)).collect();
        let (tlat, tlon) = make_latlon_points(&t_lats_deg, &t_lons_deg);
        let n_tgt = tlat.len();
        let tgt_lsm: Vec<bool> = (0..n_tgt).map(|i| i % 2 == 0).collect();

        let cfg = VoronoiConfig {
            fill_unassigned_nearest: true,
            ..VoronoiConfig::default()
        };
        let plan = VoronoiPlan::build(
            &slat,
            &slon,
            &tlat,
            &tlon,
            None,
            Some(&src_lsm),
            Some(&tgt_lsm),
            &cfg,
        )
        .unwrap();
        // Every land target cell MUST stay empty (zero ocean-to-land leakage), every ocean target populated!
        for i in 0..n_tgt {
            if tgt_lsm[i] {
                assert!(
                    plan.cell_sources(i).is_empty(),
                    "land cell {i} leaked ocean!"
                );
            } else {
                assert!(
                    !plan.cell_sources(i).is_empty(),
                    "ocean cell {i} should be populated!"
                );
            }
        }

        // Parallel 6-field batch determinism vs single-field across f64 & f32
        let mut batch = vec![0.0_f64; 6 * n_src];
        for f in 0..6 {
            for j in 0..n_src {
                batch[f * n_src + j] = 280.0 + (f as f64) * 2.0 + 5.0 * slat[j].sin();
            }
        }
        for &st in &[
            VoronoiStat::Mean,
            VoronoiStat::Variance,
            VoronoiStat::Median,
        ] {
            let out_b = plan.apply_stats_batch(&batch, 6, st).unwrap();
            for f in 0..6 {
                let out_s = plan
                    .apply_stats_single(&batch[f * n_src..(f + 1) * n_src], st)
                    .unwrap();
                let sl = &out_b[f * n_tgt..(f + 1) * n_tgt];
                for i in 0..n_tgt {
                    if tgt_lsm[i] {
                        assert!(sl[i].is_nan() && out_s[i].is_nan());
                    } else {
                        assert_eq!(sl[i].to_bits(), out_s[i].to_bits());
                    }
                }
            }
        }

        // Zero-weight cell edge case: all weights in cell 0 are 0.0 -> WeightedMean returns NaN!
        let zw = vec![0.0, 0.0, 2.0, 3.0];
        let zt_lat = vec![deg2rad(0.0), deg2rad(0.0)];
        let zt_lon = vec![deg2rad(0.0), deg2rad(10.0)];
        let zs_lat = vec![deg2rad(0.0); 4];
        let zs_lon = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(10.1), deg2rad(9.9)];
        let zvals = vec![10.0_f64, 20.0, 30.0, 40.0];
        let zplan = VoronoiPlan::build(
            &zs_lat,
            &zs_lon,
            &zt_lat,
            &zt_lon,
            Some(&zw),
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();
        let zout = zplan.apply_single(&zvals).unwrap();
        assert!(zout[0].is_nan(), "zero-weight cell must yield NaN");
        assert!((zout[1] - (2.0 * 30.0 + 3.0 * 40.0) / 5.0).abs() <= 1e-14);
    }

    #[test]
    fn test_voronoi_audit_regressions_mode_bool_05_ulp_ties_chan_var_and_zero_mismatch_lsm() {
        // 1. ModeBoolean exact `v >= 0.5` boundary (`ModeT.h:135`, `min_ <= value`)
        let tlat = vec![deg2rad(0.0)];
        let tlon = vec![deg2rad(0.0)];
        let slat = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(0.2)];
        let slon = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(0.0)];
        let plan_3 = VoronoiPlan::build(
            &slat,
            &slon,
            &tlat,
            &tlon,
            None,
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();
        // Two values at exact 0.5 and one at 0.4 -> 2 >= 0.5 vs 1 < 0.5 -> MUST be 1.0!
        assert_eq!(
            plan_3
                .apply_stats_single(&[0.5_f64, 0.5, 0.4], VoronoiStat::ModeBoolean)
                .unwrap()[0],
            1.0
        );

        // 2. Chan compensated two-pass Variance/StdDev numerical stability on shifted 1e9 + {1..4}
        //    plus len == 2 finite and len == 2 with NaN
        let slat4 = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(0.2), deg2rad(-0.2)];
        let slon4 = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(0.2), deg2rad(-0.2)];
        let plan_4 = VoronoiPlan::build(
            &slat4,
            &slon4,
            &tlat,
            &tlon,
            None,
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();
        let shifted = [1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0];
        let v_shift = plan_4
            .apply_stats_single(&shifted, VoronoiStat::Variance)
            .unwrap()[0];
        let expected_var = 5.0 / 3.0;
        assert!(
            (v_shift - expected_var).abs() <= 1e-13 * expected_var,
            "Chan compensated variance drift on 1e9+{{1..4}}: got={v_shift:.16e}, exp={expected_var:.16e}"
        );
        let plan_2 = VoronoiPlan::build(
            &slat[..2],
            &slon[..2],
            &tlat,
            &tlon,
            None,
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();
        assert!(
            (plan_2
                .apply_stats_single(&[1.0e9 + 1.0, 1.0e9 + 3.0], VoronoiStat::Variance)
                .unwrap()[0]
                - 2.0)
                .abs()
                <= 1e-13
        );
        assert_eq!(
            plan_2
                .apply_stats_single(&[5.0_f64, f64::NAN], VoronoiStat::Variance)
                .unwrap()[0],
            0.0
        );
        assert!(plan_2
            .apply_stats_single(&[f64::NAN, f64::NAN], VoronoiStat::Variance)
            .unwrap()[0]
            .is_nan());

        // 3. `mir_tie_tolerance_m = Some(0.0)` still captures ULP-tied symmetric neighbors via `approx_eq_d2`
        let eq_tlat = vec![deg2rad(0.0), deg2rad(0.0)];
        let eq_tlon = vec![deg2rad(1.0), deg2rad(-1.0)];
        let eq_slat = vec![deg2rad(0.0)];
        let eq_slon = vec![deg2rad(0.0)];
        let cfg_tol0 = VoronoiConfig {
            mir_tie_tolerance_m: Some(0.0),
            fill_unassigned_nearest: false,
            ..VoronoiConfig::default()
        };
        let p_tol0 = VoronoiPlan::build(
            &eq_slat, &eq_slon, &eq_tlat, &eq_tlon, None, None, None, &cfg_tol0,
        )
        .unwrap();
        assert_eq!(p_tol0.cell_sources(0), &[0]);
        assert_eq!(p_tol0.cell_sources(1), &[0]);

        // 4. Zero-mismatch LSM with `lsm_weight_adjustment = Some(0.2)` skips allocating `weights`!
        let ocean_s = vec![false; 4];
        let ocean_t = vec![false; 1];
        let p_nomismatch = VoronoiPlan::build(
            &slat4,
            &slon4,
            &tlat,
            &tlon,
            None,
            Some(&ocean_s),
            Some(&ocean_t),
            &VoronoiConfig::mir_default(),
        )
        .unwrap();
        assert!(
            !p_nomismatch.is_weighted(),
            "zero-mismatch LSM must skip weights allocation (0 B weights)"
        );
    }

    #[test]
    fn test_voronoi_all_missing_value_modes() {
        let tlat = vec![deg2rad(0.0)];
        let tlon = vec![deg2rad(0.0)];
        let slat = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(0.2)];
        let slon = vec![deg2rad(0.1), deg2rad(-0.1), deg2rad(0.0)];
        let weights = [5.0_f64, 2.0, 1.0];
        let plan = VoronoiPlan::build(
            &slat,
            &slon,
            &tlat,
            &tlon,
            Some(&weights),
            None,
            None,
            &VoronoiConfig::default(),
        )
        .unwrap();

        // All finite: weighted mean vs Heaviest (snaps to index 0 -> 10.0)
        let all_fin = [10.0_f64, 20.0, 40.0];
        let wmean = plan
            .apply_single_with_mode(&all_fin, MissingValueMode::MissingIfHeaviest)
            .unwrap()[0];
        assert!((wmean - (50.0 + 40.0 + 40.0) / 8.0).abs() <= 1.0e-14);
        let h_fin = plan
            .apply_single_with_mode(&all_fin, MissingValueMode::Heaviest)
            .unwrap()[0];
        assert!((h_fin - 10.0).abs() <= 1.0e-14);

        // Lightest missing (index 2): MissingIfAny -> NaN; MissingIfHeaviest -> renorm; Heaviest -> 10.0
        let light_nan = [10.0_f64, 20.0, f64::NAN];
        assert!(plan
            .apply_single_with_mode(&light_nan, MissingValueMode::MissingIfAny)
            .unwrap()[0]
            .is_nan());
        let mh_light = plan
            .apply_single_with_mode(&light_nan, MissingValueMode::MissingIfHeaviest)
            .unwrap()[0];
        assert!((mh_light - 90.0 / 7.0).abs() <= 1.0e-14);
        assert!(
            (plan
                .apply_single_with_mode(&light_nan, MissingValueMode::Heaviest)
                .unwrap()[0]
                - 10.0)
                .abs()
                <= 1.0e-14
        );

        // Heaviest missing (index 0): MissingIfHeaviest/Heaviest/MissingIfAny -> NaN; MissingIfAll -> renorm
        let heavy_nan = [f64::NAN, 20.0, 40.0];
        for m in [
            MissingValueMode::MissingIfAny,
            MissingValueMode::MissingIfHeaviest,
            MissingValueMode::Heaviest,
        ] {
            assert!(plan.apply_single_with_mode(&heavy_nan, m).unwrap()[0].is_nan());
        }
        let all_m = plan
            .apply_single_with_mode(&heavy_nan, MissingValueMode::MissingIfAll)
            .unwrap()[0];
        assert!((all_m - 80.0 / 3.0).abs() <= 1.0e-14);

        // Batch f32 + stats MissingIfAny
        let b32 = [10.0_f32, 20.0, f32::NAN, 10.0, 20.0, 40.0];
        let stats_any = plan
            .apply_stats_batch_with_mode(&b32, 2, VoronoiStat::Sum, MissingValueMode::MissingIfAny)
            .unwrap();
        assert!(stats_any[0].is_nan() && (stats_any[1] - 70.0).abs() <= 1e-5);
    }
}

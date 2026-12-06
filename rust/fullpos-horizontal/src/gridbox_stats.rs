//! Authentic ECMWF `MIR 1.30.2` `GridBoxStatistics` area-overlap statistical reductions.
//!
//! Computes cell-level statistical reductions over exact spherical cell-overlap footprints
//! reused directly from [`ConservativePlan`] (`global_conservative_cache()`), avoiding any
//! duplicate overlap geometry construction:
//! - All 13 `MIR 1.30.2` `Statistics` reductions matching [`crate::voronoi::VoronoiStat`]:
//!   `Mean`, `WeightedMean`, `Sum`, `Min`, `Max`, `Count`, `Variance`, `StdDev`, `Median`,
//!   `MedianIntegral`, `Mode`, `ModeIntegral`, `ModeBoolean`.
//! - Continuous `Quantile` (`q in [0.0, 1.0]`) supporting both unweighted sample quantiles and
//!   overlap-area-weighted midpoint-CDF quantiles.
//! - All ECMWF `MIR` [`MissingValueMode`] policies (`Renormalize` / `MissingIfAll`,
//!   `MissingIfAny`, `MissingIfHeaviest`, `Heaviest`).
//!
//! # Memory & Performance Design
//! - `WeightedMean` delegates directly to [`ConservativePlan`]'s existing tiled SpMM without
//!   materializing any CSR footprint.
//! - Other reductions reuse [`ConservativePlan::sparse_csr`] zero-copy when already sparse, or
//!   materialize the CSR footprint once lazily via [`OnceLock`] inside a bounded LRU
//!   [`GridBoxStatsPlanCache`] (`MAX_CACHED_PLANS = 8`).
//! - Native `f32`/`f64` Rayon-parallel execution with `ZeroAllocFloat` (`alloc_zeroed`/`calloc`)
//!   outputs, `nfields == 0` empty-batch support, and `for_each_init` thread-local reusable
//!   scratch buffers (`0` per-cell heap allocations).

use std::sync::{Arc, Mutex, OnceLock};

use fullpos_core::{FullposError, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::conservative::{global_conservative_cache, ConservativeGrid, ConservativePlan};
use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{should_parallelize, Fingerprint, MAX_CACHED_PLANS};
use crate::vector::ZeroAllocFloat;

/// Target-cell tile size for single/few-field parallel execution.
const GRIDBOX_TARGET_TILE: usize = 4_096;

/// Small-cell cutoff below which sorting in L1 cache beats quickselect.
const ORDER_SORT_CUTOFF: usize = 32;

/// Statistical reduction supported by [`GridBoxStatsPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GridBoxStat {
    /// Unweighted arithmetic mean over valid overlapping source cells (`NaN` if 0 valid).
    Mean,
    /// Overlap-area-weighted conservative mean (`NaN` if 0 valid; delegated directly to
    /// [`ConservativePlan`] tiled SpMM).
    WeightedMean,
    /// Sum of valid overlapping source cells (`NaN` if 0 valid).
    Sum,
    /// Minimum valid overlapping source cell (`NaN` if 0 valid).
    Min,
    /// Maximum valid overlapping source cell (`NaN` if 0 valid).
    Max,
    /// Count of valid overlapping source cells as `f64` (`0.0` if empty or all missing).
    Count,
    /// Unbiased sample variance `s^2 = M2 / (n - 1)` (`n == 0 => NaN`, `n == 1 => 0.0`).
    Variance,
    /// Sample standard deviation `sqrt(Variance)` (`n == 0 => NaN`, `n == 1 => 0.0`).
    StdDev,
    /// Continuous floating-point median (`n == 0 => NaN`, odd `n => s[n/2]`,
    /// even `n => 0.5 * (s[n/2 - 1] + s[n/2])`).
    Median,
    /// Authentic `MIR 1.30.2` `median-integral`: rounds valid values with `f64::round()`
    /// (`std::lround`) and resolves even-count ties via `disambiguate_max`.
    MedianIntegral,
    /// Discrete mode over finite valid values (`-0.0` normalized to `+0.0`), breaking frequency
    /// ties via `disambiguate_max`.
    Mode,
    /// Authentic `MIR 1.30.2` `mode-integral`: rounds valid values with `f64::round()` and
    /// resolves frequency ties via `disambiguate_max`.
    ModeIntegral,
    /// Authentic `MIR 1.30.2` `mode-boolean`: majority vote against `0.5` (`>= 0.5 => 1`, else
    /// `0`), breaking exact ties via `disambiguate_max`.
    ModeBoolean,
    /// Continuous quantile at `q in [0.0, 1.0]` (unweighted linear interpolation or
    /// overlap-area-weighted midpoint CDF).
    Quantile,
}

impl GridBoxStat {
    /// Parse a user-facing statistic name (case-insensitive, `-` and `_` normalized).
    pub fn parse(name: &str) -> Result<Self> {
        let key = name.trim().to_ascii_lowercase().replace('-', "_");
        match key.as_str() {
            "mean" | "average" | "avg" => Ok(Self::Mean),
            "weighted_mean" | "weighted" | "area_mean" | "gridbox_average" => {
                Ok(Self::WeightedMean)
            }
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
            "quantile" => Ok(Self::Quantile),
            _ => Err(FullposError::InvalidArgument(format!(
                "unknown gridbox statistic '{name}' (expected one of: mean, weighted_mean, sum, min, max, count, variance, stddev, median, median_integral, mode, mode_integral, mode_boolean, quantile)"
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
            Self::Quantile => "quantile",
        }
    }
}

/// Reduction options for [`GridBoxStatsPlan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridBoxStatsOptions {
    /// Quantile level `q in [0.0, 1.0]` when `stat == GridBoxStat::Quantile`.
    pub quantile: Option<f64>,
    /// If `true` and `stat == GridBoxStat::Quantile`, weight each overlapping source value by its
    /// spherical overlap area fraction instead of equal sample weight.
    pub weighted_quantile: bool,
    /// Tie-breaking rule for `MedianIntegral`, `Mode`, `ModeIntegral`, and `ModeBoolean`
    /// (`true` = larger value wins, matching `MIR 1.30.2` `mode-disambiguate-max = true`).
    pub disambiguate_max: bool,
}

impl Default for GridBoxStatsOptions {
    fn default() -> Self {
        Self {
            quantile: None,
            weighted_quantile: false,
            disambiguate_max: true,
        }
    }
}

impl GridBoxStatsOptions {
    /// Validate options for the selected [`GridBoxStat`] and return the resolved quantile level.
    pub fn validate(&self, stat: GridBoxStat) -> Result<f64> {
        match (stat, self.quantile) {
            (GridBoxStat::Quantile, Some(q)) => {
                if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                    return Err(FullposError::InvalidArgument(format!(
                        "gridbox quantile must be finite and in [0.0, 1.0], got {q}"
                    )));
                }
                Ok(q)
            }
            (GridBoxStat::Quantile, None) => Err(FullposError::InvalidArgument(
                "gridbox stat='quantile' requires quantile in [0.0, 1.0]".to_string(),
            )),
            (_, Some(_)) => Err(FullposError::InvalidArgument(format!(
                "quantile is only valid with stat='quantile', got stat='{}'",
                stat.as_str()
            ))),
            (_, None) => Ok(0.5),
        }
    }
}

#[derive(Debug)]
struct MaterializedCsr {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    weights: Vec<f64>,
}

/// Reusable gridbox statistics plan backed by a cached [`ConservativePlan`].
#[derive(Debug)]
pub struct GridBoxStatsPlan {
    plan: Arc<ConservativePlan>,
    csr: OnceLock<std::result::Result<MaterializedCsr, String>>,
}

impl GridBoxStatsPlan {
    /// Build a [`GridBoxStatsPlan`] by reusing the global [`ConservativePlan`] cache.
    pub fn build(src: &ConservativeGrid, tgt: &ConservativeGrid) -> Result<Self> {
        let plan = global_conservative_cache().get_or_build(src, tgt)?;
        Ok(Self::from_conservative_plan(plan))
    }

    /// Wrap an existing [`ConservativePlan`] without rebuilding overlap geometry.
    pub fn from_conservative_plan(plan: Arc<ConservativePlan>) -> Self {
        Self {
            plan,
            csr: OnceLock::new(),
        }
    }

    /// Number of source grid cells.
    #[inline]
    pub fn n_src(&self) -> usize {
        self.plan.n_src
    }

    /// Number of target grid cells.
    #[inline]
    pub fn n_tgt(&self) -> usize {
        self.plan.n_tgt
    }

    /// Borrow the underlying [`ConservativePlan`].
    #[inline]
    pub fn conservative_plan(&self) -> &Arc<ConservativePlan> {
        &self.plan
    }

    /// Borrow `(row_ptr, col_idx, weights)` CSR footprint, materializing once from `plan` only
    /// when `plan` is not already `SparseCsr`.
    fn csr_footprint(&self) -> Result<(&[usize], &[u32], &[f64])> {
        if let Some(csr) = self.plan.sparse_csr() {
            return Ok(csr);
        }
        let cached = self.csr.get_or_init(|| {
            self.plan
                .to_csr()
                .map(|w| MaterializedCsr {
                    row_ptr: w.row_ptr.into_iter().map(|v| v as usize).collect(),
                    col_idx: w.col_idx,
                    weights: w.weights,
                })
                .map_err(|e| e.to_string())
        });
        match cached {
            Ok(c) => Ok((&c.row_ptr, &c.col_idx, &c.weights)),
            Err(msg) => Err(FullposError::InvalidGrid(msg.clone())),
        }
    }

    /// Apply a [`GridBoxStat`] reduction to a single field `(n_src,) -> (n_tgt,)`.
    pub fn apply_single<T: ZeroAllocFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        stat: GridBoxStat,
        options: &GridBoxStatsOptions,
    ) -> Result<Vec<T>> {
        self.apply_single_with_mode(
            values,
            src_mask,
            stat,
            options,
            MissingValueMode::Renormalize,
        )
    }

    /// Apply a [`GridBoxStat`] reduction to a single field with an explicit [`MissingValueMode`].
    pub fn apply_single_with_mode<T: ZeroAllocFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        stat: GridBoxStat,
        options: &GridBoxStatsOptions,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        let q = options.validate(stat)?;
        if values.len() != self.n_src() {
            return Err(FullposError::dim_mismatch(
                format!("{} source cells", self.n_src()),
                format!("{} elements", values.len()),
            ));
        }
        if let Some(m) = src_mask {
            if m.len() != self.n_src() {
                return Err(FullposError::dim_mismatch(
                    format!("{} source mask entries", self.n_src()),
                    format!("{} mask entries", m.len()),
                ));
            }
        }
        if stat == GridBoxStat::WeightedMean {
            return self
                .plan
                .apply_single_with_mode(values, src_mask, missing_mode);
        }

        let (row_ptr, col_idx, weights) = self.csr_footprint()?;
        let n_tgt = self.n_tgt();
        let mut out = T::vec_zeroed(n_tgt);
        if n_tgt == 0 {
            return Ok(out);
        }
        let work = n_tgt.max(col_idx.len());
        apply_field_into(
            row_ptr,
            col_idx,
            weights,
            n_tgt,
            values,
            src_mask,
            &mut out,
            stat,
            q,
            options,
            missing_mode,
            should_parallelize(work),
        );
        Ok(out)
    }

    /// Apply a [`GridBoxStat`] reduction to a C-contiguous field-major batch
    /// `(nfields, n_src) -> (nfields, n_tgt)` (supports `nfields == 0`).
    pub fn apply_batch<T: ZeroAllocFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        stat: GridBoxStat,
        options: &GridBoxStatsOptions,
    ) -> Result<Vec<T>> {
        self.apply_batch_with_mode(
            values,
            nfields,
            src_mask,
            stat,
            options,
            MissingValueMode::Renormalize,
        )
    }

    /// Apply a [`GridBoxStat`] reduction to a C-contiguous field-major batch
    /// `(nfields, n_src) -> (nfields, n_tgt)` with an explicit [`MissingValueMode`]
    /// (supports `nfields == 0`).
    pub fn apply_batch_with_mode<T: ZeroAllocFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        stat: GridBoxStat,
        options: &GridBoxStatsOptions,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        let q = options.validate(stat)?;
        let n_src = self.n_src();
        let n_tgt = self.n_tgt();
        let expected = n_src.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument(
                "gridbox_stats batch input size overflows usize".to_string(),
            )
        })?;
        if values.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!("{expected} elements ({nfields} fields x {n_src} src)"),
                format!("{} elements", values.len()),
            ));
        }
        let per_field_mask = match src_mask {
            None => false,
            Some(m) if m.len() == n_src => false,
            Some(m) if m.len() == expected => true,
            Some(m) => {
                return Err(FullposError::dim_mismatch(
                    format!("{n_src} or {expected} mask entries"),
                    format!("{} mask entries", m.len()),
                ));
            }
        };
        if nfields == 0 {
            return Ok(Vec::new());
        }
        if stat == GridBoxStat::WeightedMean {
            return self
                .plan
                .apply_batch_with_mode(values, nfields, src_mask, missing_mode);
        }

        let (row_ptr, col_idx, weights) = self.csr_footprint()?;
        let out_len = n_tgt.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument(
                "gridbox_stats batch output size overflows usize".to_string(),
            )
        })?;
        let mut out = T::vec_zeroed(out_len);
        if n_tgt == 0 {
            return Ok(out);
        }

        let n_threads = rayon::current_num_threads();
        let field_work = n_tgt.max(col_idx.len());
        let total_work = field_work.saturating_mul(nfields);

        if nfields > 1 && should_parallelize(total_work) {
            let par_inner = nfields < n_threads && field_work >= PAR_WORK_THRESHOLD;
            if par_inner {
                out.par_chunks_exact_mut(n_tgt)
                    .zip(values.par_chunks_exact(n_src))
                    .enumerate()
                    .for_each(|(f, (out_f, src_f))| {
                        let mask_f = slice_field_mask(src_mask, per_field_mask, f, n_src);
                        apply_field_into(
                            row_ptr,
                            col_idx,
                            weights,
                            n_tgt,
                            src_f,
                            mask_f,
                            out_f,
                            stat,
                            q,
                            options,
                            missing_mode,
                            true,
                        );
                    });
            } else {
                out.par_chunks_exact_mut(n_tgt)
                    .zip(values.par_chunks_exact(n_src))
                    .enumerate()
                    .for_each_init(
                        || StatScratch::for_stat(stat, options.weighted_quantile),
                        |scratch, (f, (out_f, src_f))| {
                            let mask_f = slice_field_mask(src_mask, per_field_mask, f, n_src);
                            let (eff_mode, all_valid) =
                                resolve_field_validity(src_f, mask_f, missing_mode);
                            eval_range_with_mode(
                                row_ptr,
                                col_idx,
                                weights,
                                src_f,
                                mask_f,
                                out_f,
                                0,
                                stat,
                                q,
                                options.disambiguate_max,
                                options.weighted_quantile,
                                eff_mode,
                                all_valid,
                                scratch,
                            );
                        },
                    );
            }
        } else if nfields > 1 {
            let mut scratch = StatScratch::for_stat(stat, options.weighted_quantile);
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(n_tgt)
                .zip(values.chunks_exact(n_src))
                .enumerate()
            {
                let mask_f = slice_field_mask(src_mask, per_field_mask, f, n_src);
                let (eff_mode, all_valid) = resolve_field_validity(src_f, mask_f, missing_mode);
                eval_range_with_mode(
                    row_ptr,
                    col_idx,
                    weights,
                    src_f,
                    mask_f,
                    out_f,
                    0,
                    stat,
                    q,
                    options.disambiguate_max,
                    options.weighted_quantile,
                    eff_mode,
                    all_valid,
                    &mut scratch,
                );
            }
        } else {
            apply_field_into(
                row_ptr,
                col_idx,
                weights,
                n_tgt,
                values,
                src_mask,
                &mut out,
                stat,
                q,
                options,
                missing_mode,
                should_parallelize(field_work),
            );
        }

        Ok(out)
    }
}

#[inline]
fn slice_field_mask(
    src_mask: Option<&[bool]>,
    per_field_mask: bool,
    f: usize,
    n_src: usize,
) -> Option<&[bool]> {
    src_mask.map(|m| {
        if per_field_mask {
            &m[f * n_src..(f + 1) * n_src]
        } else {
            m
        }
    })
}

#[inline]
fn resolve_field_validity<T: ZeroAllocFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> (MissingValueMode, bool) {
    let all_valid = src_mask.is_none() && src.iter().all(|v| v.is_finite());
    let eff_mode = if all_valid && missing_mode != MissingValueMode::Heaviest {
        MissingValueMode::Renormalize
    } else {
        missing_mode
    };
    (eff_mode, all_valid)
}

#[allow(clippy::too_many_arguments)]
fn apply_field_into<T: ZeroAllocFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    n_tgt: usize,
    src: &[T],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    stat: GridBoxStat,
    q: f64,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
    par_tiles: bool,
) {
    let (eff_mode, all_valid) = resolve_field_validity(src, src_mask, missing_mode);
    if par_tiles && n_tgt > 1 {
        let avg_deg = (col_idx.len() / n_tgt.max(1)).max(1);
        let min_tile = (256 / avg_deg).max(1);
        let tile = (n_tgt / (rayon::current_num_threads() * 4).max(1))
            .clamp(min_tile, GRIDBOX_TARGET_TILE);
        if n_tgt > tile {
            out.par_chunks_mut(tile).enumerate().for_each_init(
                || StatScratch::for_stat(stat, options.weighted_quantile),
                |scratch, (ti, chunk)| {
                    eval_range_with_mode(
                        row_ptr,
                        col_idx,
                        weights,
                        src,
                        src_mask,
                        chunk,
                        ti * tile,
                        stat,
                        q,
                        options.disambiguate_max,
                        options.weighted_quantile,
                        eff_mode,
                        all_valid,
                        scratch,
                    );
                },
            );
            return;
        }
    }
    let mut scratch = StatScratch::for_stat(stat, options.weighted_quantile);
    eval_range_with_mode(
        row_ptr,
        col_idx,
        weights,
        src,
        src_mask,
        out,
        0,
        stat,
        q,
        options.disambiguate_max,
        options.weighted_quantile,
        eff_mode,
        all_valid,
        &mut scratch,
    );
}

#[inline]
fn is_valid_src(src_mask: Option<&[bool]>, idx: usize, v: f64) -> bool {
    src_mask.is_none_or(|m| m[idx]) && v.is_finite()
}

#[allow(clippy::too_many_arguments)]
fn eval_range_with_mode<T: ZeroAllocFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    stat: GridBoxStat,
    q: f64,
    disambiguate_max: bool,
    weighted_quantile: bool,
    missing_mode: MissingValueMode,
    all_valid: bool,
    scratch: &mut StatScratch,
) {
    if missing_mode == MissingValueMode::Heaviest {
        let nan = T::from_f64(f64::NAN);
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i];
            let e = row_ptr[i + 1];
            if s == e {
                *out_cell = if stat == GridBoxStat::Count {
                    T::ZERO
                } else {
                    nan
                };
                continue;
            }
            let best_off = heaviest_weight_index(&weights[s..e]).unwrap_or(0);
            let idx = col_idx[s + best_off] as usize;
            let v = src[idx];
            let vf = v.to_f64();
            *out_cell = if !is_valid_src(src_mask, idx, vf) {
                if stat == GridBoxStat::Count {
                    T::ZERO
                } else {
                    nan
                }
            } else {
                match stat {
                    GridBoxStat::Count => T::from_f64(1.0),
                    GridBoxStat::Variance | GridBoxStat::StdDev => T::ZERO,
                    GridBoxStat::MedianIntegral | GridBoxStat::ModeIntegral => {
                        T::from_f64((vf.round() as i64) as f64)
                    }
                    GridBoxStat::Mode => T::from_f64(if vf == 0.0 { 0.0 } else { vf }),
                    GridBoxStat::ModeBoolean => T::from_f64(if vf >= 0.5 { 1.0 } else { 0.0 }),
                    _ => v,
                }
            };
        }
        return;
    }

    eval_range_with_scratch(
        row_ptr,
        col_idx,
        weights,
        src,
        src_mask,
        dst,
        row_start,
        stat,
        q,
        disambiguate_max,
        weighted_quantile,
        all_valid,
        scratch,
    );

    if missing_mode.is_renormalize() {
        return;
    }

    let nan = T::from_f64(f64::NAN);
    match missing_mode {
        MissingValueMode::MissingIfAny => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let any_missing = col_idx[s..e].iter().zip(&weights[s..e]).any(|(&j, &w)| {
                    let idx = j as usize;
                    w > 0.0 && !is_valid_src(src_mask, idx, src[idx].to_f64())
                });
                if any_missing {
                    *out_cell = nan;
                }
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                if s == e {
                    continue;
                }
                let best_off = heaviest_weight_index(&weights[s..e]).unwrap_or(0);
                let idx = col_idx[s + best_off] as usize;
                if !is_valid_src(src_mask, idx, src[idx].to_f64()) {
                    *out_cell = nan;
                }
            }
        }
        MissingValueMode::Renormalize
        | MissingValueMode::MissingIfAll
        | MissingValueMode::Heaviest => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_range_with_scratch<T: ZeroAllocFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    stat: GridBoxStat,
    q: f64,
    disambiguate_max: bool,
    weighted_quantile: bool,
    all_valid: bool,
    scratch: &mut StatScratch,
) {
    match stat {
        GridBoxStat::WeightedMean => {
            unreachable!("WeightedMean delegates directly to ConservativePlan")
        }
        GridBoxStat::Mean => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let len = e - s;
                if len == 0 {
                    *out_cell = T::from_f64(f64::NAN);
                    continue;
                }
                let cols = &col_idx[s..e];
                if all_valid {
                    let mut sum = 0.0_f64;
                    for &j in cols {
                        sum += src[j as usize].to_f64();
                    }
                    *out_cell = T::from_f64(sum / (len as f64));
                } else {
                    let mut sum = 0.0_f64;
                    let mut cnt = 0_usize;
                    for &j in cols {
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if is_valid_src(src_mask, idx, v) {
                            sum += v;
                            cnt += 1;
                        }
                    }
                    *out_cell = T::from_f64(if cnt > 0 {
                        sum / (cnt as f64)
                    } else {
                        f64::NAN
                    });
                }
            }
        }
        GridBoxStat::Sum => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                if s == e {
                    *out_cell = T::from_f64(f64::NAN);
                    continue;
                }
                let cols = &col_idx[s..e];
                if all_valid {
                    let mut sum = 0.0_f64;
                    for &j in cols {
                        sum += src[j as usize].to_f64();
                    }
                    *out_cell = T::from_f64(sum);
                } else {
                    let mut sum = 0.0_f64;
                    let mut cnt = 0_usize;
                    for &j in cols {
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if is_valid_src(src_mask, idx, v) {
                            sum += v;
                            cnt += 1;
                        }
                    }
                    *out_cell = T::from_f64(if cnt > 0 { sum } else { f64::NAN });
                }
            }
        }
        GridBoxStat::Min => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let mut best = f64::INFINITY;
                if all_valid {
                    for &j in &col_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v < best {
                            best = v;
                        }
                    }
                } else {
                    for &j in &col_idx[s..e] {
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if is_valid_src(src_mask, idx, v) && v < best {
                            best = v;
                        }
                    }
                }
                *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
            }
        }
        GridBoxStat::Max => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let mut best = f64::NEG_INFINITY;
                if all_valid {
                    for &j in &col_idx[s..e] {
                        let v = src[j as usize].to_f64();
                        if v > best {
                            best = v;
                        }
                    }
                } else {
                    for &j in &col_idx[s..e] {
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if is_valid_src(src_mask, idx, v) && v > best {
                            best = v;
                        }
                    }
                }
                *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
            }
        }
        GridBoxStat::Count => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let cnt = if all_valid {
                    e - s
                } else {
                    let mut c = 0_usize;
                    for &j in &col_idx[s..e] {
                        let idx = j as usize;
                        if is_valid_src(src_mask, idx, src[idx].to_f64()) {
                            c += 1;
                        }
                    }
                    c
                };
                *out_cell = T::from_f64(cnt as f64);
            }
        }
        GridBoxStat::Variance | GridBoxStat::StdDev => {
            let take_sqrt = stat == GridBoxStat::StdDev;
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let len = e - s;
                if len == 0 {
                    *out_cell = T::from_f64(f64::NAN);
                    continue;
                }
                let cols = &col_idx[s..e];
                if all_valid {
                    if len == 1 {
                        *out_cell = T::ZERO;
                        continue;
                    }
                    if len == 2 {
                        let d = src[cols[0] as usize].to_f64() - src[cols[1] as usize].to_f64();
                        let var = 0.5 * d * d;
                        *out_cell = T::from_f64(if take_sqrt { var.sqrt() } else { var });
                        continue;
                    }
                    let mut sum = 0.0_f64;
                    for &j in cols {
                        sum += src[j as usize].to_f64();
                    }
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
                    let mut fsum = 0.0_f64;
                    let mut cnt = 0_usize;
                    for &j in cols {
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if is_valid_src(src_mask, idx, v) {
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
                            let idx = j as usize;
                            let v = src[idx].to_f64();
                            if is_valid_src(src_mask, idx, v) {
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
        GridBoxStat::Median => {
            let buf = &mut scratch.f64_buf;
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                collect_valid_f64(
                    col_idx,
                    row_ptr[i],
                    row_ptr[i + 1],
                    src,
                    src_mask,
                    all_valid,
                    buf,
                );
                *out_cell = T::from_f64(eval_quantile_unweighted(buf, 0.5));
            }
        }
        GridBoxStat::Quantile => {
            if weighted_quantile {
                let vw_buf = &mut scratch.vw_buf;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let s = row_ptr[i];
                    let e = row_ptr[i + 1];
                    vw_buf.clear();
                    for (&j, &w) in col_idx[s..e].iter().zip(&weights[s..e]) {
                        if w <= 0.0 {
                            continue;
                        }
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if all_valid || is_valid_src(src_mask, idx, v) {
                            vw_buf.push((if v == 0.0 { 0.0 } else { v }, w));
                        }
                    }
                    *out_cell = T::from_f64(eval_quantile_weighted(vw_buf, q));
                }
            } else {
                let buf = &mut scratch.f64_buf;
                for (local_i, out_cell) in dst.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    collect_valid_f64(
                        col_idx,
                        row_ptr[i],
                        row_ptr[i + 1],
                        src,
                        src_mask,
                        all_valid,
                        buf,
                    );
                    *out_cell = T::from_f64(eval_quantile_unweighted(buf, q));
                }
            }
        }
        GridBoxStat::MedianIntegral => {
            let buf = &mut scratch.i64_buf;
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                collect_valid_i64(
                    col_idx,
                    row_ptr[i],
                    row_ptr[i + 1],
                    src,
                    src_mask,
                    all_valid,
                    buf,
                );
                let n = buf.len();
                let val = if n == 0 {
                    f64::NAN
                } else if n == 1 {
                    buf[0] as f64
                } else {
                    let target_pos = if n % 2 == 1 || disambiguate_max {
                        n / 2
                    } else {
                        n / 2 - 1
                    };
                    if n <= ORDER_SORT_CUTOFF {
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
        GridBoxStat::Mode => {
            let buf = &mut scratch.f64_buf;
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                buf.clear();
                for &j in &col_idx[s..e] {
                    let idx = j as usize;
                    let v = src[idx].to_f64();
                    if all_valid || is_valid_src(src_mask, idx, v) {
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
        GridBoxStat::ModeIntegral => {
            let buf = &mut scratch.i64_buf;
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                collect_valid_i64(
                    col_idx,
                    row_ptr[i],
                    row_ptr[i + 1],
                    src,
                    src_mask,
                    all_valid,
                    buf,
                );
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
        GridBoxStat::ModeBoolean => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let mut majority = 0_i64;
                let mut any = false;
                if all_valid {
                    any = s < e;
                    for &j in &col_idx[s..e] {
                        if src[j as usize].to_f64() >= 0.5 {
                            majority += 1;
                        } else {
                            majority -= 1;
                        }
                    }
                } else {
                    for &j in &col_idx[s..e] {
                        let idx = j as usize;
                        let v = src[idx].to_f64();
                        if is_valid_src(src_mask, idx, v) {
                            any = true;
                            if v >= 0.5 {
                                majority += 1;
                            } else {
                                majority -= 1;
                            }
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

#[inline]
fn collect_valid_f64<T: ZeroAllocFloat>(
    col_idx: &[u32],
    s: usize,
    e: usize,
    src: &[T],
    src_mask: Option<&[bool]>,
    all_valid: bool,
    buf: &mut Vec<f64>,
) {
    buf.clear();
    if all_valid {
        for &j in &col_idx[s..e] {
            buf.push(src[j as usize].to_f64());
        }
    } else {
        for &j in &col_idx[s..e] {
            let idx = j as usize;
            let v = src[idx].to_f64();
            if is_valid_src(src_mask, idx, v) {
                buf.push(v);
            }
        }
    }
}

#[inline]
fn collect_valid_i64<T: ZeroAllocFloat>(
    col_idx: &[u32],
    s: usize,
    e: usize,
    src: &[T],
    src_mask: Option<&[bool]>,
    all_valid: bool,
    buf: &mut Vec<i64>,
) {
    buf.clear();
    if all_valid {
        for &j in &col_idx[s..e] {
            buf.push(src[j as usize].to_f64().round() as i64);
        }
    } else {
        for &j in &col_idx[s..e] {
            let idx = j as usize;
            let v = src[idx].to_f64();
            if is_valid_src(src_mask, idx, v) {
                buf.push(v.round() as i64);
            }
        }
    }
}

#[inline]
fn eval_quantile_unweighted(buf: &mut [f64], q: f64) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return buf[0];
    }
    if q == 0.0 {
        return buf.iter().copied().fold(f64::INFINITY, f64::min);
    }
    if q == 1.0 {
        return buf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    let h = q * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let frac = h - (lo as f64);

    if n <= ORDER_SORT_CUTOFF {
        buf.sort_unstable_by(f64::total_cmp);
        if lo == hi {
            buf[lo]
        } else if frac == 0.5 {
            0.5 * (buf[lo] + buf[hi])
        } else {
            buf[lo] + frac * (buf[hi] - buf[lo])
        }
    } else {
        let (_, &mut v_lo, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
        if lo == hi {
            v_lo
        } else {
            let v_hi = right.iter().copied().fold(f64::INFINITY, f64::min);
            if frac == 0.5 {
                0.5 * (v_lo + v_hi)
            } else {
                v_lo + frac * (v_hi - v_lo)
            }
        }
    }
}

#[inline]
fn eval_quantile_weighted(vw_buf: &mut [(f64, f64)], q: f64) -> f64 {
    let n = vw_buf.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return vw_buf[0].0;
    }
    vw_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    // Merge identical values in-place so sub-cell refinement preserves exact weighted quantiles.
    let mut m = 1_usize;
    let mut total_w = vw_buf[0].1;
    for k in 1..n {
        let (v, w) = vw_buf[k];
        total_w += w;
        if v == vw_buf[m - 1].0 {
            vw_buf[m - 1].1 += w;
        } else {
            vw_buf[m] = (v, w);
            m += 1;
        }
    }
    if total_w <= 0.0 || !total_w.is_finite() {
        return f64::NAN;
    }
    if m == 1 {
        return vw_buf[0].0;
    }

    let c0 = (0.5 * vw_buf[0].1) / total_w;
    if q <= c0 {
        return vw_buf[0].0;
    }
    let mut acc_mid = 0.5 * vw_buf[0].1;
    for k in 1..m {
        let prev_c = acc_mid / total_w;
        acc_mid += 0.5 * (vw_buf[k - 1].1 + vw_buf[k].1);
        let curr_c = acc_mid / total_w;
        if q <= curr_c {
            let denom = curr_c - prev_c;
            let t = if denom > 0.0 {
                ((q - prev_c) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let v0 = vw_buf[k - 1].0;
            let v1 = vw_buf[k].0;
            return v0 + t * (v1 - v0);
        }
    }
    vw_buf[m - 1].0
}

/// Thread-local reusable buffer for order/mode/quantile statistics (`0` per-cell allocations).
struct StatScratch {
    f64_buf: Vec<f64>,
    i64_buf: Vec<i64>,
    vw_buf: Vec<(f64, f64)>,
}

impl StatScratch {
    #[inline]
    fn for_stat(stat: GridBoxStat, weighted_quantile: bool) -> Self {
        let need_f64 = matches!(stat, GridBoxStat::Median | GridBoxStat::Mode)
            || (stat == GridBoxStat::Quantile && !weighted_quantile);
        let need_i64 = matches!(
            stat,
            GridBoxStat::MedianIntegral | GridBoxStat::ModeIntegral
        );
        let need_vw = stat == GridBoxStat::Quantile && weighted_quantile;
        Self {
            f64_buf: if need_f64 {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
            i64_buf: if need_i64 {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
            vw_buf: if need_vw {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
        }
    }
}

// ============================================================================
// Bounded LRU Plan Cache (`GridBoxStatsPlanCache`)
// ============================================================================

#[derive(Debug)]
struct CachedGridBoxEntry {
    src_fp: Fingerprint,
    tgt_fp: Fingerprint,
    src_grid: ConservativeGrid,
    tgt_grid: ConservativeGrid,
    last_used: u64,
    plan: Arc<GridBoxStatsPlan>,
}

#[derive(Debug, Default)]
struct GridBoxCacheInner {
    clock: u64,
    entries: Vec<CachedGridBoxEntry>,
}

/// Thread-safe bounded-LRU cache for [`GridBoxStatsPlan`] (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct GridBoxStatsPlanCache {
    inner: Mutex<GridBoxCacheInner>,
}

impl GridBoxStatsPlanCache {
    /// Create an empty bounded LRU gridbox statistics plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached plans.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`GridBoxStatsPlan`] or build one reusing [`global_conservative_cache`].
    pub fn get_or_build(
        &self,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
    ) -> Result<Arc<GridBoxStatsPlan>> {
        let src_fp = src.fingerprint();
        let tgt_fp = tgt.fingerprint();

        if let Ok(mut guard) = self.inner.lock() {
            if let Some(pos) = guard.entries.iter().position(|e| {
                e.src_fp == src_fp
                    && e.tgt_fp == tgt_fp
                    && e.src_grid.exact_eq(src)
                    && e.tgt_grid.exact_eq(tgt)
            }) {
                guard.clock = guard.clock.wrapping_add(1);
                let tick = guard.clock;
                guard.entries[pos].last_used = tick;
                return Ok(Arc::clone(&guard.entries[pos].plan));
            }
        }

        let plan = Arc::new(GridBoxStatsPlan::build(src, tgt)?);
        let entry = CachedGridBoxEntry {
            src_fp,
            tgt_fp,
            src_grid: src.clone(),
            tgt_grid: tgt.clone(),
            last_used: 0,
            plan: Arc::clone(&plan),
        };

        if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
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
            let mut entry = entry;
            entry.last_used = tick;
            guard.entries.push(entry);
        }

        Ok(plan)
    }

    /// Evict all cached [`GridBoxStatsPlan`] entries.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.entries.clear();
        }
    }
}

static GLOBAL_GRIDBOX_STATS_CACHE: OnceLock<GridBoxStatsPlanCache> = OnceLock::new();

/// Access the process-wide bounded LRU [`GridBoxStatsPlanCache`].
pub fn global_gridbox_stats_cache() -> &'static GridBoxStatsPlanCache {
    GLOBAL_GRIDBOX_STATS_CACHE.get_or_init(GridBoxStatsPlanCache::new)
}

/// Clear all cached gridbox statistics plans (also invoked by [`crate::clear_caches`]).
pub fn clear_gridbox_stats_caches() {
    if let Some(cache) = GLOBAL_GRIDBOX_STATS_CACHE.get() {
        cache.clear();
    }
}

// ============================================================================
// High-Level Cached Entrypoints (Single & Batch)
// ============================================================================

/// High-level single-field `GridBoxStatistics` reduction with cached plan reuse.
pub fn apply_gridbox_stats_single<T: ZeroAllocFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
) -> Result<Vec<T>> {
    apply_gridbox_stats_single_with_mode(
        values,
        src,
        tgt,
        src_mask,
        stat,
        options,
        MissingValueMode::Renormalize,
    )
}

/// High-level single-field `GridBoxStatistics` reduction with explicit [`MissingValueMode`].
pub fn apply_gridbox_stats_single_with_mode<T: ZeroAllocFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_gridbox_stats_cache().get_or_build(src, tgt)?;
    plan.apply_single_with_mode(values, src_mask, stat, options, missing_mode)
}

/// High-level batched `GridBoxStatistics` reduction `(nfields, n_src) -> (nfields, n_tgt)`
/// (supports `nfields == 0`).
pub fn apply_gridbox_stats_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
) -> Result<Vec<T>> {
    apply_gridbox_stats_batch_with_mode(
        values,
        nfields,
        src,
        tgt,
        src_mask,
        stat,
        options,
        MissingValueMode::Renormalize,
    )
}

/// High-level batched `GridBoxStatistics` reduction with explicit [`MissingValueMode`]
/// (supports `nfields == 0`).
#[allow(clippy::too_many_arguments)]
pub fn apply_gridbox_stats_batch_with_mode<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_gridbox_stats_cache().get_or_build(src, tgt)?;
    plan.apply_batch_with_mode(values, nfields, src_mask, stat, options, missing_mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fullpos_core::{HealpixGridSpec, HealpixOrder};

    fn ll_grid(nlat: usize, nlon: usize) -> ConservativeGrid {
        let dlat = 180.0 / (nlat as f64);
        let dlon = 360.0 / (nlon as f64);
        let lats_rad: Vec<f64> = (0..nlat)
            .map(|r| (90.0 - (r as f64 + 0.5) * dlat).to_radians())
            .collect();
        let lons_rad: Vec<f64> = (0..nlon)
            .map(|c| ((c as f64 + 0.5) * dlon).to_radians())
            .collect();
        ConservativeGrid::RegularLatLon {
            lats_rad,
            lons_rad,
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        }
    }

    #[test]
    fn test_all_13_stats_and_quantile_ll_to_ll() {
        // 4x8 -> 2x4 exact 2x2 block reduction
        let src = ll_grid(4, 8);
        let tgt = ll_grid(2, 4);
        let mut vals = vec![10.0_f64; 32];
        // Target (0, 0) overlaps rows 0..2, cols 0..2 -> [1.0, 2.0; 2.0, 5.0]
        vals[0] = 1.0;
        vals[1] = 2.0;
        vals[8] = 2.0;
        vals[9] = 5.0;
        // Target (0, 1) overlaps rows 0..2, cols 2..4 -> [0.0, 0.0; 1.0, 1.0]
        vals[2] = 0.0;
        vals[3] = 0.0;
        vals[10] = 1.0;
        vals[11] = 1.0;

        let plan = GridBoxStatsPlan::build(&src, &tgt).unwrap();
        let opts = GridBoxStatsOptions::default();

        let mean = plan
            .apply_single(&vals, None, GridBoxStat::Mean, &opts)
            .unwrap();
        assert!((mean[0] - 2.5).abs() < 1e-12);
        assert!((mean[1] - 0.5).abs() < 1e-12);

        let wmean = plan
            .apply_single(&vals, None, GridBoxStat::WeightedMean, &opts)
            .unwrap();
        // Row 1 (22.5N) has larger cos(lat) than Row 0 (67.5N), so wmean > 2.5
        assert!(wmean[0] > 2.5 && wmean[0] < 5.0);
        assert!(wmean[1] > 0.5 && wmean[1] < 1.0);

        let sum = plan
            .apply_single(&vals, None, GridBoxStat::Sum, &opts)
            .unwrap();
        assert!((sum[0] - 10.0).abs() < 1e-12);
        assert!((sum[1] - 2.0).abs() < 1e-12);

        let min = plan
            .apply_single(&vals, None, GridBoxStat::Min, &opts)
            .unwrap();
        assert_eq!(min[0], 1.0);
        assert_eq!(min[1], 0.0);

        let max = plan
            .apply_single(&vals, None, GridBoxStat::Max, &opts)
            .unwrap();
        assert_eq!(max[0], 5.0);
        assert_eq!(max[1], 1.0);

        let cnt = plan
            .apply_single(&vals, None, GridBoxStat::Count, &opts)
            .unwrap();
        assert_eq!(cnt[0], 4.0);

        let var = plan
            .apply_single(&vals, None, GridBoxStat::Variance, &opts)
            .unwrap();
        let expected_var0 =
            ((1.0 - 2.5_f64).powi(2) + 2.0 * (2.0 - 2.5_f64).powi(2) + (5.0 - 2.5_f64).powi(2))
                / 3.0;
        assert!((var[0] - expected_var0).abs() < 1e-12);

        let std = plan
            .apply_single(&vals, None, GridBoxStat::StdDev, &opts)
            .unwrap();
        assert!((std[0] - expected_var0.sqrt()).abs() < 1e-12);

        let med = plan
            .apply_single(&vals, None, GridBoxStat::Median, &opts)
            .unwrap();
        assert!((med[0] - 2.0).abs() < 1e-12);
        assert!((med[1] - 0.5).abs() < 1e-12);

        let med_i = plan
            .apply_single(&vals, None, GridBoxStat::MedianIntegral, &opts)
            .unwrap();
        assert_eq!(med_i[0], 2.0);
        assert_eq!(med_i[1], 1.0);

        let mode = plan
            .apply_single(&vals, None, GridBoxStat::Mode, &opts)
            .unwrap();
        assert_eq!(mode[0], 2.0);
        assert_eq!(mode[1], 1.0);

        let mode_i = plan
            .apply_single(&vals, None, GridBoxStat::ModeIntegral, &opts)
            .unwrap();
        assert_eq!(mode_i[0], 2.0);
        assert_eq!(mode_i[1], 1.0);

        let mode_b = plan
            .apply_single(&vals, None, GridBoxStat::ModeBoolean, &opts)
            .unwrap();
        assert_eq!(mode_b[0], 1.0);
        assert_eq!(mode_b[1], 1.0);

        // Unweighted quantile vs weighted quantile
        let q_unw = plan
            .apply_single(
                &vals,
                None,
                GridBoxStat::Quantile,
                &GridBoxStatsOptions {
                    quantile: Some(0.5),
                    weighted_quantile: false,
                    disambiguate_max: true,
                },
            )
            .unwrap();
        assert!((q_unw[0] - med[0]).abs() < 1e-12);
        assert!((q_unw[1] - med[1]).abs() < 1e-12);

        let q_w = plan
            .apply_single(
                &vals,
                None,
                GridBoxStat::Quantile,
                &GridBoxStatsOptions {
                    quantile: Some(0.5),
                    weighted_quantile: true,
                    disambiguate_max: true,
                },
            )
            .unwrap();
        // Row 1 (values [0,0] -> [1,1]) has larger weight than Row 0 -> weighted median > 0.5
        assert!(q_w[1] > 0.5 && q_w[1] <= 1.0);
    }

    #[test]
    fn test_missing_modes_empty_batch_and_healpix() {
        let src = ConservativeGrid::Healpix(HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap());
        let tgt = ConservativeGrid::Healpix(HealpixGridSpec::new(2, HealpixOrder::Nested).unwrap());
        let plan = GridBoxStatsPlan::build(&src, &tgt).unwrap();
        let opts = GridBoxStatsOptions::default();

        // nfields == 0 empty batch
        let empty = plan
            .apply_batch(&Vec::<f32>::new(), 0, None, GridBoxStat::Max, &opts)
            .unwrap();
        assert!(empty.is_empty());
        let empty_wm = plan
            .apply_batch(
                &Vec::<f32>::new(),
                0,
                None,
                GridBoxStat::WeightedMean,
                &opts,
            )
            .unwrap();
        assert!(empty_wm.is_empty());

        let mut vals = vec![10.0_f32; src.npoints()];
        vals[0] = f32::NAN;
        vals[1] = 20.0;
        vals[2] = 30.0;
        vals[3] = 40.0;

        let out_any = plan
            .apply_single_with_mode(
                &vals,
                None,
                GridBoxStat::Max,
                &opts,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
        assert!(out_any[0].is_nan());
        assert_eq!(out_any[1], 10.0);

        let out_heaviest = plan
            .apply_single_with_mode(
                &vals,
                None,
                GridBoxStat::Max,
                &opts,
                MissingValueMode::MissingIfHeaviest,
            )
            .unwrap();
        // Equal 0.25 weights: index 0 is heaviest under strict `<` -> NaN
        assert!(out_heaviest[0].is_nan());

        let out_renorm = plan
            .apply_single_with_mode(
                &vals,
                None,
                GridBoxStat::Max,
                &opts,
                MissingValueMode::Renormalize,
            )
            .unwrap();
        assert_eq!(out_renorm[0], 40.0);
    }
}

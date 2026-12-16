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

use std::sync::{Arc, OnceLock};

use fullpos_core::{runtime_config, FullposError, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::conservative::{global_conservative_cache, ConservativeGrid, ConservativePlan};
use crate::nonlinear::MissingValueMode;
use crate::plan::{
    should_parallelize, slice_mask_for_field, validate_batch_and_mask, BoundedLruCache, Fingerprint,
};
use crate::stats_kernels::{
    eval_stats_range_with_mode, resolve_field_validity_for_stat, StatKind, StatScratch,
};
use crate::vector::ZeroAllocFloat;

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

    #[inline(always)]
    const fn to_stat_kind(self) -> StatKind {
        match self {
            Self::Mean => StatKind::Mean,
            Self::WeightedMean => StatKind::WeightedMean,
            Self::Sum => StatKind::Sum,
            Self::Min => StatKind::Min,
            Self::Max => StatKind::Max,
            Self::Count => StatKind::Count,
            Self::Variance => StatKind::Variance,
            Self::StdDev => StatKind::StdDev,
            Self::Median => StatKind::Median,
            Self::MedianIntegral => StatKind::MedianIntegral,
            Self::Mode => StatKind::Mode,
            Self::ModeIntegral => StatKind::ModeIntegral,
            Self::ModeBoolean => StatKind::ModeBoolean,
            Self::Quantile => StatKind::Quantile,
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

    /// Estimate the heap and struct memory footprint of this gridbox statistics plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::vec_bytes;
        let csr_bytes = self.csr.get().and_then(|r| r.as_ref().ok()).map_or(0, |c| {
            vec_bytes(&c.row_ptr) + vec_bytes(&c.col_idx) + vec_bytes(&c.weights)
        });
        core::mem::size_of::<Self>() + self.plan.estimated_bytes() + csr_bytes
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
            stat.to_stat_kind(),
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
        let (out_len, per_field_mask) = validate_batch_and_mask(
            "gridbox_stats",
            values.len(),
            n_src,
            n_tgt,
            nfields,
            src_mask,
            true,
        )?;
        if nfields == 0 {
            return Ok(Vec::new());
        }
        if stat == GridBoxStat::WeightedMean {
            return self
                .plan
                .apply_batch_with_mode(values, nfields, src_mask, missing_mode);
        }

        let (row_ptr, col_idx, weights) = self.csr_footprint()?;
        let mut out = T::vec_zeroed(out_len);
        if n_tgt == 0 {
            return Ok(out);
        }

        let stat_kind = stat.to_stat_kind();
        let n_threads = fullpos_core::active_rayon_threads();
        let field_work = n_tgt.max(col_idx.len());
        let total_work = field_work.saturating_mul(nfields);

        if nfields > 1 && should_parallelize(total_work) {
            let par_inner = nfields < n_threads && field_work >= PAR_WORK_THRESHOLD;
            if par_inner {
                out.par_chunks_exact_mut(n_tgt)
                    .zip(values.par_chunks_exact(n_src))
                    .enumerate()
                    .for_each(|(f, (out_f, src_f))| {
                        let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                        apply_field_into(
                            row_ptr,
                            col_idx,
                            weights,
                            n_tgt,
                            src_f,
                            mask_f,
                            out_f,
                            stat_kind,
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
                        || StatScratch::for_stat(stat_kind, options.weighted_quantile),
                        |scratch, (f, (out_f, src_f))| {
                            let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                            let (eff_mode, all_valid) = resolve_field_validity_for_stat(
                                src_f,
                                mask_f,
                                missing_mode,
                                stat_kind,
                            );
                            eval_stats_range_with_mode(
                                row_ptr,
                                col_idx,
                                weights,
                                false,
                                src_f,
                                mask_f,
                                out_f,
                                0,
                                stat_kind,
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
            let mut scratch = StatScratch::for_stat(stat_kind, options.weighted_quantile);
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(n_tgt)
                .zip(values.chunks_exact(n_src))
                .enumerate()
            {
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                let (eff_mode, all_valid) =
                    resolve_field_validity_for_stat(src_f, mask_f, missing_mode, stat_kind);
                eval_stats_range_with_mode(
                    row_ptr,
                    col_idx,
                    weights,
                    false,
                    src_f,
                    mask_f,
                    out_f,
                    0,
                    stat_kind,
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
                stat_kind,
                q,
                options,
                missing_mode,
                should_parallelize(field_work),
            );
        }

        Ok(out)
    }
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
    stat: StatKind,
    q: f64,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
    par_tiles: bool,
) {
    let (eff_mode, all_valid) = resolve_field_validity_for_stat(src, src_mask, missing_mode, stat);
    if par_tiles && n_tgt > 1 {
        let avg_deg = (col_idx.len() / n_tgt.max(1)).max(1);
        let min_tile = (256 / avg_deg).max(1);
        let max_tile = runtime_config::gridbox_target_tile_size();
        let tile = (n_tgt / (fullpos_core::active_rayon_threads() * 4).max(1))
            .clamp(min_tile.min(max_tile), max_tile);
        if n_tgt > tile {
            out.par_chunks_mut(tile).enumerate().for_each_init(
                || StatScratch::for_stat(stat, options.weighted_quantile),
                |scratch, (ti, chunk)| {
                    eval_stats_range_with_mode(
                        row_ptr,
                        col_idx,
                        weights,
                        false,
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
    eval_stats_range_with_mode(
        row_ptr,
        col_idx,
        weights,
        false,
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

// ============================================================================
// Bounded LRU Plan Cache (`GridBoxStatsPlanCache`)
// ============================================================================

#[derive(Debug)]
struct GridBoxCacheKey {
    src_fp: Fingerprint,
    tgt_fp: Fingerprint,
    src_grid: ConservativeGrid,
    tgt_grid: ConservativeGrid,
}

/// Thread-safe bounded-LRU cache for [`GridBoxStatsPlan`] (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct GridBoxStatsPlanCache {
    cache: BoundedLruCache<GridBoxCacheKey, GridBoxStatsPlan>,
}

impl GridBoxStatsPlanCache {
    /// Create an empty bounded LRU gridbox statistics plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached plans.
    pub fn len(&self) -> usize {
        self.cache.len()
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

        if let Some(hit) = self.cache.get_by(|k| {
            k.src_fp == src_fp
                && k.tgt_fp == tgt_fp
                && k.src_grid.exact_eq(src)
                && k.tgt_grid.exact_eq(tgt)
        }) {
            return Ok(hit);
        }

        let plan = Arc::new(GridBoxStatsPlan::build(src, tgt)?);
        let bytes = plan.estimated_bytes();
        let key = GridBoxCacheKey {
            src_fp,
            tgt_fp,
            src_grid: src.clone(),
            tgt_grid: tgt.clone(),
        };
        Ok(self
            .cache
            .insert_or_get_with_bytes(key, plan, bytes, |a, b| {
                a.src_fp == b.src_fp
                    && a.tgt_fp == b.tgt_fp
                    && a.src_grid.exact_eq(&b.src_grid)
                    && a.tgt_grid.exact_eq(&b.tgt_grid)
            }))
    }

    /// Evict all cached [`GridBoxStatsPlan`] entries.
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

static GLOBAL_GRIDBOX_STATS_CACHE: OnceLock<GridBoxStatsPlanCache> = OnceLock::new();

/// Access the process-wide bounded LRU [`GridBoxStatsPlanCache`].
pub fn global_gridbox_stats_cache() -> &'static GridBoxStatsPlanCache {
    GLOBAL_GRIDBOX_STATS_CACHE.get_or_init(GridBoxStatsPlanCache::new)
}

#[inline]
pub(crate) fn cached_gridbox_stats_bytes() -> usize {
    GLOBAL_GRIDBOX_STATS_CACHE
        .get()
        .map_or(0, GridBoxStatsPlanCache::total_bytes)
}

/// Clear all cached gridbox statistics plans (also invoked by [`crate::clear_caches`]).
pub fn clear_gridbox_stats_caches() {
    if let Some(cache) = GLOBAL_GRIDBOX_STATS_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_gridbox_stats_cache_limit() {
    if let Some(cache) = GLOBAL_GRIDBOX_STATS_CACHE.get() {
        cache.set_limits(
            runtime_config::horizontal_plan_cache_size(),
            runtime_config::horizontal_cache_max_bytes(),
        );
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

    #[test]
    fn gridbox_count_is_finite_integer_across_all_missing_modes() {
        let src_spec =
            ConservativeGrid::Healpix(HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap());
        let tgt_spec =
            ConservativeGrid::Healpix(HealpixGridSpec::new(2, HealpixOrder::Nested).unwrap());
        let plan = GridBoxStatsPlan::build(&src_spec, &tgt_spec).unwrap();
        let opts = GridBoxStatsOptions::default();

        let mut vals = vec![1.0_f64; src_spec.npoints()];
        vals[0] = f64::NAN;
        vals[1] = f64::NAN;

        for mode in [
            MissingValueMode::Renormalize,
            MissingValueMode::MissingIfAll,
            MissingValueMode::MissingIfAny,
            MissingValueMode::MissingIfHeaviest,
            MissingValueMode::Heaviest,
        ] {
            let out = plan
                .apply_single_with_mode(&vals, None, GridBoxStat::Count, &opts, mode)
                .unwrap();
            assert!(
                out.iter()
                    .all(|v| v.is_finite() && *v >= 0.0 && (*v - v.round()).abs() == 0.0),
                "Count produced non-integer/NaN under {mode:?}: {out:?}"
            );
            if mode != MissingValueMode::Heaviest {
                // Cell 0 has 4 source cells with 2 NaNs -> 2 valid cells
                assert_eq!(out[0], 2.0, "mode={mode:?} out={out:?}");
            } else {
                assert!(out[0] == 0.0 || out[0] == 1.0);
            }
        }
    }
}

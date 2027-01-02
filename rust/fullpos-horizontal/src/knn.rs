//! Authentic ECMWF `MIR 1.30.2` `KNearest` (`knn`), coastal Land-Sea Mask (`LSM`) distance
//! weighting, and `Restructure` (`ecmwf/mir#102`) horizontal interpolation engines.
//!
//! # Reference Fidelity (`ecmwf/mir` `v1.30.2`)
//! - **Neighbor pickers** (`src/mir/method/knn/pick/*`):
//!   - [`KnnPick::NClosest`], [`KnnPick::Distance`], [`KnnPick::DistanceAndNClosest`],
//!     [`KnnPick::DistanceOrNClosest`], [`KnnPick::NClosestOrNearest`],
//!     [`KnnPick::NearestLowestIndex`].
//! - **Distance weightings** (`src/mir/method/knn/distance/*`):
//!   - [`DistanceWeighting::NearestNeighbour`], [`DistanceWeighting::InverseDistance`] (`1 / d`),
//!     [`DistanceWeighting::InverseDistanceSquared`] (`1 / (1 + d^2_m)`),
//!     [`DistanceWeighting::Shepard`] (`1 / d^p`, `p = 2` matches `MIR` `reciprocal`),
//!     [`DistanceWeighting::Gaussian`] (`exp(-d^2_m / (2 σ^2))`),
//!     [`DistanceWeighting::Cressman`] (positive `((R^2 - d^2) / (R^2 + d^2))^p`),
//!     [`DistanceWeighting::ClimateFilter`] (raised cosine taper on `[R/2 - δ, R/2 + δ]`),
//!     [`DistanceWeighting::NoWeighting`] (`1 / n`),
//!     [`DistanceWeighting::PseudoLaplace`] (3D moment-balanced linear reproduction),
//!     [`DistanceWeighting::NearestLsm`], [`DistanceWeighting::NearestLsmLowestIndex`].
//! - **Coastal LSM adjustment** (`MethodWeighted::applyMasks` & `DistanceWeightingWithLSM`):
//!   - Multiplies opposite-mask weights by `adjustment` (default `0.2`; `0.0` for hard coastal
//!     separation with exact fallback to unadjusted weights if all candidates have opposite mask).
//! - **Missing-value treatments** (`src/mir/method/nonlinear/*`):
//!   - [`MissingValueMode::Renormalize`], [`MissingValueMode::MissingIfAll`],
//!     [`MissingValueMode::MissingIfAny`], [`MissingValueMode::MissingIfHeaviest`],
//!     [`MissingValueMode::Heaviest`].
//! - **`Restructure` (`ecmwf/mir#102`)**:
//!   - Builds a [`SphereKdTree`] on target points, maps each source point to its nearest target
//!     (`NearestLowestIndex`, optional `max_distance_m`), first source wins on collisions, and
//!     scatters into unhit targets initialized to `fill_value` (`NaN` by default).
//!
//! # Speed & Memory Optimizations (Pass 2)
//! - Zero-weight `NearestMap(Vec<u32>)` specialization (`4 B/tgt`) whenever every target row has
//!   at most one source point with unit weight (auto-enabled for `NearestLowestIndex`,
//!   `NearestNeighbour`, `NearestLsm`, `NearestLsmLowestIndex`, and `NClosest(1)`).
//! - Single-query `DistanceAndNClosest` (runs `k_nearest(q, k)` + radius filter instead of MIR's
//!   two-pass radius-then-k fallback, avoiding O(N) radius explosions).
//! - Parallel Rayon chunked assembly with `for_each_init` thread-local [`KdScratch`] and flat
//!   per-chunk CSR slabs (zero per-target heap allocations, compact `u32` column indices).
//! - Native `f32`/`f64` execution with fast unmasked all-finite inner loop and bounded LRU caches
//!   (`MAX_CACHED_PLANS = 8`) wired into [`crate::clear_caches`].

use core::f64::consts::FRAC_PI_2;
use std::sync::{Arc, OnceLock};

use fullpos_core::streaming::{par_chunks_mut, par_chunks_mut_with_scratch, par_map_collect};
use fullpos_core::{runtime_config, FullposError, FullposFloat, Result};
use rayon::slice::ParallelSliceMut;

use crate::digest::Digest256;
use crate::nonlinear::heaviest_weight_index;
#[cfg(test)]
use crate::plan::MAX_CACHED_PLANS;
use crate::plan::{
    should_parallelize, slice_mask_for_field, validate_batch_and_mask, BoundedLruCache,
};

pub use crate::nonlinear::MissingValueMode;
use crate::spatial::{
    approx_eq_d2, chord_m_to_unit_chord2_with_radius, latlon_to_unit_xyz,
    unit_chord2_to_chord_m_with_radius, KdScratch, SphereKdTree, EARTH_RADIUS_M,
};
use crate::weights::{eval_csr_row_missing, eval_csr_row_missing_is_stable, RENORM_WSUM_REL_EPS};

/// Default `MIR` `lsm-weight-adjustment` (`DefaultParametrisation`).
pub const DEFAULT_LSM_WEIGHT_ADJUSTMENT: f64 = 0.2;

/// Default `MIR` `climate-filter-delta` \[m\] (`ClimateFilter.cc`).
pub const DEFAULT_CLIMATE_FILTER_DELTA_M: f64 = 1_000.0;

/// Target chunk ceiling for Rayon parallel plan construction and execution.
const TARGET_TILE_SIZE: usize = 4_096;

/// Adaptive tile size for KD-tree plan assembly so coarse target grids (e.g. `ORCA025 -> 2.5°/5°`)
/// still saturate all cores while tiny unit tests remain zero-overhead sequential.
#[inline]
fn adaptive_build_tile(n_queries: usize, n_indexed: usize) -> Option<usize> {
    let work_per_q = (n_indexed.max(1).ilog2() as usize) + 16;
    if !should_parallelize(n_queries.saturating_mul(work_per_q)) {
        return None;
    }
    let n_threads = fullpos_core::active_rayon_threads().max(1);
    let tile = (n_queries / (n_threads * 4)).clamp(64, TARGET_TILE_SIZE);
    (n_queries > tile).then_some(tile)
}

/// Adaptive tile size for CSR field execution so high-degree coarsening grids (`n_tgt` small,
/// `nnz` large) saturate all cores without forcing single-threaded execution.
#[inline]
fn adaptive_csr_tile(n_tgt: usize, nnz: usize) -> Option<usize> {
    if !should_parallelize(n_tgt.saturating_add(nnz)) {
        return None;
    }
    let avg_deg = (nnz / n_tgt.max(1)).max(1);
    let min_tile = (256 / avg_deg).max(1);
    let n_threads = fullpos_core::active_rayon_threads().max(1);
    let tile = (n_tgt / (n_threads * 4)).clamp(min_tile, TARGET_TILE_SIZE);
    (n_tgt > tile).then_some(tile)
}

/// Adaptive tile size for simple per-target linear sweeps (`NearestMap`, `Restructure` fill).
#[inline]
fn adaptive_linear_tile(n_tgt: usize) -> Option<usize> {
    if !should_parallelize(n_tgt) {
        return None;
    }
    let n_threads = fullpos_core::active_rayon_threads().max(1);
    let tile = (n_tgt / (n_threads * 4)).clamp(512, TARGET_TILE_SIZE);
    (n_tgt > tile).then_some(tile)
}

#[inline]
fn eval_uniform_row_checked<T: FullposFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    row_cols: &[u32],
    missing_mode: MissingValueMode,
    nan: T,
) -> T {
    if row_cols.is_empty() {
        return nan;
    }
    if missing_mode == MissingValueMode::Heaviest {
        let c0 = row_cols[0] as usize;
        if src_mask.is_some_and(|m| !m[c0]) {
            return nan;
        }
        let v = src[c0];
        return if v.to_f64().is_finite() { v } else { nan };
    }
    let mut acc = 0.0_f64;
    let mut valid_cnt = 0_usize;
    let mut any_missing = false;
    let mut first_missing = false;
    for (offset, &c_u32) in row_cols.iter().enumerate() {
        let c = c_u32 as usize;
        let masked_out = src_mask.is_some_and(|m| !m[c]);
        let v = src[c].to_f64();
        if masked_out || !v.is_finite() {
            any_missing = true;
            if offset == 0 {
                first_missing = true;
            }
            if missing_mode == MissingValueMode::MissingIfAny
                || (missing_mode == MissingValueMode::MissingIfHeaviest && first_missing)
            {
                return nan;
            }
        } else {
            acc += v;
            valid_cnt += 1;
        }
    }
    let force_nan = match missing_mode {
        MissingValueMode::MissingIfAny => any_missing,
        MissingValueMode::MissingIfHeaviest => valid_cnt == 0 || first_missing,
        MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => valid_cnt == 0,
        MissingValueMode::Heaviest => unreachable!(),
    };
    if force_nan {
        nan
    } else {
        T::from_f64(acc / (valid_cnt as f64))
    }
}

#[cold]
#[inline(never)]
fn eval_uniform_row_missing_cold<T: FullposFloat>(
    src: &[T],
    row_cols: &[u32],
    missing_mode: MissingValueMode,
    nan: T,
) -> T {
    eval_uniform_row_checked(src, None, row_cols, missing_mode, nan)
}

// Uniform-weight row helper checking missing/non-finite entries under `MissingValueMode`.

/// Authentic ECMWF `MIR 1.30.2` KNN neighbor picker (`src/mir/method/knn/pick/*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KnnPick {
    /// Pick exact `k` closest source points (`NClosest`).
    NClosest(usize),
    /// Pick all source points within 3D chord distance `<= radius_m` \[m\] (`Distance`).
    Distance { radius_m: f64 },
    /// Pick all source points within `radius_m` \[m\], capped at the `k` closest (`DistanceAndNClosest`).
    DistanceAndNClosest { radius_m: f64, k: usize },
    /// Pick all source points within `radius_m` \[m\], or `k` closest if fewer lie inside (`DistanceOrNClosest`).
    DistanceOrNClosest { radius_m: f64, k: usize },
    /// Pick `k` closest points, expanding to all equidistant points within `1 m` tolerance when
    /// closest and farthest of the `k` (or 2 when `k == 1`) coincide (`NClosestOrNearest`).
    NClosestOrNearest(usize),
    /// Pick the single closest source point with exact lowest-index tie-breaking
    /// (`NearestNeighbourWithLowestIndex`).
    NearestLowestIndex,
    /// Reservoir-sample up to `k` points within `radius_m` \[m\] using MIR's index-seeded
    /// `std::minstd_rand` LCG (`sample`).
    Sample { radius_m: f64, k: usize },
    /// Reservoir-sample up to `k` points within `radius_m` \[m\], preserving search order
    /// (`sorted-sample`).
    SortedSample { radius_m: f64, k: usize },
}

/// Optional compatibility and weight-cleanup settings for [`KnnPlan`] construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnnOptions {
    /// Distance tie tolerance in meters (`None` uses `RuntimeConfig::knn_distance_tolerance_m`).
    pub distance_tolerance_m: Option<f64>,
    /// Enable MIR 2.0.0 distance-tolerance-grouped lowest-index tie-breaking (`true` default;
    /// `false` selects MIR 1.30.2 legacy tie ordering).
    pub stable_ties: bool,
    /// Weight pruning and single-weight `1.0` snapping tolerance (`None` uses
    /// `RuntimeConfig::weight_prune_epsilon`).
    pub weight_prune_epsilon: Option<f64>,
    /// Planet / sphere radius \[m\] used for distance cutoffs, metric weights, and tie tolerances
    /// (default [`EARTH_RADIUS_M`]).
    pub radius_m: f64,
}

impl Default for KnnOptions {
    fn default() -> Self {
        Self {
            distance_tolerance_m: None,
            stable_ties: true,
            weight_prune_epsilon: None,
            radius_m: EARTH_RADIUS_M,
        }
    }
}

impl KnnOptions {
    fn resolve(self) -> Result<(f64, bool, f64, f64)> {
        if !self.radius_m.is_finite() || self.radius_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "KnnOptions radius_m must be finite and > 0, got {}",
                self.radius_m
            )));
        }
        let tol_m = match self.distance_tolerance_m {
            Some(v) => {
                if !v.is_finite() || v < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "KnnOptions distance_tolerance_m must be finite and >= 0, got {v}"
                    )));
                }
                v
            }
            None => runtime_config::knn_distance_tolerance_m(),
        };
        let prune_eps = match self.weight_prune_epsilon {
            Some(v) => {
                if !v.is_finite() || v < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "KnnOptions weight_prune_epsilon must be finite and >= 0, got {v}"
                    )));
                }
                v
            }
            None => runtime_config::weight_prune_epsilon(),
        };
        Ok((tol_m, self.stable_ties, prune_eps, self.radius_m))
    }
}

impl KnnPick {
    fn validate(self) -> Result<()> {
        match self {
            Self::NClosest(k) | Self::NClosestOrNearest(k) => {
                if k == 0 {
                    return Err(FullposError::InvalidArgument(
                        "KnnPick k must be >= 1".to_string(),
                    ));
                }
            }
            Self::Distance { radius_m } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "KnnPick radius_m must be positive and finite, got {radius_m}"
                    )));
                }
            }
            Self::DistanceAndNClosest { radius_m, k }
            | Self::DistanceOrNClosest { radius_m, k }
            | Self::Sample { radius_m, k }
            | Self::SortedSample { radius_m, k } => {
                if k == 0 {
                    return Err(FullposError::InvalidArgument(
                        "KnnPick k must be >= 1".to_string(),
                    ));
                }
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "KnnPick radius_m must be positive and finite, got {radius_m}"
                    )));
                }
            }
            Self::NearestLowestIndex => {}
        }
        Ok(())
    }

    fn mix_digest(self, h: &mut Digest256) {
        match self {
            Self::NClosest(k) => {
                h.mix_u64(1);
                h.mix_u64(k as u64);
            }
            Self::Distance { radius_m } => {
                h.mix_u64(2);
                h.mix_u64(radius_m.to_bits());
            }
            Self::DistanceAndNClosest { radius_m, k } => {
                h.mix_u64(3);
                h.mix_u64(radius_m.to_bits());
                h.mix_u64(k as u64);
            }
            Self::DistanceOrNClosest { radius_m, k } => {
                h.mix_u64(4);
                h.mix_u64(radius_m.to_bits());
                h.mix_u64(k as u64);
            }
            Self::NClosestOrNearest(k) => {
                h.mix_u64(5);
                h.mix_u64(k as u64);
            }
            Self::NearestLowestIndex => {
                h.mix_u64(6);
            }
            Self::Sample { radius_m, k } => {
                h.mix_u64(7);
                h.mix_u64(radius_m.to_bits());
                h.mix_u64(k as u64);
            }
            Self::SortedSample { radius_m, k } => {
                h.mix_u64(8);
                h.mix_u64(radius_m.to_bits());
                h.mix_u64(k as u64);
            }
        }
    }

    fn exact_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::NClosest(a), Self::NClosest(b))
            | (Self::NClosestOrNearest(a), Self::NClosestOrNearest(b)) => a == b,
            (Self::Distance { radius_m: a }, Self::Distance { radius_m: b }) => {
                a.to_bits() == b.to_bits()
            }
            (
                Self::DistanceAndNClosest {
                    radius_m: ra,
                    k: ka,
                },
                Self::DistanceAndNClosest {
                    radius_m: rb,
                    k: kb,
                },
            )
            | (
                Self::DistanceOrNClosest {
                    radius_m: ra,
                    k: ka,
                },
                Self::DistanceOrNClosest {
                    radius_m: rb,
                    k: kb,
                },
            )
            | (
                Self::Sample {
                    radius_m: ra,
                    k: ka,
                },
                Self::Sample {
                    radius_m: rb,
                    k: kb,
                },
            )
            | (
                Self::SortedSample {
                    radius_m: ra,
                    k: ka,
                },
                Self::SortedSample {
                    radius_m: rb,
                    k: kb,
                },
            ) => ra.to_bits() == rb.to_bits() && ka == kb,
            (Self::NearestLowestIndex, Self::NearestLowestIndex) => true,
            _ => false,
        }
    }
}

/// Authentic ECMWF `MIR 1.30.2` KNN distance weighting scheme (`src/mir/method/knn/distance/*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceWeighting {
    /// Unit weight on the closest picked neighbor (`nearest-neighbour`).
    NearestNeighbour,
    /// Classic inverse distance weighting `1 / d` with exact-match shortcut (`inverse-distance-weighting`).
    InverseDistance,
    /// `MIR` `inverse-distance-weighting-squared`: `1 / (1 + d_m^2)` on sphere `EARTH_RADIUS_M`.
    InverseDistanceSquared,
    /// Generalized Shepard weighting `1 / d^power` (`power = 2.0` matches `MIR` `reciprocal`).
    Shepard { power: f64 },
    /// Gaussian kernel `exp(-d_m^2 / (2 * sigma_m^2))` (`gaussian`).
    Gaussian { sigma_m: f64 },
    /// Canonical positive Cressman (1959) weighting `((R^2 - d_m^2) / (R^2 + d_m^2))^power` for `d_m < R`,
    /// `0` outside (`cressman`). When `fallback_nearest` is `true` (MIR 2.0.0), points with no
    /// neighbours inside `radius_m` fall back to the nearest neighbour with weight `1.0` instead
    /// of leaving the target row empty (`NaN`, MIR 1.30.2).
    Cressman {
        radius_m: f64,
        power: f64,
        fallback_nearest: bool,
    },
    /// `MIR` raised-cosine `climate-filter` tapering from `1` (`r < R/2 - delta`) to `0` (`r > R/2 + delta`).
    ClimateFilter { radius_m: f64, delta_m: f64 },
    /// Uniform average `1 / n` over all picked neighbors (`no-distance-weighting` / `no`).
    NoWeighting,
    /// `MIR` 3D moment-balanced `pseudo-laplace` linear-reproducing weights (falls back to nearest on singularity).
    PseudoLaplace,
    /// `MIR` `nearest-lsm`: first picked neighbor matching target LSM, else closest neighbor.
    NearestLsm,
    /// `MIR` `nearest-lsm-with-lowest-index`: closest matching-LSM neighbor with lowest-index tie-breaker,
    /// else closest neighbor with lowest-index tie-breaker.
    NearestLsmLowestIndex,
}

impl DistanceWeighting {
    /// Construct canonical `Cressman` weighting with default `power = 1.0` and `fallback_nearest = true`.
    #[inline]
    pub const fn cressman(radius_m: f64) -> Self {
        Self::Cressman {
            radius_m,
            power: 1.0,
            fallback_nearest: true,
        }
    }

    /// Construct legacy `Cressman` weighting (`fallback_nearest = false`, MIR 1.30.2 empty row).
    #[inline]
    pub const fn cressman_strict(radius_m: f64) -> Self {
        Self::Cressman {
            radius_m,
            power: 1.0,
            fallback_nearest: false,
        }
    }

    /// Construct `MIR` `ClimateFilter` weighting with default `delta_m = 1000.0` \[m\].
    #[inline]
    pub const fn climate_filter(radius_m: f64) -> Self {
        Self::ClimateFilter {
            radius_m,
            delta_m: DEFAULT_CLIMATE_FILTER_DELTA_M,
        }
    }

    fn validate(self, has_lsm: bool) -> Result<()> {
        match self {
            Self::Shepard { power } => {
                if !power.is_finite() || power < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "Shepard power must be finite and >= 0, got {power}"
                    )));
                }
            }
            Self::Gaussian { sigma_m } => {
                if !sigma_m.is_finite() || sigma_m <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "Gaussian sigma_m must be finite and > 0, got {sigma_m}"
                    )));
                }
            }
            Self::Cressman {
                radius_m, power, ..
            } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "Cressman radius_m must be finite and > 0, got {radius_m}"
                    )));
                }
                if !power.is_finite() || power < 1.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "Cressman power must be finite and >= 1.0, got {power}"
                    )));
                }
            }
            Self::ClimateFilter { radius_m, delta_m } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "ClimateFilter radius_m must be finite and > 0, got {radius_m}"
                    )));
                }
                if !delta_m.is_finite() || delta_m <= 0.0 || delta_m > radius_m {
                    return Err(FullposError::InvalidArgument(format!(
                        "ClimateFilter requires 0 < delta_m <= radius_m, got delta_m={delta_m}, radius_m={radius_m}"
                    )));
                }
            }
            Self::NearestLsm | Self::NearestLsmLowestIndex => {
                if !has_lsm {
                    return Err(FullposError::InvalidArgument(
                        "NearestLsm / NearestLsmLowestIndex requires LsmWeightConfig with src_lsm and tgt_lsm"
                            .to_string(),
                    ));
                }
            }
            Self::NearestNeighbour
            | Self::InverseDistance
            | Self::InverseDistanceSquared
            | Self::NoWeighting
            | Self::PseudoLaplace => {}
        }
        Ok(())
    }

    #[inline]
    const fn is_direct_lsm_selector(self) -> bool {
        matches!(self, Self::NearestLsm | Self::NearestLsmLowestIndex)
    }

    fn mix_digest(self, h: &mut Digest256) {
        match self {
            Self::NearestNeighbour => h.mix_u64(1),
            Self::InverseDistance => h.mix_u64(2),
            Self::InverseDistanceSquared => h.mix_u64(3),
            Self::Shepard { power } => {
                h.mix_u64(4);
                h.mix_u64(power.to_bits());
            }
            Self::Gaussian { sigma_m } => {
                h.mix_u64(5);
                h.mix_u64(sigma_m.to_bits());
            }
            Self::Cressman {
                radius_m,
                power,
                fallback_nearest,
            } => {
                h.mix_u64(6);
                h.mix_u64(radius_m.to_bits());
                h.mix_u64(power.to_bits());
                h.mix_u64(u64::from(fallback_nearest));
            }
            Self::ClimateFilter { radius_m, delta_m } => {
                h.mix_u64(7);
                h.mix_u64(radius_m.to_bits());
                h.mix_u64(delta_m.to_bits());
            }
            Self::NoWeighting => h.mix_u64(8),
            Self::PseudoLaplace => h.mix_u64(9),
            Self::NearestLsm => h.mix_u64(10),
            Self::NearestLsmLowestIndex => h.mix_u64(11),
        }
    }

    fn exact_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::NearestNeighbour, Self::NearestNeighbour)
            | (Self::InverseDistance, Self::InverseDistance)
            | (Self::InverseDistanceSquared, Self::InverseDistanceSquared)
            | (Self::NoWeighting, Self::NoWeighting)
            | (Self::PseudoLaplace, Self::PseudoLaplace)
            | (Self::NearestLsm, Self::NearestLsm)
            | (Self::NearestLsmLowestIndex, Self::NearestLsmLowestIndex) => true,
            (Self::Shepard { power: a }, Self::Shepard { power: b }) => a.to_bits() == b.to_bits(),
            (Self::Gaussian { sigma_m: a }, Self::Gaussian { sigma_m: b }) => {
                a.to_bits() == b.to_bits()
            }
            (
                Self::Cressman {
                    radius_m: ra,
                    power: pa,
                    fallback_nearest: fa,
                },
                Self::Cressman {
                    radius_m: rb,
                    power: pb,
                    fallback_nearest: fb,
                },
            ) => ra.to_bits() == rb.to_bits() && pa.to_bits() == pb.to_bits() && fa == fb,
            (
                Self::ClimateFilter {
                    radius_m: ra,
                    delta_m: da,
                },
                Self::ClimateFilter {
                    radius_m: rb,
                    delta_m: db,
                },
            ) => ra.to_bits() == rb.to_bits() && da.to_bits() == db.to_bits(),
            _ => false,
        }
    }
}

/// Coastal Land-Sea Mask configuration for `MIR` `DistanceWeightingWithLSM` / `applyMasks`.
#[derive(Debug, Clone, PartialEq)]
pub struct LsmWeightConfig {
    /// Boolean source land-sea mask (`len == n_src`; `true` = land, `false` = sea).
    pub src_lsm: Vec<bool>,
    /// Boolean target land-sea mask (`len == n_tgt`; `true` = land, `false` = sea).
    pub tgt_lsm: Vec<bool>,
    /// Multiplicative weight penalty applied to opposite-mask source neighbors (`>= 0.0`).
    /// `MIR` default is `0.2`; `0.0` enforces strict mask agreement with fallback to unadjusted
    /// weights when all picked candidates have the opposite mask.
    pub adjustment: f64,
}

impl LsmWeightConfig {
    /// Create a coastal LSM configuration with the authentic `MIR` default adjustment (`0.2`).
    pub fn new(src_lsm: Vec<bool>, tgt_lsm: Vec<bool>) -> Self {
        Self {
            src_lsm,
            tgt_lsm,
            adjustment: DEFAULT_LSM_WEIGHT_ADJUSTMENT,
        }
    }

    fn validate(&self, n_src: usize, n_tgt: usize) -> Result<()> {
        if self.src_lsm.len() != n_src {
            return Err(FullposError::dim_mismatch(
                format!("{n_src} src_lsm entries"),
                format!("{} entries", self.src_lsm.len()),
            ));
        }
        if self.tgt_lsm.len() != n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("{n_tgt} tgt_lsm entries"),
                format!("{} entries", self.tgt_lsm.len()),
            ));
        }
        if !self.adjustment.is_finite() || self.adjustment < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "LsmWeightConfig adjustment must be finite and >= 0, got {}",
                self.adjustment
            )));
        }
        Ok(())
    }

    fn mix_digest(&self, h: &mut Digest256) {
        h.mix_u64(self.adjustment.to_bits());
        h.mix_bools(&self.src_lsm);
        h.mix_bools(&self.tgt_lsm);
    }
}

#[derive(Debug, Clone)]
pub(crate) enum KnnKernel {
    /// Zero-weight direct gather map (`4 B/tgt`, `u32::MAX` sentinel = unhit -> `NaN`).
    NearestMap { map: Vec<u32>, has_unmapped: bool },
    /// Zero-weight uniform-average CSR (`4 B/tgt + 4 B/nnz`, 3x smaller than weighted CSR)
    /// used automatically for unmasked `NoWeighting` / `Shepard { power: 0.0 }`.
    UniformCsr {
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
    },
    /// Compact `u32`-indexed weighted CSR matrix (`4 B/tgt + 12 B/nnz`).
    SparseCsr {
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
        weights: Vec<f64>,
    },
}

/// Reusable ECMWF `MIR 1.30.2` K-Nearest-Neighbours horizontal interpolation plan.
#[derive(Debug, Clone)]
pub struct KnnPlan {
    /// Number of source grid points.
    pub n_src: usize,
    /// Number of target grid points.
    pub n_tgt: usize,
    pub(crate) kernel: KnnKernel,
}

impl KnnPlan {
    /// Estimate the heap and struct memory footprint of this KNN plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::vec_bytes;
        let kernel_bytes = match &self.kernel {
            KnnKernel::NearestMap { map, .. } => vec_bytes(map),
            KnnKernel::UniformCsr { row_ptr, col_idx } => vec_bytes(row_ptr) + vec_bytes(col_idx),
            KnnKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => vec_bytes(row_ptr) + vec_bytes(col_idx) + vec_bytes(weights),
        };
        core::mem::size_of::<Self>() + kernel_bytes
    }
}

/// Reusable per-thread scratch workspace for parallel `KnnPlan` assembly (zero per-point allocs).
struct KnnBuildScratch {
    kd: KdScratch,
    closest: Vec<(u32, f64)>,
    row_entries: Vec<(u32, f64)>,
    pl_deltas: Vec<[f64; 3]>,
    sample_buf: Vec<(u32, f64)>,
}

impl KnnBuildScratch {
    fn new() -> Self {
        Self {
            kd: KdScratch::new(),
            closest: Vec::with_capacity(16),
            row_entries: Vec::with_capacity(16),
            pl_deltas: Vec::with_capacity(16),
            sample_buf: Vec::new(),
        }
    }
}

/// Reservoir-sample up to `n` neighbours using MIR 2.0.0's `std::minstd_rand` LCG
/// (`a = 48271`, `m = 2147483647`), seeded from the lowest neighbour index.
#[inline(never)]
fn sample_neighbours(v: &mut Vec<(u32, f64)>, n: usize) {
    if v.len() <= n {
        return;
    }
    v.sort_unstable_by_key(|&(idx, _)| idx);
    let mut state = (v[0].0 as u64) % 2_147_483_647;
    if state == 0 {
        state = 1;
    }
    for i in n..v.len() {
        state = (state * 48_271) % 2_147_483_647;
        let r = (state as usize) % (i + 1);
        if r < n {
            v[r] = v[i];
        }
    }
    v.truncate(n);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pick_n_closest_or_nearest(
    tree: &SphereKdTree,
    q: [f64; 3],
    k: usize,
    tol_m: f64,
    stable_ties: bool,
    planet_radius_m: f64,
    scratch: &mut KdScratch,
    out: &mut Vec<(u32, f64)>,
) {
    if stable_ties {
        tree.k_nearest_stable_with_radius(q, k, tol_m, planet_radius_m, scratch, out);
        return;
    }
    let n_query = if k == 1 { 2 } else { k };
    tree.k_nearest(q, n_query, scratch, out);
    if out.len() >= 2 {
        let last = out.len() - 1;
        let d0_sq = out[0].1.max(0.0);
        let d1_sq = out[last].1.max(0.0);
        let tol_u = tol_m / planet_radius_m;
        let tol_eff = tol_u + 1.0e-11 * (1.0 + tol_u);
        let tol2 = tol_eff * tol_eff;
        let delta = (d1_sq - d0_sq) - tol2;
        let maybe_tie = (tol_m >= 0.0 && (delta <= 0.0 || delta * delta <= 4.0 * tol2 * d0_sq))
            || approx_eq_d2(out[0].1, out[last].1);
        if maybe_tie {
            let d_near_m = unit_chord2_to_chord_m_with_radius(out[0].1, planet_radius_m);
            let d_far_m = unit_chord2_to_chord_m_with_radius(out[last].1, planet_radius_m);
            if (d_far_m - d_near_m).abs() <= tol_m || approx_eq_d2(out[0].1, out[last].1) {
                let radius_m = d_near_m + tol_m;
                let rad_c2 =
                    chord_m_to_unit_chord2_with_radius(radius_m, planet_radius_m).max(out[last].1);
                tree.within_chord2(q, rad_c2, scratch, out);
                return;
            }
        }
    }
    if k == 1 && out.len() > 1 {
        out.truncate(1);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pick_sample_neighbours(
    tree: &SphereKdTree,
    q: [f64; 3],
    radius_m: f64,
    k: usize,
    tol_m: f64,
    stable_ties: bool,
    planet_radius_m: f64,
    preserve_order: bool,
    scratch: &mut KdScratch,
    sample_buf: &mut Vec<(u32, f64)>,
    out: &mut Vec<(u32, f64)>,
) {
    if stable_ties {
        tree.within_radius_stable_with_radius(q, radius_m, tol_m, planet_radius_m, scratch, out);
    } else {
        tree.within_chord2(
            q,
            chord_m_to_unit_chord2_with_radius(radius_m, planet_radius_m),
            scratch,
            out,
        );
    }
    if preserve_order {
        if out.len() > k {
            sample_buf.clear();
            sample_buf.extend_from_slice(out);
            sample_neighbours(sample_buf, k);
            sample_buf.sort_unstable_by_key(|&(idx, _)| idx);
            out.retain(|&(idx, _)| {
                sample_buf
                    .binary_search_by_key(&idx, |&(s_idx, _)| s_idx)
                    .is_ok()
            });
        }
    } else {
        sample_neighbours(out, k);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pick_neighbours(
    tree: &SphereKdTree,
    q: [f64; 3],
    pick: KnnPick,
    tol_m: f64,
    stable_ties: bool,
    planet_radius_m: f64,
    scratch: &mut KdScratch,
    sample_buf: &mut Vec<(u32, f64)>,
    out: &mut Vec<(u32, f64)>,
) {
    match pick {
        KnnPick::NClosest(k) => {
            if stable_ties {
                if k == 1 {
                    out.clear();
                    if let Some(h) = if tol_m > 0.0 {
                        tree.nearest_stable_with_radius(q, tol_m, planet_radius_m, scratch)
                    } else {
                        tree.nearest(q, scratch)
                    } {
                        out.push(h);
                    }
                } else {
                    tree.k_nearest_stable_with_radius(q, k, tol_m, planet_radius_m, scratch, out);
                    out.truncate(k);
                }
            } else {
                tree.k_nearest(q, k, scratch, out);
            }
        }
        KnnPick::Distance { radius_m } => {
            if stable_ties {
                tree.within_radius_stable_with_radius(
                    q,
                    radius_m,
                    tol_m,
                    planet_radius_m,
                    scratch,
                    out,
                );
            } else {
                let max_c2 = chord_m_to_unit_chord2_with_radius(radius_m, planet_radius_m);
                tree.within_chord2(q, max_c2, scratch, out);
            }
        }
        KnnPick::DistanceAndNClosest { radius_m, k } => {
            let base_r2 = chord_m_to_unit_chord2_with_radius(radius_m, planet_radius_m);
            if stable_ties {
                tree.k_nearest_stable_with_radius(q, k, tol_m, planet_radius_m, scratch, out);
                out.retain(|&(_, d2)| {
                    if tol_m == 0.0 {
                        d2 <= base_r2 || approx_eq_d2(d2, base_r2)
                    } else {
                        unit_chord2_to_chord_m_with_radius(d2, planet_radius_m) - radius_m <= tol_m
                    }
                });
                out.truncate(k);
            } else {
                // Single O(log N) query mathematically identical to MIR's two-pass radius-then-k:
                // any point in both `within(R)` and `k_nearest(k)` is in `k_nearest(k)` with `d2 <= R^2`.
                tree.k_nearest(q, k, scratch, out);
                out.retain(|&(_, d2)| d2 <= base_r2);
            }
        }
        KnnPick::DistanceOrNClosest { radius_m, k } => {
            if stable_ties {
                tree.within_radius_stable_with_radius(
                    q,
                    radius_m,
                    tol_m,
                    planet_radius_m,
                    scratch,
                    out,
                );
                if out.len() < k {
                    tree.k_nearest_stable_with_radius(q, k, tol_m, planet_radius_m, scratch, out);
                    out.truncate(k);
                }
            } else {
                let max_c2 = chord_m_to_unit_chord2_with_radius(radius_m, planet_radius_m);
                tree.within_chord2(q, max_c2, scratch, out);
                if out.len() < k {
                    tree.k_nearest(q, k, scratch, out);
                }
            }
        }
        KnnPick::NClosestOrNearest(k) => {
            pick_n_closest_or_nearest(
                tree,
                q,
                k,
                tol_m,
                stable_ties,
                planet_radius_m,
                scratch,
                out,
            );
        }
        KnnPick::NearestLowestIndex => {
            out.clear();
            let hit = if stable_ties && tol_m > 0.0 {
                tree.nearest_stable_with_radius(q, tol_m, planet_radius_m, scratch)
            } else {
                tree.nearest(q, scratch)
            };
            if let Some(h) = hit {
                out.push(h);
            }
        }
        KnnPick::Sample { radius_m, k } => {
            pick_sample_neighbours(
                tree,
                q,
                radius_m,
                k,
                tol_m,
                stable_ties,
                planet_radius_m,
                false,
                scratch,
                sample_buf,
                out,
            );
        }
        KnnPick::SortedSample { radius_m, k } => {
            pick_sample_neighbours(
                tree,
                q,
                radius_m,
                k,
                tol_m,
                stable_ties,
                planet_radius_m,
                true,
                scratch,
                sample_buf,
                out,
            );
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_row_weights(
    tree: &SphereKdTree,
    q: [f64; 3],
    tgt_idx: usize,
    weighting: DistanceWeighting,
    lsm: Option<&LsmWeightConfig>,
    tol_m: f64,
    stable_ties: bool,
    prune_eps: f64,
    planet_radius_m: f64,
    closest: &[(u32, f64)],
    pl_deltas: &mut Vec<[f64; 3]>,
    out: &mut Vec<(u32, f64)>,
) {
    out.clear();
    if closest.is_empty() {
        return;
    }
    let planet_r2 = planet_radius_m * planet_radius_m;

    match (weighting, lsm) {
        (DistanceWeighting::NearestNeighbour, _) => {
            out.push((closest[0].0, 1.0));
        }
        (DistanceWeighting::InverseDistance, _) => {
            let mut sum = 0.0_f64;
            for &(idx, d2) in closest {
                if approx_eq_d2(d2, 0.0) {
                    out.clear();
                    out.push((idx, 1.0));
                    return;
                }
                let w = 1.0 / d2.sqrt();
                out.push((idx, w));
                sum += w;
            }
            let inv = 1.0 / sum;
            for (_, w) in out.iter_mut() {
                *w *= inv;
            }
        }
        (DistanceWeighting::InverseDistanceSquared, _) => {
            // Exact MIR `InverseDistanceWeightingSquared.cc`: `w = 1 / (1 + d_m^2)`
            let mut sum = 0.0_f64;
            for &(idx, d2_unit) in closest {
                let d2_m2 = planet_r2 * d2_unit;
                let w = 1.0 / (1.0 + d2_m2);
                out.push((idx, w));
                sum += w;
            }
            let inv = 1.0 / sum;
            for (_, w) in out.iter_mut() {
                *w *= inv;
            }
        }
        (DistanceWeighting::Shepard { power }, _) => {
            if power == 0.0 {
                let w = 1.0 / (closest.len() as f64);
                for &(idx, _) in closest {
                    out.push((idx, w));
                }
            } else {
                let half_p = 0.5 * power;
                let mut sum = 0.0_f64;
                for &(idx, d2) in closest {
                    if approx_eq_d2(d2, 0.0) {
                        out.clear();
                        out.push((idx, 1.0));
                        return;
                    }
                    let w = if power == 2.0 {
                        1.0 / d2
                    } else if power == 1.0 {
                        1.0 / d2.sqrt()
                    } else {
                        1.0 / d2.powf(half_p)
                    };
                    out.push((idx, w));
                    sum += w;
                }
                let inv = if sum.is_finite() && sum > 0.0 {
                    1.0 / sum
                } else {
                    // Extreme power overflow/underflow fallback: exact scale-invariant `(d_min / d)^p`
                    let d2_min = closest
                        .iter()
                        .map(|&(_, d2)| d2)
                        .fold(f64::INFINITY, f64::min);
                    out.clear();
                    let mut s2 = 0.0_f64;
                    for &(idx, d2) in closest {
                        let ratio = (d2_min / d2).clamp(0.0, 1.0);
                        let w = if power == 2.0 {
                            ratio
                        } else if power == 1.0 {
                            ratio.sqrt()
                        } else {
                            ratio.powf(half_p)
                        };
                        out.push((idx, w));
                        s2 += w;
                    }
                    1.0 / s2
                };
                for (_, w) in out.iter_mut() {
                    *w *= inv;
                }
            }
        }
        (DistanceWeighting::Gaussian { sigma_m }, _) => {
            let exp_factor = -1.0 / (2.0 * sigma_m * sigma_m);
            let mut sum = 0.0_f64;
            for &(idx, d2_unit) in closest {
                let d2_m2 = planet_r2 * d2_unit;
                let w = (d2_m2 * exp_factor).exp();
                out.push((idx, w));
                sum += w;
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for (_, w) in out.iter_mut() {
                    *w *= inv;
                }
            } else {
                // Extreme underflow fallback (`d_m >> 40 * sigma_m`): exact log-sum-exp shift
                let d2_min = closest
                    .iter()
                    .map(|&(_, d2)| d2)
                    .fold(f64::INFINITY, f64::min);
                out.clear();
                let mut s2 = 0.0_f64;
                for &(idx, d2_unit) in closest {
                    let dd_m2 = planet_r2 * (d2_unit - d2_min).max(0.0);
                    let w = (dd_m2 * exp_factor).exp();
                    out.push((idx, w));
                    s2 += w;
                }
                let inv = 1.0 / s2;
                for (_, w) in out.iter_mut() {
                    *w *= inv;
                }
            }
        }
        (
            DistanceWeighting::Cressman {
                radius_m,
                power,
                fallback_nearest,
            },
            _,
        ) => {
            let r2 = radius_m * radius_m;
            let mut sum = 0.0_f64;
            for &(idx, d2_unit) in closest {
                let d2_m2 = planet_r2 * d2_unit;
                if d2_m2 < r2 {
                    let ratio = (r2 - d2_m2) / (r2 + d2_m2);
                    let w = if power == 1.0 {
                        ratio
                    } else if power == 2.0 {
                        ratio * ratio
                    } else {
                        ratio.powf(power)
                    };
                    if w > 0.0 {
                        out.push((idx, w));
                        sum += w;
                    }
                }
            }
            if sum > 0.0 {
                if out.len() == 1 {
                    out[0].1 = 1.0;
                } else {
                    let inv = 1.0 / sum;
                    for (_, w) in out.iter_mut() {
                        *w *= inv;
                    }
                }
            } else {
                out.clear();
                if fallback_nearest {
                    out.push((closest[0].0, 1.0));
                }
            }
        }
        (DistanceWeighting::ClimateFilter { radius_m, delta_m }, _) => {
            let half_delta = 0.5 * radius_m;
            let lo_edge = half_delta - delta_m;
            let hi_edge = half_delta + delta_m;
            let inv_delta = FRAC_PI_2 / delta_m;
            let mut sum = 0.0_f64;
            for &(idx, d2_unit) in closest {
                let r = planet_radius_m * d2_unit.max(0.0).sqrt();
                let h = if r < lo_edge {
                    1.0
                } else if hi_edge < r {
                    0.0
                } else {
                    0.5 + 0.5 * ((r - lo_edge) * inv_delta).cos()
                };
                if h > 0.0 {
                    out.push((idx, h));
                    sum += h;
                }
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for (_, w) in out.iter_mut() {
                    *w *= inv;
                }
            } else {
                out.clear();
            }
        }
        (DistanceWeighting::NoWeighting, _) => {
            let w = 1.0 / (closest.len() as f64);
            for &(idx, _) in closest {
                out.push((idx, w));
            }
        }
        (DistanceWeighting::PseudoLaplace, _) => {
            compute_pseudo_laplace_weights(tree, q, closest, pl_deltas, out);
        }
        (DistanceWeighting::NearestLsm, lsm_opt) => {
            let Some(lsm_cfg) = lsm_opt else {
                unreachable!("NearestLsm requires validated LsmWeightConfig");
            };
            let om = lsm_cfg.tgt_lsm[tgt_idx];
            let mut chosen = closest[0].0;
            for &(idx, _) in closest {
                if lsm_cfg.src_lsm[idx as usize] == om {
                    chosen = idx;
                    break;
                }
            }
            out.push((chosen, 1.0));
            return;
        }
        (DistanceWeighting::NearestLsmLowestIndex, lsm_opt) => {
            let Some(lsm_cfg) = lsm_opt else {
                unreachable!("NearestLsmLowestIndex requires validated LsmWeightConfig");
            };
            let om = lsm_cfg.tgt_lsm[tgt_idx];
            let has_same = closest
                .iter()
                .any(|&(idx, _)| lsm_cfg.src_lsm[idx as usize] == om);
            let mut min_d2 = f64::INFINITY;
            for &(idx, d2) in closest {
                if !has_same || lsm_cfg.src_lsm[idx as usize] == om {
                    min_d2 = min_d2.min(d2);
                }
            }
            let use_tol = stable_ties && tol_m > 0.0;
            let min_m = if use_tol {
                unit_chord2_to_chord_m_with_radius(min_d2, planet_radius_m)
            } else {
                0.0
            };
            let mut best_idx = u32::MAX;
            for &(idx, d2) in closest {
                if has_same && lsm_cfg.src_lsm[idx as usize] != om {
                    continue;
                }
                let tied = if use_tol {
                    d2 == min_d2
                        || unit_chord2_to_chord_m_with_radius(d2, planet_radius_m) - min_m <= tol_m
                } else {
                    approx_eq_d2(d2, min_d2)
                };
                if tied && idx < best_idx {
                    best_idx = idx;
                }
            }
            out.push((best_idx, 1.0));
            return;
        }
    }

    // Apply coastal LSM weight adjustment (`MethodWeighted::applyMasks`) if configured
    // (skip for direct LSM selectors, matching `MIR` `knn/NearestLSM.cc`, and skip no-op `1.0`).
    if let Some(lsm_cfg) = lsm {
        if !weighting.is_direct_lsm_selector() && !out.is_empty() && lsm_cfg.adjustment != 1.0 {
            let om = lsm_cfg.tgt_lsm[tgt_idx];
            let adj = lsm_cfg.adjustment;
            let mut sum_adj = 0.0_f64;
            let mut changed = false;
            for &(jp, w) in out.iter() {
                if lsm_cfg.src_lsm[jp as usize] != om {
                    changed = true;
                    sum_adj += w * adj;
                } else {
                    sum_adj += w;
                }
            }
            if changed && sum_adj.abs() > 1.0e-15 {
                let inv = 1.0 / sum_adj;
                if adj == 0.0 {
                    out.retain_mut(|(jp, w)| {
                        if lsm_cfg.src_lsm[*jp as usize] != om {
                            false
                        } else {
                            *w *= inv;
                            true
                        }
                    });
                    if out.len() == 1 {
                        out[0].1 = 1.0;
                    }
                } else if out.len() == 1 {
                    out[0].1 = 1.0;
                } else {
                    for (jp, w) in out.iter_mut() {
                        if lsm_cfg.src_lsm[*jp as usize] != om {
                            *w *= adj * inv;
                        } else {
                            *w *= inv;
                        }
                    }
                }
            }
            // If `changed && sum_adj == 0.0` (e.g. `adjustment == 0.0` and ALL picked candidates
            // have opposite mask), keep original unadjusted weights (exact lim_{adj -> 0+} fallback!).
        }
    }

    // MIR 2.0.0 weight cache v24 (`0ca7e672`): prune negligible entries and snap sole
    // remaining weights within `prune_eps` of `1.0` to exact `1.0`.
    if prune_eps > 0.0 && !out.is_empty() {
        if out.len() > 1 {
            out.retain(|&(_, w)| w.abs() >= prune_eps);
        }
        if out.len() == 1 && (out[0].1 - 1.0).abs() <= prune_eps {
            out[0].1 = 1.0;
        }
    } else if out.len() == 1 && out[0].1 == 1.0 {
        out[0].1 = 1.0;
    }
}

/// Exact `MIR 1.30.2` `PseudoLaplace.cc` 3D moment-balanced linear weights with scale normalization
/// so `det(I)` never underflows on fine unit-sphere grids (`0.01°`) or overflows at `R = 6371229 m`.
fn compute_pseudo_laplace_weights(
    tree: &SphereKdTree,
    q: [f64; 3],
    closest: &[(u32, f64)],
    deltas: &mut Vec<[f64; 3]>,
    out: &mut Vec<(u32, f64)>,
) {
    let npts = closest.len();
    if npts <= 1 {
        out.push((closest[0].0, 1.0));
        return;
    }

    // Scale offsets by max neighbor chord so the 3x3 moment matrix is O(1) independent of grid spacing
    // (mathematically invariant since `L * D` is homogeneous of degree 0 in scale!).
    let mut max_d2 = 0.0_f64;
    for &(_, d2) in closest {
        if d2 > max_d2 {
            max_d2 = d2;
        }
    }
    if max_d2 <= 1.0e-30 {
        out.push((closest[0].0, 1.0));
        return;
    }
    let inv_scale = 1.0 / max_d2.sqrt();

    deltas.clear();
    let mut i_xx = 0.0_f64;
    let mut i_xy = 0.0_f64;
    let mut i_xz = 0.0_f64;
    let mut i_yy = 0.0_f64;
    let mut i_yz = 0.0_f64;
    let mut i_zz = 0.0_f64;
    let mut r_x = 0.0_f64;
    let mut r_y = 0.0_f64;
    let mut r_z = 0.0_f64;

    for &(idx, _) in closest {
        let p = tree.point_xyz(idx as usize);
        let dx = (p[0] - q[0]) * inv_scale;
        let dy = (p[1] - q[1]) * inv_scale;
        let dz = (p[2] - q[2]) * inv_scale;
        deltas.push([dx, dy, dz]);

        i_xx += dx * dx;
        i_xy += dx * dy;
        i_xz += dx * dz;
        i_yy += dy * dy;
        i_yz += dy * dz;
        i_zz += dz * dz;

        r_x += dx;
        r_y += dy;
        r_z += dz;
    }

    // Exact MIR `PseudoLaplace.cc` Cramer solve for `I * (-L) = R` (`a = -det(I)`).
    let a = i_xz * i_xz * i_yy - 2.0 * i_xy * i_xz * i_yz
        + i_xy * i_xy * i_zz
        + i_xx * (i_yz * i_yz - i_yy * i_zz);
    let trace_third = (i_xx + i_yy + i_zz) / 3.0;
    let det_tol = 1.0e-24 * trace_third * trace_third * trace_third;

    if !a.is_finite() || a.abs() <= det_tol {
        out.push((closest[0].0, 1.0));
        return;
    }

    let inv_a = 1.0 / a;
    let lx = (-(i_yz * i_yz * r_x) + i_yy * i_zz * r_x + i_xz * i_yz * r_y
        - i_xy * i_zz * r_y
        - i_xz * i_yy * r_z
        + i_xy * i_yz * r_z)
        * inv_a;
    let ly = (i_xz * i_yz * r_x - i_xy * i_zz * r_x - i_xz * i_xz * r_y
        + i_xx * i_zz * r_y
        + i_xy * i_xz * r_z
        - i_xx * i_yz * r_z)
        * inv_a;
    let lz = (-(i_xz * i_yy * r_x) + i_xy * i_yz * r_x + i_xy * i_xz * r_y
        - i_xx * i_yz * r_y
        - i_xy * i_xy * r_z
        + i_xx * i_yy * r_z)
        * inv_a;

    if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
        out.push((closest[0].0, 1.0));
        return;
    }

    let mut sum = 0.0_f64;
    let mut term_scale = 0.0_f64;
    for (j, &(idx, _)) in closest.iter().enumerate() {
        let d = deltas[j];
        let tx = lx * d[0];
        let ty = ly * d[1];
        let tz = lz * d[2];
        let w = 1.0 + tx + ty + tz;
        out.push((idx, w));
        sum += w;
        term_scale += 1.0 + tx.abs() + ty.abs() + tz.abs();
    }

    // Guard coplanar off-target stencils (e.g. polar latitude ring `z = const`, equatorial arc, or
    // tilted regular lat-lon 4-corner trapezoid where `O(1/Δ)` components cancel to `dot == -1.0`
    // and `1 + L·D_j == 0` identically) so `0/0` noise falls back cleanly to nearest neighbor.
    if !sum.is_finite() || sum.abs() <= 1.0e-11 * term_scale {
        out.clear();
        out.push((closest[0].0, 1.0));
        return;
    }

    let inv_sum = 1.0 / sum;
    for (_, w) in out.iter_mut() {
        *w *= inv_sum;
    }
}

/// Check if `(pick, weighting)` is guaranteed to emit at most 1 unit-weight entry per target,
/// enabling the zero-weight `NearestMap(Vec<u32>)` build fast path (`4 B/tgt`).
#[inline]
fn is_guaranteed_unit_nearest(pick: KnnPick, weighting: DistanceWeighting) -> bool {
    matches!(
        weighting,
        DistanceWeighting::NearestNeighbour
            | DistanceWeighting::NearestLsm
            | DistanceWeighting::NearestLsmLowestIndex
    ) || matches!(pick, KnnPick::NearestLowestIndex | KnnPick::NClosest(1))
}

impl KnnPlan {
    /// Build a reusable [`KnnPlan`] from source and target geographic coordinates \[radians\].
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
    ) -> Result<Self> {
        Self::build_with_options(
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            pick,
            weighting,
            lsm_weight,
            KnnOptions::default(),
        )
    }

    /// Build a reusable [`KnnPlan`] from source and target coordinates with explicit [`KnnOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_options(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
        options: KnnOptions,
    ) -> Result<Self> {
        let tree = SphereKdTree::build(src_lats_rad, src_lons_rad)?;
        Self::build_with_tree_and_options(
            &tree,
            tgt_lats_rad,
            tgt_lons_rad,
            pick,
            weighting,
            lsm_weight,
            options,
        )
    }

    /// Build a reusable [`KnnPlan`] reusing an existing [`SphereKdTree`] on source points.
    pub fn build_with_tree(
        tree: &SphereKdTree,
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
    ) -> Result<Self> {
        Self::build_with_tree_and_options(
            tree,
            tgt_lats_rad,
            tgt_lons_rad,
            pick,
            weighting,
            lsm_weight,
            KnnOptions::default(),
        )
    }

    /// Build a reusable [`KnnPlan`] reusing an existing [`SphereKdTree`] with explicit [`KnnOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_tree_and_options(
        tree: &SphereKdTree,
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
        options: KnnOptions,
    ) -> Result<Self> {
        if tgt_lats_rad.len() != tgt_lons_rad.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} target latitudes", tgt_lats_rad.len()),
                format!("{} target longitudes", tgt_lons_rad.len()),
            ));
        }
        let n_src = tree.len();
        let n_tgt = tgt_lats_rad.len();
        if n_tgt > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "KnnPlan target point count exceeds u32::MAX".to_string(),
            ));
        }
        if let Some(bad) = tgt_lats_rad
            .iter()
            .zip(tgt_lons_rad.iter())
            .position(|(&la, &lo)| !la.is_finite() || !lo.is_finite())
        {
            return Err(FullposError::InvalidGrid(format!(
                "non-finite target latitude/longitude at index {bad}"
            )));
        }

        pick.validate()?;
        weighting.validate(lsm_weight.is_some())?;
        if let Some(cfg) = lsm_weight {
            cfg.validate(n_src, n_tgt)?;
        }
        let (tol_m, stable_ties, prune_eps, planet_radius_m) = options.resolve()?;

        if n_tgt == 0 || n_src == 0 {
            return Ok(Self {
                n_src,
                n_tgt,
                kernel: KnnKernel::NearestMap {
                    map: vec![u32::MAX; n_tgt],
                    has_unmapped: n_tgt > 0,
                },
            });
        }

        // Fast Path: guaranteed 1-to-1 unit-weight nearest map (`4 B/tgt`, zero CSR overhead!).
        if is_guaranteed_unit_nearest(pick, weighting)
            && !matches!(
                weighting,
                DistanceWeighting::Cressman { .. } | DistanceWeighting::ClimateFilter { .. }
            )
        {
            let mut map = vec![u32::MAX; n_tgt];
            let eval_unit = |t: usize, scratch: &mut KnnBuildScratch| -> u32 {
                let q = latlon_to_unit_xyz(tgt_lats_rad[t], tgt_lons_rad[t]);
                if matches!(pick, KnnPick::NearestLowestIndex | KnnPick::NClosest(1))
                    && !weighting.is_direct_lsm_selector()
                {
                    return if stable_ties && tol_m > 0.0 {
                        tree.nearest_stable_with_radius(q, tol_m, planet_radius_m, &mut scratch.kd)
                    } else {
                        tree.nearest(q, &mut scratch.kd)
                    }
                    .map_or(u32::MAX, |(id, _)| id);
                }
                pick_neighbours(
                    tree,
                    q,
                    pick,
                    tol_m,
                    stable_ties,
                    planet_radius_m,
                    &mut scratch.kd,
                    &mut scratch.sample_buf,
                    &mut scratch.closest,
                );
                if scratch.closest.is_empty() {
                    return u32::MAX;
                }
                compute_row_weights(
                    tree,
                    q,
                    t,
                    weighting,
                    lsm_weight,
                    tol_m,
                    stable_ties,
                    prune_eps,
                    planet_radius_m,
                    &scratch.closest,
                    &mut scratch.pl_deltas,
                    &mut scratch.row_entries,
                );
                scratch.row_entries.first().map_or(u32::MAX, |&(id, _)| id)
            };

            if let Some(tile) = adaptive_build_tile(n_tgt, n_src) {
                par_chunks_mut_with_scratch(
                    &mut map,
                    tile,
                    true,
                    KnnBuildScratch::new,
                    |base, chunk, scratch| {
                        for (k, slot) in chunk.iter_mut().enumerate() {
                            *slot = eval_unit(base + k, scratch);
                        }
                    },
                );
            } else {
                let mut scratch = KnnBuildScratch::new();
                for (t, slot) in map.iter_mut().enumerate() {
                    *slot = eval_unit(t, &mut scratch);
                }
            }
            return Ok(Self {
                n_src,
                n_tgt,
                kernel: KnnKernel::NearestMap {
                    has_unmapped: map.contains(&u32::MAX),
                    map,
                },
            });
        }

        let est_k = match pick {
            KnnPick::NClosest(k)
            | KnnPick::DistanceAndNClosest { k, .. }
            | KnnPick::DistanceOrNClosest { k, .. }
            | KnnPick::NClosestOrNearest(k)
            | KnnPick::Sample { k, .. }
            | KnnPick::SortedSample { k, .. } => k.clamp(1, 64),
            KnnPick::Distance { .. } => 8,
            KnnPick::NearestLowestIndex => 1,
        };

        // Zero-weight UniformCsr Fast Path: unmasked (or `adjustment == 1.0`) `NoWeighting` /
        // `Shepard { power: 0.0 }` stores only `(row_ptr: Vec<u32>, col_idx: Vec<u32>)` —
        // 3x smaller RAM and zero weight bandwidth!
        let is_uniform_unmasked = lsm_weight.is_none_or(|c| c.adjustment == 1.0)
            && matches!(
                weighting,
                DistanceWeighting::NoWeighting | DistanceWeighting::Shepard { power: 0.0 }
            );
        if is_uniform_unmasked {
            // Fixed-k direct-write specialization (`NClosest(k)`): writes directly into the final
            // flat `col_idx` array with zero intermediate slabs (50% lower peak build RAM!).
            if let KnnPick::NClosest(k) = pick {
                let k_eff = k.min(n_src);
                if k_eff > 1 && prune_eps > 0.0 && (1.0 / (k_eff as f64)) < prune_eps {
                    return Ok(Self {
                        n_src,
                        n_tgt,
                        kernel: KnnKernel::NearestMap {
                            map: vec![u32::MAX; n_tgt],
                            has_unmapped: n_tgt > 0,
                        },
                    });
                }
                let total_nnz = n_tgt.checked_mul(k_eff).ok_or_else(|| {
                    FullposError::InvalidGrid("KnnPlan total non-zeros overflow usize".to_string())
                })?;
                if total_nnz > u32::MAX as usize {
                    return Err(FullposError::InvalidGrid(
                        "KnnPlan total non-zeros exceed u32::MAX".to_string(),
                    ));
                }
                let mut col_idx = vec![0_u32; total_nnz];
                let fill_k_row = |t: usize,
                                  row_out: &mut [u32],
                                  kd: &mut KdScratch,
                                  closest: &mut Vec<(u32, f64)>| {
                    let q = latlon_to_unit_xyz(tgt_lats_rad[t], tgt_lons_rad[t]);
                    if stable_ties {
                        tree.k_nearest_stable_with_radius(
                            q,
                            k_eff,
                            tol_m,
                            planet_radius_m,
                            kd,
                            closest,
                        );
                        closest.truncate(k_eff);
                    } else {
                        tree.k_nearest(q, k_eff, kd, closest);
                    }
                    for (dst, &(c, _)) in row_out.iter_mut().zip(closest.iter()) {
                        *dst = c;
                    }
                };
                if let Some(tile) = adaptive_build_tile(n_tgt, n_src) {
                    par_chunks_mut_with_scratch(
                        &mut col_idx,
                        tile * k_eff,
                        true,
                        || (KdScratch::new(), Vec::with_capacity(k_eff)),
                        |start, chunk, (kd, closest)| {
                            let base = start / k_eff;
                            for (i, row_out) in chunk.chunks_exact_mut(k_eff).enumerate() {
                                fill_k_row(base + i, row_out, kd, closest);
                            }
                        },
                    );
                } else {
                    let mut kd = KdScratch::new();
                    let mut closest = Vec::with_capacity(k_eff);
                    for (t, row_out) in col_idx.chunks_exact_mut(k_eff).enumerate() {
                        fill_k_row(t, row_out, &mut kd, &mut closest);
                    }
                }
                let mut row_ptr = Vec::with_capacity(n_tgt + 1);
                for t in 0..=n_tgt {
                    row_ptr.push((t * k_eff) as u32);
                }
                return Ok(Self {
                    n_src,
                    n_tgt,
                    kernel: KnnKernel::UniformCsr { row_ptr, col_idx },
                });
            }

            struct UniformSlab {
                row_lens: Vec<u32>,
                col_idx: Vec<u32>,
                all_single: bool,
            }
            let build_u_slab = |start_t: usize, end_t: usize| -> UniformSlab {
                let count = end_t - start_t;
                let mut row_lens = Vec::with_capacity(count);
                let mut col_idx = Vec::with_capacity(count * est_k);
                let mut all_single = true;
                let mut kd = KdScratch::new();
                let mut closest = Vec::with_capacity(est_k.max(16));
                let mut sample_buf = Vec::new();
                for t in start_t..end_t {
                    let q = latlon_to_unit_xyz(tgt_lats_rad[t], tgt_lons_rad[t]);
                    pick_neighbours(
                        tree,
                        q,
                        pick,
                        tol_m,
                        stable_ties,
                        planet_radius_m,
                        &mut kd,
                        &mut sample_buf,
                        &mut closest,
                    );
                    if closest.len() > 1
                        && prune_eps > 0.0
                        && (1.0 / (closest.len() as f64)) < prune_eps
                    {
                        closest.clear();
                    }
                    let len = closest.len();
                    row_lens.push(len as u32);
                    if len > 1 {
                        all_single = false;
                    }
                    for &(c, _) in &closest {
                        col_idx.push(c);
                    }
                }
                UniformSlab {
                    row_lens,
                    col_idx,
                    all_single,
                }
            };
            let slabs: Vec<UniformSlab> = if let Some(tile) = adaptive_build_tile(n_tgt, n_src) {
                let n_tiles = n_tgt.div_ceil(tile);
                par_map_collect(n_tiles, 1, true, |idx| {
                    let s = idx * tile;
                    let e = (s + tile).min(n_tgt);
                    build_u_slab(s, e)
                })
            } else {
                vec![build_u_slab(0, n_tgt)]
            };
            if slabs.iter().all(|s| s.all_single) {
                let mut map = Vec::with_capacity(n_tgt);
                for s in slabs {
                    let mut cursor = 0_usize;
                    for len in s.row_lens {
                        if len == 1 {
                            map.push(s.col_idx[cursor]);
                            cursor += 1;
                        } else {
                            map.push(u32::MAX);
                        }
                    }
                }
                return Ok(Self {
                    n_src,
                    n_tgt,
                    kernel: KnnKernel::NearestMap {
                        has_unmapped: map.contains(&u32::MAX),
                        map,
                    },
                });
            }
            let total_nnz: usize = slabs.iter().map(|s| s.col_idx.len()).sum();
            if total_nnz > u32::MAX as usize {
                return Err(FullposError::InvalidGrid(
                    "KnnPlan total non-zeros exceed u32::MAX".to_string(),
                ));
            }
            let mut row_ptr = Vec::with_capacity(n_tgt + 1);
            let mut col_idx = Vec::with_capacity(total_nnz);
            let mut offset = 0_u32;
            row_ptr.push(offset);
            for mut s in slabs {
                for len in s.row_lens {
                    offset += len;
                    row_ptr.push(offset);
                }
                col_idx.append(&mut s.col_idx);
            }
            return Ok(Self {
                n_src,
                n_tgt,
                kernel: KnnKernel::UniformCsr { row_ptr, col_idx },
            });
        }

        // General Path: parallel flat-slab CSR assembly with zero per-target heap allocations.
        struct Slab {
            row_lens: Vec<u32>,
            col_idx: Vec<u32>,
            weights: Vec<f64>,
            all_unit_single: bool,
            all_uniform: bool,
        }

        let build_slab = |start_t: usize, end_t: usize| -> Slab {
            let count = end_t - start_t;
            let mut row_lens = Vec::with_capacity(count);
            let mut col_idx = Vec::with_capacity(count * est_k);
            let mut weights = Vec::with_capacity(count * est_k);
            let mut all_unit_single = true;
            let mut all_uniform = true;
            let mut scratch = KnnBuildScratch::new();

            for t in start_t..end_t {
                let q = latlon_to_unit_xyz(tgt_lats_rad[t], tgt_lons_rad[t]);
                pick_neighbours(
                    tree,
                    q,
                    pick,
                    tol_m,
                    stable_ties,
                    planet_radius_m,
                    &mut scratch.kd,
                    &mut scratch.sample_buf,
                    &mut scratch.closest,
                );
                compute_row_weights(
                    tree,
                    q,
                    t,
                    weighting,
                    lsm_weight,
                    tol_m,
                    stable_ties,
                    prune_eps,
                    planet_radius_m,
                    &scratch.closest,
                    &mut scratch.pl_deltas,
                    &mut scratch.row_entries,
                );
                let len = scratch.row_entries.len();
                row_lens.push(len as u32);
                if len > 1 || (len == 1 && (scratch.row_entries[0].1 - 1.0).abs() > 1.0e-15) {
                    all_unit_single = false;
                }
                if all_uniform && len > 0 {
                    let expected_w = 1.0 / (len as f64);
                    if scratch
                        .row_entries
                        .iter()
                        .any(|&(_, w)| (w - expected_w).abs() > 1.0e-15)
                    {
                        all_uniform = false;
                    }
                }
                for &(c, w) in &scratch.row_entries {
                    col_idx.push(c);
                    weights.push(w);
                }
            }
            Slab {
                row_lens,
                col_idx,
                weights,
                all_unit_single,
                all_uniform,
            }
        };

        let mut slabs: Vec<Slab> = if let Some(tile) = adaptive_build_tile(n_tgt, n_src) {
            let n_tiles = n_tgt.div_ceil(tile);
            par_map_collect(n_tiles, 1, true, |idx| {
                let s = idx * tile;
                let e = (s + tile).min(n_tgt);
                build_slab(s, e)
            })
        } else {
            vec![build_slab(0, n_tgt)]
        };

        let all_unit_single = slabs.iter().all(|s| s.all_unit_single);
        if all_unit_single {
            for s in &mut slabs {
                s.weights = Vec::new();
            }
            let mut map = Vec::with_capacity(n_tgt);
            for s in slabs {
                let mut cursor = 0_usize;
                for len in s.row_lens {
                    if len == 1 {
                        map.push(s.col_idx[cursor]);
                        cursor += 1;
                    } else {
                        map.push(u32::MAX);
                    }
                }
            }
            return Ok(Self {
                n_src,
                n_tgt,
                kernel: KnnKernel::NearestMap {
                    has_unmapped: map.contains(&u32::MAX),
                    map,
                },
            });
        }

        let total_nnz: usize = slabs.iter().map(|s| s.col_idx.len()).sum();
        if total_nnz > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "KnnPlan total non-zeros exceed u32::MAX".to_string(),
            ));
        }

        // Auto-promote to zero-weight UniformCsr whenever all rows ended up uniform (e.g. LSM
        // configured with `NoWeighting` on an ocean-only grid with 0 coastal mismatches).
        if slabs.iter().all(|s| s.all_uniform) {
            for s in &mut slabs {
                s.weights = Vec::new();
            }
            let mut row_ptr = Vec::with_capacity(n_tgt + 1);
            let mut col_idx = Vec::with_capacity(total_nnz);
            let mut offset = 0_u32;
            row_ptr.push(offset);
            for mut s in slabs {
                for len in s.row_lens {
                    offset += len;
                    row_ptr.push(offset);
                }
                col_idx.append(&mut s.col_idx);
            }
            return Ok(Self {
                n_src,
                n_tgt,
                kernel: KnnKernel::UniformCsr { row_ptr, col_idx },
            });
        }
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut weights = Vec::with_capacity(total_nnz);
        let mut offset = 0_u32;
        row_ptr.push(offset);
        for mut s in slabs {
            for len in s.row_lens {
                offset += len;
                row_ptr.push(offset);
            }
            col_idx.append(&mut s.col_idx);
            weights.append(&mut s.weights);
        }

        Ok(Self {
            n_src,
            n_tgt,
            kernel: KnnKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            },
        })
    }

    /// Return internal kernel representation name (`"nearest_map"`, `"uniform_csr"`, or `"sparse_csr"`).
    pub fn engine_name(&self) -> &'static str {
        match self.kernel {
            KnnKernel::NearestMap { .. } => "nearest_map",
            KnnKernel::UniformCsr { .. } => "uniform_csr",
            KnnKernel::SparseCsr { .. } => "sparse_csr",
        }
    }

    /// Return total stored non-zero entries (`nnz`).
    pub fn nnz(&self) -> usize {
        match &self.kernel {
            KnnKernel::NearestMap { map, .. } => map.iter().filter(|&&c| c != u32::MAX).count(),
            KnnKernel::UniformCsr { col_idx, .. } | KnnKernel::SparseCsr { col_idx, .. } => {
                col_idx.len()
            }
        }
    }

    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        out: &mut [T],
        parallelize_inner: bool,
    ) {
        debug_assert_eq!(src.len(), self.n_src);
        debug_assert_eq!(out.len(), self.n_tgt);
        if self.n_tgt == 0 {
            return;
        }
        let nan = T::from_f64(f64::NAN);

        match &self.kernel {
            KnnKernel::NearestMap { map, has_unmapped } => {
                // Hoist IEEE-754 `v - (v - v)` outside the sentinel branch so LLVM keeps
                // pointer-select hoisting (`NaN - (NaN - NaN)` stays `NaN`), and specialize
                // `!has_unmapped` with 4-wide chunks to overlap gather and `fsub` latency.
                let eval_range = |base: usize, out_slice: &mut [T]| {
                    let m_slice = &map[base..base + out_slice.len()];
                    match (*has_unmapped, src_mask) {
                        (false, None) => {
                            for (dst, &s_u32) in out_slice.iter_mut().zip(m_slice.iter()) {
                                *dst = src[s_u32 as usize].finite_or_nan();
                            }
                        }
                        (false, Some(mask)) => {
                            for (dst, &s_u32) in out_slice.iter_mut().zip(m_slice.iter()) {
                                let s = s_u32 as usize;
                                let v = if mask[s] { src[s] } else { nan };
                                *dst = v.finite_or_nan();
                            }
                        }
                        (true, None) => {
                            for (dst, &s_u32) in out_slice.iter_mut().zip(m_slice.iter()) {
                                let v = if s_u32 == u32::MAX {
                                    nan
                                } else {
                                    src[s_u32 as usize]
                                };
                                *dst = v.finite_or_nan();
                            }
                        }
                        (true, Some(mask)) => {
                            for (dst, &s_u32) in out_slice.iter_mut().zip(m_slice.iter()) {
                                let v = if s_u32 == u32::MAX {
                                    nan
                                } else {
                                    let s = s_u32 as usize;
                                    if mask[s] {
                                        src[s]
                                    } else {
                                        nan
                                    }
                                };
                                *dst = v.finite_or_nan();
                            }
                        }
                    }
                };
                if parallelize_inner {
                    if let Some(tile) = adaptive_linear_tile(self.n_tgt) {
                        par_chunks_mut(out, tile, true, eval_range);
                    } else {
                        eval_range(0, out);
                    }
                } else {
                    eval_range(0, out);
                }
            }
            KnnKernel::UniformCsr { row_ptr, col_idx } => {
                let eval_range = |base: usize, out_slice: &mut [T]| {
                    if missing_mode == MissingValueMode::Heaviest {
                        for (k, dst) in out_slice.iter_mut().enumerate() {
                            let t = base + k;
                            let start = row_ptr[t] as usize;
                            let end = row_ptr[t + 1] as usize;
                            if start == end {
                                *dst = nan;
                                continue;
                            }
                            let c0 = col_idx[start] as usize;
                            if src_mask.is_some_and(|m| !m[c0]) {
                                *dst = nan;
                                continue;
                            }
                            let v = src[c0];
                            *dst = if v.to_f64().is_finite() { v } else { nan };
                        }
                    } else if let Some(mask) = src_mask {
                        for (k, dst) in out_slice.iter_mut().enumerate() {
                            let t = base + k;
                            let start = row_ptr[t] as usize;
                            let end = row_ptr[t + 1] as usize;
                            *dst = if start == end {
                                nan
                            } else {
                                eval_uniform_row_checked(
                                    src,
                                    Some(mask),
                                    &col_idx[start..end],
                                    missing_mode,
                                    nan,
                                )
                            };
                        }
                    } else {
                        // Zero pre-scan IEEE-754 fast path: any NaN/±Inf in a row makes `acc`
                        // non-finite and dispatches cleanly to the cold missing-value fallback.
                        for (k, dst) in out_slice.iter_mut().enumerate() {
                            let t = base + k;
                            let start = row_ptr[t] as usize;
                            let end = row_ptr[t + 1] as usize;
                            if start == end {
                                *dst = nan;
                                continue;
                            }
                            let mut acc = 0.0_f64;
                            for &c in &col_idx[start..end] {
                                acc += src[c as usize].to_f64();
                            }
                            if acc.is_finite() {
                                *dst = T::from_f64(acc / ((end - start) as f64));
                            } else {
                                *dst = eval_uniform_row_missing_cold(
                                    src,
                                    &col_idx[start..end],
                                    missing_mode,
                                    nan,
                                );
                            }
                        }
                    }
                };
                if parallelize_inner {
                    if let Some(tile) = adaptive_csr_tile(self.n_tgt, col_idx.len()) {
                        par_chunks_mut(out, tile, true, eval_range);
                    } else {
                        eval_range(0, out);
                    }
                } else {
                    eval_range(0, out);
                }
            }
            KnnKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => {
                let eval_range = |base: usize, out_slice: &mut [T]| {
                    if missing_mode == MissingValueMode::Heaviest {
                        for (k, dst) in out_slice.iter_mut().enumerate() {
                            let t = base + k;
                            let start = row_ptr[t] as usize;
                            let end = row_ptr[t + 1] as usize;
                            *dst = heaviest_weight_index(&weights[start..end]).map_or(nan, |off| {
                                let c = col_idx[start + off] as usize;
                                if src_mask.is_some_and(|m| !m[c]) {
                                    nan
                                } else {
                                    let v = src[c];
                                    if v.to_f64().is_finite() {
                                        v
                                    } else {
                                        nan
                                    }
                                }
                            });
                        }
                    } else if let Some(mask) = src_mask {
                        if missing_mode == MissingValueMode::MissingIfAny {
                            for (k, dst) in out_slice.iter_mut().enumerate() {
                                let t = base + k;
                                let start = row_ptr[t] as usize;
                                let end = row_ptr[t + 1] as usize;
                                if start == end {
                                    *dst = nan;
                                    continue;
                                }
                                let mut acc = 0.0_f64;
                                let mut hit_missing = false;
                                for j in start..end {
                                    let w = weights[j];
                                    if w == 0.0 {
                                        continue;
                                    }
                                    let c = col_idx[j] as usize;
                                    if !mask[c] {
                                        hit_missing = true;
                                        break;
                                    }
                                    let v = src[c].to_f64();
                                    if !v.is_finite() {
                                        hit_missing = true;
                                        break;
                                    }
                                    acc = w.mul_add(v, acc);
                                }
                                *dst = if hit_missing { nan } else { T::from_f64(acc) };
                            }
                        } else {
                            let check_heaviest =
                                missing_mode == MissingValueMode::MissingIfHeaviest;
                            for (k, dst) in out_slice.iter_mut().enumerate() {
                                let t = base + k;
                                let start = row_ptr[t] as usize;
                                let end = row_ptr[t + 1] as usize;
                                if start == end {
                                    *dst = nan;
                                    continue;
                                }
                                let mut acc = 0.0_f64;
                                let mut wsum = 0.0_f64;
                                let mut n_missing = 0_usize;
                                let mut heaviest = 0.0_f64;
                                let mut heaviest_missing = check_heaviest;
                                for j in start..end {
                                    let c = col_idx[j] as usize;
                                    let w = weights[j];
                                    let v = src[c].to_f64();
                                    let miss = !mask[c] || !v.is_finite();
                                    if miss {
                                        n_missing += 1;
                                    } else {
                                        acc = w.mul_add(v, acc);
                                        wsum += w;
                                    }
                                    if check_heaviest && heaviest < w {
                                        heaviest = w;
                                        heaviest_missing = miss;
                                    }
                                }
                                if check_heaviest && heaviest_missing {
                                    *dst = nan;
                                } else if n_missing == 0 {
                                    *dst = T::from_f64(acc);
                                } else {
                                    let n_entries = end - start;
                                    let bad_wsum = if n_missing == n_entries
                                        || !wsum.is_finite()
                                        || wsum <= 0.0
                                    {
                                        true
                                    } else {
                                        let mut total_abs = 0.0_f64;
                                        for &w in &weights[start..end] {
                                            total_abs += w.abs();
                                        }
                                        !(total_abs.is_finite()
                                            && wsum > RENORM_WSUM_REL_EPS * total_abs)
                                            && !eval_csr_row_missing_is_stable(
                                                wsum,
                                                src,
                                                Some(mask),
                                                &col_idx[start..end],
                                                &weights[start..end],
                                            )
                                    };
                                    *dst = if bad_wsum {
                                        nan
                                    } else {
                                        T::from_f64(acc / wsum)
                                    };
                                }
                            }
                        }
                    } else {
                        // Zero pre-scan IEEE-754 fast path: branch-free FMA dot product per row;
                        // any NaN/±Inf in a row makes `acc` non-finite (even for `w == 0.0`) and
                        // dispatches to the cold missing-value fallback.
                        for (k, dst) in out_slice.iter_mut().enumerate() {
                            let t = base + k;
                            let start = row_ptr[t] as usize;
                            let end = row_ptr[t + 1] as usize;
                            if start == end {
                                *dst = nan;
                                continue;
                            }
                            let mut acc = 0.0_f64;
                            for j in start..end {
                                acc = weights[j].mul_add(src[col_idx[j] as usize].to_f64(), acc);
                            }
                            if acc.is_finite() {
                                *dst = T::from_f64(acc);
                            } else {
                                *dst = eval_csr_row_missing(
                                    src,
                                    None,
                                    &col_idx[start..end],
                                    &weights[start..end],
                                    missing_mode,
                                    nan,
                                    None,
                                    false,
                                );
                            }
                        }
                    }
                };
                if parallelize_inner {
                    if let Some(tile) = adaptive_csr_tile(self.n_tgt, col_idx.len()) {
                        par_chunks_mut(out, tile, true, eval_range);
                    } else {
                        eval_range(0, out);
                    }
                } else {
                    eval_range(0, out);
                }
            }
        }
    }

    /// Apply KNN interpolation to a single field (`len == n_src`) in native `f32` or `f64`.
    pub fn apply_single<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        if values.len() != self.n_src {
            return Err(FullposError::dim_mismatch(
                format!("{} source points", self.n_src),
                format!("{} elements", values.len()),
            ));
        }
        if let Some(m) = src_mask {
            if m.len() != self.n_src {
                return Err(FullposError::dim_mismatch(
                    format!("{} source mask entries", self.n_src),
                    format!("{} mask entries", m.len()),
                ));
            }
        }
        let mut out = vec![T::ZERO; self.n_tgt];
        self.apply_field_into(values, src_mask, missing_mode, &mut out, true);
        Ok(out)
    }

    /// Apply KNN interpolation to a C-contiguous field-major batch `(nfields, n_src) -> (nfields, n_tgt)`
    /// with optional shared `(n_src,)` or per-field `(nfields, n_src)` `src_mask`.
    pub fn apply_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        let (out_len, per_field_mask) = validate_batch_and_mask(
            "KNN",
            values.len(),
            self.n_src,
            self.n_tgt,
            nfields,
            src_mask,
            false,
        )?;
        let mut out = vec![T::ZERO; out_len];
        if self.n_tgt == 0 {
            return Ok(out);
        }

        let n_threads = fullpos_core::active_rayon_threads();
        if nfields > 1
            && should_parallelize(out_len.saturating_add(self.nnz().saturating_mul(nfields)))
        {
            let par_inner = nfields < n_threads;
            par_chunks_mut(&mut out, self.n_tgt, true, |start, out_f| {
                let f = start / self.n_tgt;
                let src_f = &values[f * self.n_src..(f + 1) * self.n_src];
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                self.apply_field_into(src_f, mask_f, missing_mode, out_f, par_inner);
            });
        } else if nfields > 1 {
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(self.n_tgt)
                .zip(values.chunks_exact(self.n_src))
                .enumerate()
            {
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                self.apply_field_into(src_f, mask_f, missing_mode, out_f, false);
            }
        } else {
            self.apply_field_into(values, src_mask, missing_mode, &mut out, true);
        }
        Ok(out)
    }
}

// ============================================================================
// MIR#102 RestructurePlan (Inverse Nearest Scatter: Source -> Nearest Target)
// ============================================================================

/// Authentic ECMWF `MIR#102` `Restructure` plan placing sparse/observation source points onto
/// their nearest target grid points (`NearestLowestIndex`, first source wins on collision).
#[derive(Debug, Clone)]
pub struct RestructurePlan {
    /// Number of source points.
    pub n_src: usize,
    /// Number of target points.
    pub n_tgt: usize,
    /// Compact cache-ordered `(tgt_idx, src_idx)` scatter pairs (`8 B/hit`, sorted by `tgt_idx`).
    pub(crate) pairs: Vec<(u32, u32)>,
    /// Number of source points dropped because their nearest target was already claimed by an
    /// earlier source point.
    collision_count: usize,
    /// Number of source points skipped because their nearest target exceeded `max_distance_m`.
    skipped_distance_count: usize,
}

impl RestructurePlan {
    /// Estimate the heap and struct memory footprint of this Restructure plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        core::mem::size_of::<Self>() + crate::plan::vec_bytes(&self.pairs)
    }

    /// Build a reusable [`RestructurePlan`] by indexing target points in a [`SphereKdTree`] and
    /// mapping each source point to its nearest target (`NearestLowestIndex`, optional `max_distance_m`).
    pub fn build(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        max_distance_m: Option<f64>,
    ) -> Result<Self> {
        Self::build_with_radius(
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            max_distance_m,
            EARTH_RADIUS_M,
        )
    }

    /// Build a reusable [`RestructurePlan`] with an explicit sphere radius `planet_radius_m` \[m\].
    pub fn build_with_radius(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        max_distance_m: Option<f64>,
        planet_radius_m: f64,
    ) -> Result<Self> {
        let tgt_tree = SphereKdTree::build(tgt_lats_rad, tgt_lons_rad)?;
        Self::build_with_target_tree_and_radius(
            src_lats_rad,
            src_lons_rad,
            &tgt_tree,
            max_distance_m,
            planet_radius_m,
        )
    }

    /// Build a reusable [`RestructurePlan`] reusing an existing [`SphereKdTree`] on target points.
    pub fn build_with_target_tree(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_tree: &SphereKdTree,
        max_distance_m: Option<f64>,
    ) -> Result<Self> {
        Self::build_with_target_tree_and_radius(
            src_lats_rad,
            src_lons_rad,
            tgt_tree,
            max_distance_m,
            EARTH_RADIUS_M,
        )
    }

    /// Build a reusable [`RestructurePlan`] reusing an existing [`SphereKdTree`] with an explicit
    /// sphere radius `planet_radius_m` \[m\].
    pub fn build_with_target_tree_and_radius(
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_tree: &SphereKdTree,
        max_distance_m: Option<f64>,
        planet_radius_m: f64,
    ) -> Result<Self> {
        if !planet_radius_m.is_finite() || planet_radius_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "RestructurePlan planet_radius_m must be finite and > 0, got {planet_radius_m}"
            )));
        }
        if src_lats_rad.len() != src_lons_rad.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} source latitudes", src_lats_rad.len()),
                format!("{} source longitudes", src_lons_rad.len()),
            ));
        }
        let n_src = src_lats_rad.len();
        let n_tgt = tgt_tree.len();
        if n_src > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "RestructurePlan source point count exceeds u32::MAX".to_string(),
            ));
        }
        if let Some(bad) = src_lats_rad
            .iter()
            .zip(src_lons_rad.iter())
            .position(|(&la, &lo)| !la.is_finite() || !lo.is_finite())
        {
            return Err(FullposError::InvalidGrid(format!(
                "non-finite source latitude/longitude at index {bad}"
            )));
        }
        let max_c2 = match max_distance_m {
            None => None,
            Some(r) if r.is_finite() && r >= 0.0 => {
                Some(chord_m_to_unit_chord2_with_radius(r, planet_radius_m))
            }
            Some(r) => {
                return Err(FullposError::InvalidArgument(format!(
                    "RestructurePlan max_distance_m must be finite and >= 0, got {r}"
                )));
            }
        };

        if n_src == 0 || n_tgt == 0 {
            return Ok(Self {
                n_src,
                n_tgt,
                pairs: Vec::new(),
                collision_count: 0,
                skipped_distance_count: if n_tgt == 0 { n_src } else { 0 },
            });
        }

        // Parallel nearest-target lookup per source point (`u32::MAX` = outside `max_distance_m`).
        let mut nearest_tgt = vec![u32::MAX; n_src];
        let lookup_one = |s: usize, scratch: &mut KdScratch| -> u32 {
            let q = latlon_to_unit_xyz(src_lats_rad[s], src_lons_rad[s]);
            match tgt_tree.nearest(q, scratch) {
                Some((t_id, d2)) => {
                    if let Some(lim) = max_c2 {
                        if d2 > lim {
                            return u32::MAX;
                        }
                    }
                    t_id
                }
                None => u32::MAX,
            }
        };

        if let Some(tile) = adaptive_build_tile(n_src, n_tgt) {
            par_chunks_mut_with_scratch(
                &mut nearest_tgt,
                tile,
                true,
                KdScratch::new,
                |base, chunk, scratch| {
                    for (k, slot) in chunk.iter_mut().enumerate() {
                        *slot = lookup_one(base + k, scratch);
                    }
                },
            );
        } else {
            let mut scratch = KdScratch::new();
            for (s, slot) in nearest_tgt.iter_mut().enumerate() {
                *slot = lookup_one(s, &mut scratch);
            }
        }

        // Deterministic first-source-wins collision filter via compact 1-bit/target occupied bitset.
        let mut occupied = vec![0_u64; n_tgt.div_ceil(64)];
        let mut pairs = Vec::with_capacity(n_src.min(n_tgt));
        let mut collision_count = 0_usize;
        let mut skipped_distance_count = 0_usize;

        for (s, &t_u32) in nearest_tgt.iter().enumerate() {
            if t_u32 == u32::MAX {
                skipped_distance_count += 1;
                continue;
            }
            let t = t_u32 as usize;
            let word = t >> 6;
            let bit = 1_u64 << (t & 63);
            if (occupied[word] & bit) != 0 {
                collision_count += 1;
            } else {
                occupied[word] |= bit;
                pairs.push((t_u32, s as u32));
            }
        }

        // Release build temporaries before parallel sort/shrink to minimize peak RAM.
        drop(nearest_tgt);
        drop(occupied);

        // Sort by `tgt_idx` so output scatter writes in strictly ascending cache-line order.
        if should_parallelize(pairs.len()) {
            pairs.par_sort_unstable_by_key(|&(t, _)| t);
        } else {
            pairs.sort_unstable_by_key(|&(t, _)| t);
        }
        pairs.shrink_to_fit();

        Ok(Self {
            n_src,
            n_tgt,
            pairs,
            collision_count,
            skipped_distance_count,
        })
    }

    /// Number of unique target points hit by source points.
    #[inline]
    pub fn hit_count(&self) -> usize {
        self.pairs.len()
    }

    /// Number of source points ignored because their nearest target was already occupied by an earlier source point.
    #[inline]
    pub fn collision_count(&self) -> usize {
        self.collision_count
    }

    /// Number of source points skipped because their nearest target exceeded `max_distance_m`.
    #[inline]
    pub fn skipped_distance_count(&self) -> usize {
        self.skipped_distance_count
    }

    /// Return read-only slice of cache-ordered `(tgt_idx, src_idx)` scatter pairs.
    #[inline]
    pub fn pairs(&self) -> &[(u32, u32)] {
        &self.pairs
    }

    #[inline]
    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        src_mask: Option<&[bool]>,
        fill_value: T,
        out: &mut [T],
    ) {
        out.fill(fill_value);
        if let Some(mask) = src_mask {
            for &(t, s) in &self.pairs {
                let su = s as usize;
                if mask[su] {
                    out[t as usize] = src[su];
                }
            }
        } else {
            for &(t, s) in &self.pairs {
                out[t as usize] = src[s as usize];
            }
        }
    }

    /// Apply `Restructure` to a single field (`len == n_src`), filling unhit targets with `fill_value` (`NaN` by default).
    pub fn apply_single<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        fill_value: f64,
    ) -> Result<Vec<T>> {
        if values.len() != self.n_src {
            return Err(FullposError::dim_mismatch(
                format!("{} source points", self.n_src),
                format!("{} elements", values.len()),
            ));
        }
        if let Some(m) = src_mask {
            if m.len() != self.n_src {
                return Err(FullposError::dim_mismatch(
                    format!("{} source mask entries", self.n_src),
                    format!("{} mask entries", m.len()),
                ));
            }
        }
        let fill = T::from_f64(fill_value);
        let mut out = if let Some(tile) = adaptive_linear_tile(self.n_tgt) {
            let mut buf = vec![T::ZERO; self.n_tgt];
            par_chunks_mut(&mut buf, tile, true, |_, chunk| chunk.fill(fill));
            buf
        } else {
            vec![fill; self.n_tgt]
        };
        if let Some(mask) = src_mask {
            for &(t, s) in &self.pairs {
                let su = s as usize;
                if mask[su] {
                    out[t as usize] = values[su];
                }
            }
        } else {
            for &(t, s) in &self.pairs {
                out[t as usize] = values[s as usize];
            }
        }
        Ok(out)
    }

    /// Apply `Restructure` to a C-contiguous field-major batch `(nfields, n_src) -> (nfields, n_tgt)`.
    pub fn apply_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        fill_value: f64,
    ) -> Result<Vec<T>> {
        let (out_len, per_field_mask) = validate_batch_and_mask(
            "Restructure",
            values.len(),
            self.n_src,
            self.n_tgt,
            nfields,
            src_mask,
            false,
        )?;
        if self.n_tgt == 0 {
            return Ok(Vec::new());
        }
        if nfields == 1 {
            return self.apply_single(values, src_mask, fill_value);
        }
        let fill = T::from_f64(fill_value);
        // Zero-double-fill: allocate zeroed pages once, then each field fills + scatters once.
        let mut out = vec![T::ZERO; out_len];

        if nfields > 1 && should_parallelize(out_len) {
            par_chunks_mut(&mut out, self.n_tgt, true, |start, out_f| {
                let f = start / self.n_tgt;
                let src_f = &values[f * self.n_src..(f + 1) * self.n_src];
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                self.apply_field_into(src_f, mask_f, fill, out_f);
            });
        } else {
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(self.n_tgt)
                .zip(values.chunks_exact(self.n_src))
                .enumerate()
            {
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                self.apply_field_into(src_f, mask_f, fill, out_f);
            }
        }
        Ok(out)
    }
}

// ============================================================================
// Bounded LRU Plan Caches (Compact 256-bit Digest Keys — Zero Multi-MB Copies)
// ============================================================================

#[derive(Debug)]
struct KnnCacheKey {
    digest: Digest256,
    n_src: usize,
    n_tgt: usize,
    pick: KnnPick,
    weighting: DistanceWeighting,
    lsm_adj_bits: Option<u64>,
    tol_m_bits: u64,
    stable_ties: bool,
    prune_eps_bits: u64,
    planet_radius_bits: u64,
}

impl PartialEq for KnnCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest
            && self.n_src == other.n_src
            && self.n_tgt == other.n_tgt
            && self.lsm_adj_bits == other.lsm_adj_bits
            && self.tol_m_bits == other.tol_m_bits
            && self.stable_ties == other.stable_ties
            && self.prune_eps_bits == other.prune_eps_bits
            && self.planet_radius_bits == other.planet_radius_bits
            && self.pick.exact_eq(other.pick)
            && self.weighting.exact_eq(other.weighting)
    }
}

/// Thread-safe bounded-LRU cache for [`KnnPlan`] instances (`MAX_CACHED_PLANS = 8`, compact ~128 B keys).
#[derive(Debug, Default)]
pub struct KnnPlanCache {
    cache: BoundedLruCache<KnnCacheKey, KnnPlan>,
}

impl KnnPlanCache {
    /// Create an empty bounded LRU KNN plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached KNN plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`KnnPlan`] or build and insert a new one.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build(
        &self,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
    ) -> Result<Arc<KnnPlan>> {
        self.get_or_build_with_options(
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            pick,
            weighting,
            lsm_weight,
            KnnOptions::default(),
        )
    }

    /// Retrieve a cached [`KnnPlan`] or build and insert a new one with explicit [`KnnOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build_with_options(
        &self,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
        options: KnnOptions,
    ) -> Result<Arc<KnnPlan>> {
        let (tol_m, stable_ties, prune_eps, planet_radius_m) = options.resolve()?;
        let mut digest = Digest256::new(0x713b_01d0_a2b3_c4d5);
        digest.mix_f64_pair_slice(src_lats_rad, src_lons_rad);
        digest.mix_f64_pair_slice(tgt_lats_rad, tgt_lons_rad);
        pick.mix_digest(&mut digest);
        weighting.mix_digest(&mut digest);
        let tol_m_bits = if tol_m == 0.0 { 0 } else { tol_m.to_bits() };
        let prune_eps_bits = if prune_eps == 0.0 {
            0
        } else {
            prune_eps.to_bits()
        };
        let planet_radius_bits = planet_radius_m.to_bits();
        digest.mix_u64(tol_m_bits);
        digest.mix_u64(u64::from(stable_ties));
        digest.mix_u64(prune_eps_bits);
        digest.mix_u64(planet_radius_bits);
        let lsm_adj_bits = if let Some(cfg) = lsm_weight {
            digest.mix_u64(1);
            cfg.mix_digest(&mut digest);
            Some(cfg.adjustment.to_bits())
        } else {
            digest.mix_u64(0);
            None
        };
        let key = KnnCacheKey {
            digest,
            n_src: src_lats_rad.len(),
            n_tgt: tgt_lats_rad.len(),
            pick,
            weighting,
            lsm_adj_bits,
            tol_m_bits,
            stable_ties,
            prune_eps_bits,
            planet_radius_bits,
        };
        self.cache.get_or_build_with_bytes(
            key,
            || {
                KnnPlan::build_with_options(
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    pick,
                    weighting,
                    lsm_weight,
                    options,
                )
            },
            KnnPlan::estimated_bytes,
        )
    }

    /// Evict all cached [`KnnPlan`] entries.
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

static GLOBAL_KNN_CACHE: OnceLock<KnnPlanCache> = OnceLock::new();

/// Access the process-wide [`KnnPlanCache`].
pub fn global_knn_cache() -> &'static KnnPlanCache {
    GLOBAL_KNN_CACHE.get_or_init(KnnPlanCache::new)
}

#[inline]
pub(crate) fn cached_knn_bytes() -> usize {
    GLOBAL_KNN_CACHE
        .get()
        .map_or(0, KnnPlanCache::total_bytes)
        .saturating_add(
            GLOBAL_RESTRUCTURE_CACHE
                .get()
                .map_or(0, RestructurePlanCache::total_bytes),
        )
}

/// Clear all cached KNN plans (also invoked by [`crate::clear_caches`]).
pub fn clear_knn_caches() {
    if let Some(cache) = GLOBAL_KNN_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_knn_cache_limit() {
    let cap = runtime_config::horizontal_plan_cache_size();
    let max_bytes = runtime_config::horizontal_cache_max_bytes();
    if let Some(cache) = GLOBAL_KNN_CACHE.get() {
        cache.set_limits(cap, max_bytes);
    }
    if let Some(cache) = GLOBAL_RESTRUCTURE_CACHE.get() {
        cache.set_limits(cap, max_bytes);
    }
}

#[derive(Debug, PartialEq, Eq)]
struct RestructureCacheKey {
    digest: Digest256,
    n_src: usize,
    n_tgt: usize,
    max_distance_bits: Option<u64>,
    planet_radius_bits: u64,
}

/// Thread-safe bounded-LRU cache for [`RestructurePlan`] instances (`MAX_CACHED_PLANS = 8`, compact ~80 B keys).
#[derive(Debug, Default)]
pub struct RestructurePlanCache {
    cache: BoundedLruCache<RestructureCacheKey, RestructurePlan>,
}

impl RestructurePlanCache {
    /// Create an empty bounded LRU Restructure plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached Restructure plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`RestructurePlan`] or build and insert a new one.
    pub fn get_or_build(
        &self,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        max_distance_m: Option<f64>,
    ) -> Result<Arc<RestructurePlan>> {
        self.get_or_build_with_radius(
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            max_distance_m,
            EARTH_RADIUS_M,
        )
    }

    /// Retrieve a cached [`RestructurePlan`] or build and insert a new one using `planet_radius_m`.
    pub fn get_or_build_with_radius(
        &self,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        max_distance_m: Option<f64>,
        planet_radius_m: f64,
    ) -> Result<Arc<RestructurePlan>> {
        if !planet_radius_m.is_finite() || planet_radius_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "RestructurePlan planet_radius_m must be finite and > 0, got {planet_radius_m}"
            )));
        }
        let max_distance_bits = max_distance_m.map(f64::to_bits);
        let planet_radius_bits = planet_radius_m.to_bits();
        let mut digest = Digest256::new(0x4a2c_8f91_3b7e_105d);
        digest.mix_f64_pair_slice(src_lats_rad, src_lons_rad);
        digest.mix_f64_pair_slice(tgt_lats_rad, tgt_lons_rad);
        match max_distance_bits {
            Some(bits) => {
                digest.mix_u64(1);
                digest.mix_u64(bits);
            }
            None => digest.mix_u64(0),
        }
        digest.mix_u64(planet_radius_bits);
        let key = RestructureCacheKey {
            digest,
            n_src: src_lats_rad.len(),
            n_tgt: tgt_lats_rad.len(),
            max_distance_bits,
            planet_radius_bits,
        };
        self.cache.get_or_build_with_bytes(
            key,
            || {
                RestructurePlan::build_with_radius(
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    max_distance_m,
                    planet_radius_m,
                )
            },
            RestructurePlan::estimated_bytes,
        )
    }

    /// Evict all cached [`RestructurePlan`] entries.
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

static GLOBAL_RESTRUCTURE_CACHE: OnceLock<RestructurePlanCache> = OnceLock::new();

/// Access the process-wide [`RestructurePlanCache`].
pub fn global_restructure_cache() -> &'static RestructurePlanCache {
    GLOBAL_RESTRUCTURE_CACHE.get_or_init(RestructurePlanCache::new)
}

/// Clear all cached Restructure plans (also invoked by [`crate::clear_caches`]).
pub fn clear_restructure_caches() {
    if let Some(cache) = GLOBAL_RESTRUCTURE_CACHE.get() {
        cache.clear();
    }
}

/// High-level single-field `MIR 1.30.2` KNN interpolation with cached plan reuse.
#[allow(clippy::too_many_arguments)]
pub fn apply_knn_single<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    pick: KnnPick,
    weighting: DistanceWeighting,
    lsm_weight: Option<&LsmWeightConfig>,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    apply_knn_single_with_options(
        values,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        pick,
        weighting,
        lsm_weight,
        src_mask,
        missing_mode,
        KnnOptions::default(),
    )
}

/// High-level single-field KNN interpolation with explicit [`KnnOptions`] and cached plan reuse.
#[allow(clippy::too_many_arguments)]
pub fn apply_knn_single_with_options<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    pick: KnnPick,
    weighting: DistanceWeighting,
    lsm_weight: Option<&LsmWeightConfig>,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    options: KnnOptions,
) -> Result<Vec<T>> {
    let plan = global_knn_cache().get_or_build_with_options(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        pick,
        weighting,
        lsm_weight,
        options,
    )?;
    plan.apply_single(values, src_mask, missing_mode)
}

/// High-level batched `MIR 1.30.2` KNN interpolation `(nfields, n_src) -> (nfields, n_tgt)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_knn_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    pick: KnnPick,
    weighting: DistanceWeighting,
    lsm_weight: Option<&LsmWeightConfig>,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    apply_knn_batch_with_options(
        values,
        nfields,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        pick,
        weighting,
        lsm_weight,
        src_mask,
        missing_mode,
        KnnOptions::default(),
    )
}

/// High-level batched KNN interpolation `(nfields, n_src) -> (nfields, n_tgt)` with explicit [`KnnOptions`].
#[allow(clippy::too_many_arguments)]
pub fn apply_knn_batch_with_options<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    pick: KnnPick,
    weighting: DistanceWeighting,
    lsm_weight: Option<&LsmWeightConfig>,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    options: KnnOptions,
) -> Result<Vec<T>> {
    let plan = global_knn_cache().get_or_build_with_options(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        pick,
        weighting,
        lsm_weight,
        options,
    )?;
    plan.apply_batch(values, nfields, src_mask, missing_mode)
}

/// High-level single-field `MIR#102` `Restructure` with cached plan reuse.
#[allow(clippy::too_many_arguments)]
pub fn apply_restructure_single<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&[bool]>,
    fill_value: f64,
) -> Result<Vec<T>> {
    apply_restructure_single_with_radius(
        values,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        max_distance_m,
        src_mask,
        fill_value,
        EARTH_RADIUS_M,
    )
}

/// High-level single-field `MIR#102` `Restructure` with an explicit sphere radius `planet_radius_m` \[m\].
#[allow(clippy::too_many_arguments)]
pub fn apply_restructure_single_with_radius<T: FullposFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&[bool]>,
    fill_value: f64,
    planet_radius_m: f64,
) -> Result<Vec<T>> {
    let plan = global_restructure_cache().get_or_build_with_radius(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        max_distance_m,
        planet_radius_m,
    )?;
    plan.apply_single(values, src_mask, fill_value)
}

/// High-level batched `MIR#102` `Restructure` `(nfields, n_src) -> (nfields, n_tgt)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_restructure_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&[bool]>,
    fill_value: f64,
) -> Result<Vec<T>> {
    apply_restructure_batch_with_radius(
        values,
        nfields,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        max_distance_m,
        src_mask,
        fill_value,
        EARTH_RADIUS_M,
    )
}

/// High-level batched `MIR#102` `Restructure` `(nfields, n_src) -> (nfields, n_tgt)` with an
/// explicit sphere radius `planet_radius_m` \[m\].
#[allow(clippy::too_many_arguments)]
pub fn apply_restructure_batch_with_radius<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&[bool]>,
    fill_value: f64,
    planet_radius_m: f64,
) -> Result<Vec<T>> {
    let plan = global_restructure_cache().get_or_build_with_radius(
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        max_distance_m,
        planet_radius_m,
    )?;
    plan.apply_batch(values, nfields, src_mask, fill_value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial::dist2_xyz;
    use core::f64::consts::PI;

    #[test]
    fn knn_every_weighting_formula_matches_direct_reference() {
        // 4 source points at distinct distances around target `(0°, 0°)`
        let src_lats_deg = [0.0_f64, 0.0, 2.0, -3.0, 10.0];
        let src_lons_deg = [1.0_f64, -1.5, 0.0, 0.5, 10.0];
        let src_lats: Vec<f64> = src_lats_deg.iter().map(|d| d.to_radians()).collect();
        let src_lons: Vec<f64> = src_lons_deg.iter().map(|d| d.to_radians()).collect();
        let tgt_lats = [0.0_f64];
        let tgt_lons = [0.0_f64];
        let vals = [10.0_f64, 20.0, 30.0, 40.0, 99.0];

        let q = latlon_to_unit_xyz(0.0, 0.0);
        let d2_u: Vec<f64> = (0..4)
            .map(|i| dist2_xyz(q, latlon_to_unit_xyz(src_lats[i], src_lons[i])))
            .collect();
        let d2_m2: Vec<f64> = d2_u
            .iter()
            .map(|&x| x * (EARTH_RADIUS_M * EARTH_RADIUS_M))
            .collect();
        let d_m: Vec<f64> = d2_m2.iter().map(|&x| x.sqrt()).collect();

        // 1. NearestNeighbour & NearestLowestIndex (uses zero-weight NearestMap fast path!)
        let p_nn = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NearestLowestIndex,
            DistanceWeighting::NearestNeighbour,
            None,
        )
        .unwrap();
        assert_eq!(p_nn.engine_name(), "nearest_map");
        assert_eq!(
            p_nn.apply_single(&vals, None, MissingValueMode::Renormalize)
                .unwrap(),
            vec![10.0]
        );

        // 2. InverseDistance (`1 / d`)
        let w_idw: Vec<f64> = d2_u.iter().map(|&x| 1.0 / x.sqrt()).collect();
        let s_idw: f64 = w_idw.iter().sum();
        let want_idw: f64 = w_idw
            .iter()
            .zip(&vals[..4])
            .map(|(w, v)| w * v)
            .sum::<f64>()
            / s_idw;
        let got_idw = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_idw - want_idw).abs() < 1.0e-13);

        // Exact-match shortcut on InverseDistance (`target == source[0]`)
        let got_exact = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[src_lats[0]],
            &[src_lons[0]],
            KnnPick::NClosest(4),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_exact - vals[0]).abs() < 1.0e-15);

        // 3. InverseDistanceSquared (`MIR`: `1 / (1 + d_m^2)`)
        let w_idw2: Vec<f64> = d2_m2.iter().map(|&x| 1.0 / (1.0 + x)).collect();
        let s_idw2: f64 = w_idw2.iter().sum();
        let want_idw2: f64 = w_idw2
            .iter()
            .zip(&vals[..4])
            .map(|(w, v)| w * v)
            .sum::<f64>()
            / s_idw2;
        let got_idw2 = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::InverseDistanceSquared,
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_idw2 - want_idw2).abs() < 1.0e-13);

        // 4. Shepard power = 2 (`MIR` `reciprocal`: `1 / d^2`)
        let w_rec: Vec<f64> = d2_u.iter().map(|&x| 1.0 / x).collect();
        let s_rec: f64 = w_rec.iter().sum();
        let want_rec: f64 = w_rec
            .iter()
            .zip(&vals[..4])
            .map(|(w, v)| w * v)
            .sum::<f64>()
            / s_rec;
        let got_rec = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::Shepard { power: 2.0 },
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_rec - want_rec).abs() < 1.0e-13);

        // 5. Gaussian (`sigma = 250 km`)
        let sigma = 250_000.0_f64;
        let w_g: Vec<f64> = d2_m2
            .iter()
            .map(|&x| (-x / (2.0 * sigma * sigma)).exp())
            .collect();
        let s_g: f64 = w_g.iter().sum();
        let want_g: f64 = w_g.iter().zip(&vals[..4]).map(|(w, v)| w * v).sum::<f64>() / s_g;
        let got_g = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::Gaussian { sigma_m: sigma },
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_g - want_g).abs() < 1.0e-13);

        // 6. Cressman (`radius = 300 km`, includes first 3 points inside 300 km, excludes 4th at ~338 km)
        let r_cress = 300_000.0_f64;
        let r2 = r_cress * r_cress;
        let w_c: Vec<f64> = d2_m2
            .iter()
            .map(|&x| if x < r2 { (r2 - x) / (r2 + x) } else { 0.0 })
            .collect();
        let s_c: f64 = w_c.iter().sum();
        let want_c: f64 = w_c.iter().zip(&vals[..4]).map(|(w, v)| w * v).sum::<f64>() / s_c;
        let got_c = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::cressman(r_cress),
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_c - want_c).abs() < 1.0e-13);

        // 7. ClimateFilter (`radius = 400 km`, `delta = 80 km`)
        let r_cf = 400_000.0_f64;
        let delta_cf = 80_000.0_f64;
        let half = 0.5 * r_cf;
        let w_cf: Vec<f64> = d_m
            .iter()
            .map(|&r| {
                if r < half - delta_cf {
                    1.0
                } else if r > half + delta_cf {
                    0.0
                } else {
                    0.5 + 0.5 * (FRAC_PI_2 * (r - half + delta_cf) / delta_cf).cos()
                }
            })
            .collect();
        let s_cf: f64 = w_cf.iter().sum();
        let want_cf: f64 = w_cf.iter().zip(&vals[..4]).map(|(w, v)| w * v).sum::<f64>() / s_cf;
        let got_cf = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::ClimateFilter {
                radius_m: r_cf,
                delta_m: delta_cf,
            },
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_cf - want_cf).abs() < 1.0e-13);

        // 8. NoWeighting (`1 / 4` exact arithmetic mean)
        let got_no = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap()
        .apply_single(&vals, None, MissingValueMode::Renormalize)
        .unwrap()[0];
        assert!((got_no - 25.0).abs() < 1.0e-14);
    }

    #[test]
    fn knn_pick_modes_exact_behavior() {
        // 4 points around equator + 4 equidistant points on ring at lat = 85° around North Pole
        let src_lats = [
            85.0_f64.to_radians(),
            85.0_f64.to_radians(),
            85.0_f64.to_radians(),
            85.0_f64.to_radians(),
            0.0,
            0.0,
        ];
        let src_lons = [
            0.0,
            90.0_f64.to_radians(),
            180.0_f64.to_radians(),
            270.0_f64.to_radians(),
            0.0,
            1.0_f64.to_radians(),
        ];
        let vals = [10.0_f64, 20.0, 30.0, 40.0, 100.0, 200.0];

        // NClosestOrNearest(1) at North Pole MUST expand to ALL 4 equidistant polar-ring points!
        let p_pole = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[90.0_f64.to_radians()],
            &[0.0],
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert_eq!(p_pole.nnz(), 4);
        let out_pole = p_pole
            .apply_single(&vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert!((out_pole[0] - 25.0).abs() < 1.0e-14);

        // NearestLowestIndex at North Pole MUST pick index 0 (lowest index among 4 equidistant points)
        let p_low = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[90.0_f64.to_radians()],
            &[0.0],
            KnnPick::NearestLowestIndex,
            DistanceWeighting::NearestNeighbour,
            None,
        )
        .unwrap();
        assert_eq!(
            p_low
                .apply_single(&vals, None, MissingValueMode::Renormalize)
                .unwrap(),
            vec![10.0]
        );

        // Distance { radius_m = 50 km } at `(0°, 0.5°)` finds 0 points (~55.6 km away) -> NaN
        let p_dist_empty = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[0.0],
            &[0.5_f64.to_radians()],
            KnnPick::Distance { radius_m: 50_000.0 },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert!(p_dist_empty
            .apply_single(&vals, None, MissingValueMode::Renormalize)
            .unwrap()[0]
            .is_nan());

        // DistanceOrNClosest { radius_m = 50 km, k = 2 } falls back to 2 closest (100 & 200 -> 150)
        let p_dor = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[0.0],
            &[0.5_f64.to_radians()],
            KnnPick::DistanceOrNClosest {
                radius_m: 50_000.0,
                k: 2,
            },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert!(
            (p_dor
                .apply_single(&vals, None, MissingValueMode::Renormalize)
                .unwrap()[0]
                - 150.0)
                .abs()
                < 1.0e-14
        );

        // DistanceAndNClosest { radius_m = 800 km, k = 2 } at North Pole caps 4 in-radius points to 2
        let p_dand = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[90.0_f64.to_radians()],
            &[0.0],
            KnnPick::DistanceAndNClosest {
                radius_m: 800_000.0,
                k: 2,
            },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert_eq!(p_dand.nnz(), 2);
    }

    #[test]
    fn knn_pseudo_laplace_exact_linear_reproduction_on_sphere_tangent_plane() {
        // Build a smooth spherical patch (6 x 6 grid around 30°N, 20°E) and verify PseudoLaplace
        // reproduces ANY 3D affine / tangent-plane linear function `f(x, y, z) = c0 + a*x + b*y + c*z`
        // to `< 1e-13`!
        let mut src_lats = Vec::new();
        let mut src_lons = Vec::new();
        for r in 0..8 {
            let la = (20.0 + 3.0 * (r as f64)).to_radians();
            for c in 0..8 {
                let lo = (10.0 + 3.0 * (c as f64)).to_radians();
                src_lats.push(la);
                src_lons.push(lo);
            }
        }
        let f_lin = |la: f64, lo: f64| -> f64 {
            let [x, y, z] = latlon_to_unit_xyz(la, lo);
            280.0 + 17.5 * x - 9.25 * y + 12.75 * z
        };
        let src_vals: Vec<f64> = src_lats
            .iter()
            .zip(&src_lons)
            .map(|(&la, &lo)| f_lin(la, lo))
            .collect();

        // Interior target points (including fine 0.05° offsets testing scale normalization!)
        let tgt_lats = [
            27.2_f64.to_radians(),
            31.4_f64.to_radians(),
            29.05_f64.to_radians(),
            33.7_f64.to_radians(),
        ];
        let tgt_lons = [
            17.3_f64.to_radians(),
            22.1_f64.to_radians(),
            19.05_f64.to_radians(),
            24.6_f64.to_radians(),
        ];

        let plan = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(6),
            DistanceWeighting::PseudoLaplace,
            None,
        )
        .unwrap();
        let out = plan
            .apply_single(&src_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        for i in 0..tgt_lats.len() {
            let exact = f_lin(tgt_lats[i], tgt_lons[i]);
            assert!(
                (out[i] - exact).abs() < 1.0e-12,
                "PseudoLaplace linear reproduction drift at {i}: got={} vs exact={exact} (err={:.3e})",
                out[i],
                (out[i] - exact).abs()
            );
        }

        // Coplanar off-target stencils (`1 + L·D_j == 0` identically) MUST fall back cleanly to
        // nearest neighbor instead of dividing `1e-14 / 1e-14` cancellation noise:
        // Case A: O320 northernmost latitude ring (`lat = 89.7848769°N`, 20 points, `z = const`)
        // with targets at `(89.9°, 8.0°)` (unambiguous nearest = idx 0 -> 1.0) and `(89.9°, 9.0°)`
        // (exact symmetric midpoint between idx 0 and idx 1 -> 1.0 or 2.0, never `0/0` blowup!).
        let o320_lat = 89.784_876_9_f64.to_radians();
        let ring_lats = vec![o320_lat; 20];
        let ring_lons: Vec<f64> = (0..20).map(|c| (c as f64 * 18.0).to_radians()).collect();
        let ring_vals: Vec<f64> = (0..20).map(|c| (c + 1) as f64).collect();
        let p_ring = KnnPlan::build(
            &ring_lats,
            &ring_lons,
            &[89.9_f64.to_radians(), 89.9_f64.to_radians()],
            &[8.0_f64.to_radians(), 9.0_f64.to_radians()],
            KnnPick::NClosest(4),
            DistanceWeighting::PseudoLaplace,
            None,
        )
        .unwrap();
        assert_eq!(p_ring.engine_name(), "nearest_map");
        let out_ring = p_ring
            .apply_single(&ring_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert_eq!(out_ring[0], 1.0);
        assert!(out_ring[1] == 1.0 || out_ring[1] == 2.0);

        // Case B: 4 coplanar equatorial points (`z = 0`) with off-equator target `(0.5°, 1.6°)`
        let eq_lats = [0.0_f64; 4];
        let eq_lons = [
            0.0_f64.to_radians(),
            1.0_f64.to_radians(),
            2.0_f64.to_radians(),
            3.0_f64.to_radians(),
        ];
        let eq_vals = [10.0_f64, 20.0, 30.0, 40.0];
        let p_eq = KnnPlan::build(
            &eq_lats,
            &eq_lons,
            &[0.5_f64.to_radians()],
            &[1.6_f64.to_radians()],
            KnnPick::NClosest(4),
            DistanceWeighting::PseudoLaplace,
            None,
        )
        .unwrap();
        assert_eq!(p_eq.engine_name(), "nearest_map");
        let out_eq = p_eq
            .apply_single(&eq_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert_eq!(out_eq, vec![30.0]);

        // Case C: Tilted 0.01° regular lat-lon 4-corner isosceles trapezoid at 45°N, 30°E
        // (all 4 corners are coplanar in 3D with O(1/Δ) component cancellation -> nearest fallback!)
        let ll_lats = [
            45.00_f64.to_radians(),
            45.00_f64.to_radians(),
            45.01_f64.to_radians(),
            45.01_f64.to_radians(),
        ];
        let ll_lons = [
            30.00_f64.to_radians(),
            30.01_f64.to_radians(),
            30.00_f64.to_radians(),
            30.01_f64.to_radians(),
        ];
        let ll_vals = [100.0_f64, 200.0, 300.0, 400.0];
        let p_ll = KnnPlan::build(
            &ll_lats,
            &ll_lons,
            &[45.002_f64.to_radians()],
            &[30.003_f64.to_radians()],
            KnnPick::NClosest(4),
            DistanceWeighting::PseudoLaplace,
            None,
        )
        .unwrap();
        assert_eq!(p_ll.engine_name(), "nearest_map");
        let out_ll = p_ll
            .apply_single(&ll_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert_eq!(out_ll, vec![100.0]);
    }

    #[test]
    fn knn_coastal_lsm_mask_separation_and_fallback() {
        // 4 source points around a coastline:
        // idx 0: (0°, 0.5°) sea (false), val=10
        // idx 1: (0°, -0.5°) sea (false), val=20  (equidistant to idx 0 from target 0!)
        // idx 2: (1.0°, 0.0°) land (true), val=100
        // idx 3: (-1.0°, 0.0°) land (true), val=200 (equidistant to idx 2 from target 0!)
        let src_lats = [0.0_f64, 0.0, 1.0_f64.to_radians(), (-1.0_f64).to_radians()];
        let src_lons = [0.5_f64.to_radians(), (-0.5_f64).to_radians(), 0.0, 0.0];
        let src_vals = [10.0_f64, 20.0, 100.0, 200.0];

        // Target 0 at (0°, 0°): LAND (true) -> should pick land points (idx 2/3), NOT closer sea points (idx 0/1)!
        // Target 1 at (0°, 0°): SEA (false) -> should pick sea points (idx 0/1).
        let tgt_lats = [0.0, 0.0];
        let tgt_lons = [0.0, 0.0];

        // 1. NearestLsmLowestIndex: Target 0 (land) -> idx 2 (100.0, lowest index among equidistant land pts);
        //    Target 1 (sea) -> idx 0 (10.0, lowest index among equidistant sea pts).
        let lsm_cfg = LsmWeightConfig::new(vec![false, false, true, true], vec![true, false]);
        let p_nlsm = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NearestLsmLowestIndex,
            Some(&lsm_cfg),
        )
        .unwrap();
        assert_eq!(p_nlsm.engine_name(), "nearest_map");
        assert_eq!(
            p_nlsm
                .apply_single(&src_vals, None, MissingValueMode::Renormalize)
                .unwrap(),
            vec![100.0, 10.0]
        );

        // 2. Hard coastal adjustment = 0.0 with NoWeighting:
        //    Target 0 (land) gets exact mean of land points (100+200)/2 = 150.0 (ZERO sea bleed!)
        //    Target 1 (sea) gets exact mean of sea points (10+20)/2 = 15.0 (ZERO land bleed!)
        let hard_lsm = LsmWeightConfig {
            src_lsm: vec![false, false, true, true],
            tgt_lsm: vec![true, false],
            adjustment: 0.0,
        };
        let p_hard = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            Some(&hard_lsm),
        )
        .unwrap();
        let out_hard = p_hard
            .apply_single(&src_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert!((out_hard[0] - 150.0).abs() < 1.0e-14);
        assert!((out_hard[1] - 15.0).abs() < 1.0e-14);

        // 3. Soft MIR default adjustment = 0.2 with NoWeighting:
        //    Target 0 (land): weights [0.2, 0.2, 1.0, 1.0] / 2.4 -> (2 + 4 + 100 + 200) / 2.4 = 127.5
        let p_soft = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            Some(&lsm_cfg),
        )
        .unwrap();
        let out_soft = p_soft
            .apply_single(&src_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert!((out_soft[0] - 306.0 / 2.4).abs() < 1.0e-13);

        // 4. All-opposite-mask fallback (isolated island target with all-sea source points):
        //    MUST fall back cleanly to unadjusted weights (NOT 0.0 or NaN)!
        let all_sea_lsm = LsmWeightConfig {
            src_lsm: vec![false, false, false, false],
            tgt_lsm: vec![true],
            adjustment: 0.0,
        };
        let p_fb = KnnPlan::build(
            &src_lats,
            &src_lons,
            &[0.0],
            &[0.0],
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            Some(&all_sea_lsm),
        )
        .unwrap();
        let out_fb = p_fb
            .apply_single(&src_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert!((out_fb[0] - 82.5).abs() < 1.0e-14);
    }

    #[test]
    fn knn_missing_value_modes_and_f32_batch_parity() {
        let src_lats = [0.0_f64, 0.0, 0.0];
        let src_lons = [
            0.5_f64.to_radians(),
            1.0_f64.to_radians(),
            2.0_f64.to_radians(),
        ];
        let tgt_lats = [0.0];
        let tgt_lons = [0.0];

        let plan = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(3),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap();

        // Case A: heaviest neighbor (idx 0, closest) is NaN; idx 1 = 10, idx 2 = 20
        let vals_heavy_nan = [f64::NAN, 10.0, 20.0];
        assert!(plan
            .apply_single(&vals_heavy_nan, None, MissingValueMode::MissingIfAny)
            .unwrap()[0]
            .is_nan());
        assert!(plan
            .apply_single(&vals_heavy_nan, None, MissingValueMode::MissingIfHeaviest)
            .unwrap()[0]
            .is_nan());
        let renorm = plan
            .apply_single(&vals_heavy_nan, None, MissingValueMode::Renormalize)
            .unwrap()[0];
        let all_mode = plan
            .apply_single(&vals_heavy_nan, None, MissingValueMode::MissingIfAll)
            .unwrap()[0];
        assert!(renorm.is_finite() && (renorm - all_mode).abs() < 1.0e-15);
        assert!(renorm > 10.0 && renorm < 15.0);

        // Case B: lighter neighbor (idx 2, farthest) is NaN -> MissingIfHeaviest renormalizes!
        let vals_light_nan = [100.0, 200.0, f64::NAN];
        assert!(plan
            .apply_single(&vals_light_nan, None, MissingValueMode::MissingIfAny)
            .unwrap()[0]
            .is_nan());
        let heavy_ok = plan
            .apply_single(&vals_light_nan, None, MissingValueMode::MissingIfHeaviest)
            .unwrap()[0];
        let renorm_ok = plan
            .apply_single(&vals_light_nan, None, MissingValueMode::Renormalize)
            .unwrap()[0];
        assert!((heavy_ok - renorm_ok).abs() < 1.0e-15);

        // Case C: all NaN -> NaN in every mode
        let all_nan = [f64::NAN; 3];
        for mode in [
            MissingValueMode::Renormalize,
            MissingValueMode::MissingIfAny,
            MissingValueMode::MissingIfHeaviest,
            MissingValueMode::MissingIfAll,
        ] {
            assert!(plan.apply_single(&all_nan, None, mode).unwrap()[0].is_nan());
        }

        // Case D: Heaviest snaps unconditionally to heaviest neighbor (even when all finite!)
        let all_finite = [10.0_f64, 20.0, 30.0];
        let h_fin = plan
            .apply_single(&all_finite, None, MissingValueMode::Heaviest)
            .unwrap()[0];
        assert!((h_fin - 10.0).abs() < 1.0e-15);
        assert!(plan
            .apply_single(&vals_heavy_nan, None, MissingValueMode::Heaviest)
            .unwrap()[0]
            .is_nan());
        let h_light_nan = plan
            .apply_single(&vals_light_nan, None, MissingValueMode::Heaviest)
            .unwrap()[0];
        assert!((h_light_nan - 100.0).abs() < 1.0e-15);

        // Native f32 vs f64 multi-field batch parity
        let batch_f64 = vec![10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0];
        let batch_f32: Vec<f32> = batch_f64.iter().map(|&v| v as f32).collect();
        let out64 = plan
            .apply_batch(&batch_f64, 2, None, MissingValueMode::Renormalize)
            .unwrap();
        let out32 = plan
            .apply_batch(&batch_f32, 2, None, MissingValueMode::Renormalize)
            .unwrap();
        for i in 0..2 {
            assert!((out64[i] - f64::from(out32[i])).abs() < 1.0e-5);
        }
    }

    #[test]
    fn restructure_first_source_wins_collisions_max_distance_and_batch_f32() {
        // Regular 5x6 target grid (30 points)
        let mut tgt_lats = Vec::new();
        let mut tgt_lons = Vec::new();
        for r in 0..5 {
            let la = (40.0 - 20.0 * (r as f64)).to_radians();
            for c in 0..6 {
                let lo = (60.0 * (c as f64)).to_radians();
                tgt_lats.push(la);
                tgt_lons.push(lo);
            }
        }

        // 4 source observations:
        // s=0 near tgt(r=0, c=0) = idx 0 (val=11.0)
        // s=1 ALSO near tgt idx 0 (COLLISION -> ignored, s=0 wins!) (val=999.0)
        // s=2 near tgt(r=2, c=3) = idx 15 (val=22.0)
        // s=3 far from all targets (~15° away > 500 km) (val=33.0)
        let src_lats = [
            40.1_f64.to_radians(),
            39.9_f64.to_radians(),
            0.05_f64.to_radians(),
            15.0_f64.to_radians(),
        ];
        let src_lons = [
            0.1_f64.to_radians(),
            (-0.1_f64).to_radians(),
            180.05_f64.to_radians(),
            30.0_f64.to_radians(),
        ];

        // With max_distance_m = 500 km: s=0 hits idx 0, s=1 collides on idx 0, s=2 hits idx 15, s=3 skipped!
        let plan =
            RestructurePlan::build(&src_lats, &src_lons, &tgt_lats, &tgt_lons, Some(500_000.0))
                .unwrap();
        assert_eq!(plan.hit_count(), 2);
        assert_eq!(plan.collision_count(), 1);
        assert_eq!(plan.skipped_distance_count(), 1);

        let vals = [11.0_f64, 999.0, 22.0, 33.0];
        let out = plan.apply_single(&vals, None, f64::NAN).unwrap();
        assert_eq!(out.len(), 30);
        assert_eq!(out[0], 11.0); // first source won!
        assert_eq!(out[15], 22.0);
        for (i, &v) in out.iter().enumerate() {
            if i != 0 && i != 15 {
                assert!(v.is_nan(), "expected NaN at unhit target {i}, got {v}");
            }
        }

        // Custom fill value + batch f32 parity
        let batch_f64 = vec![11.0_f64, 999.0, 22.0, 33.0, -5.0, 888.0, -7.5, 44.0];
        let batch_f32: Vec<f32> = batch_f64.iter().map(|&v| v as f32).collect();
        let b64 = plan.apply_batch(&batch_f64, 2, None, -9999.0).unwrap();
        let b32 = plan.apply_batch(&batch_f32, 2, None, -9999.0).unwrap();
        assert_eq!(b64[0], 11.0);
        assert_eq!(b64[15], 22.0);
        assert_eq!(b64[1], -9999.0);
        assert_eq!(b64[30], -5.0);
        assert_eq!(b64[45], -7.5);
        for i in 0..60 {
            assert_eq!(b64[i], f64::from(b32[i]));
        }

        // Cache reuse via high-level API
        let cached = apply_restructure_single(
            &vals,
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            Some(500_000.0),
            None,
            f64::NAN,
        )
        .unwrap();
        assert_eq!(cached[0], 11.0);
        assert_eq!(cached[15], 22.0);
        assert!(!global_restructure_cache().is_empty());

        // Verify prime-meridian seam handling (`0°` vs `360°`)
        let seam_out = apply_restructure_single(
            &[77.0_f64],
            &[0.0],
            &[2.0 * PI - 0.001],
            &[0.0],
            &[0.0],
            Some(50_000.0),
            None,
            f64::NAN,
        )
        .unwrap();
        assert_eq!(seam_out, vec![77.0]);
    }

    #[test]
    fn knn_uniform_csr_exact_parity_all_missing_modes_lsm_promotion_and_extreme_shepard() {
        let src_lats = [0.0_f64, 0.0, 0.0, 0.0];
        let src_lons = [
            0.5_f64.to_radians(),
            1.0_f64.to_radians(),
            1.5_f64.to_radians(),
            2.0_f64.to_radians(),
        ];
        let tgt_lats = [0.0];
        let tgt_lons = [0.0];

        // 1. Unmasked NoWeighting & Shepard{power:0} use zero-weight `uniform_csr`
        let p_uni = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert_eq!(p_uni.engine_name(), "uniform_csr");
        assert_eq!(p_uni.nnz(), 4);

        let p_s0 = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::Shepard { power: 0.0 },
            None,
        )
        .unwrap();
        assert_eq!(p_s0.engine_name(), "uniform_csr");

        // All 4 MissingValueMode variants on UniformCsr:
        // Case A: closest (offset 0, first equal weight) is NaN -> MissingIfHeaviest == NaN!
        let v_first_nan = [f64::NAN, 10.0, 20.0, 30.0];
        assert!(p_uni
            .apply_single(&v_first_nan, None, MissingValueMode::MissingIfAny)
            .unwrap()[0]
            .is_nan());
        assert!(p_uni
            .apply_single(&v_first_nan, None, MissingValueMode::MissingIfHeaviest)
            .unwrap()[0]
            .is_nan());
        let v_renorm = p_uni
            .apply_single(&v_first_nan, None, MissingValueMode::Renormalize)
            .unwrap()[0];
        let v_all = p_uni
            .apply_single(&v_first_nan, None, MissingValueMode::MissingIfAll)
            .unwrap()[0];
        assert!((v_renorm - 20.0).abs() < 1.0e-14);
        assert!((v_all - 20.0).abs() < 1.0e-14);

        // Case B: offset 2 is NaN (offset 0 valid) -> MissingIfHeaviest renormalizes to (10+20+40)/3!
        let v_third_nan = [10.0, 20.0, f64::NAN, 40.0];
        assert!(p_uni
            .apply_single(&v_third_nan, None, MissingValueMode::MissingIfAny)
            .unwrap()[0]
            .is_nan());
        let v_heav_ok = p_uni
            .apply_single(&v_third_nan, None, MissingValueMode::MissingIfHeaviest)
            .unwrap()[0];
        assert!((v_heav_ok - 70.0 / 3.0).abs() < 1.0e-14);

        // Heaviest on UniformCsr picks offset 0 (nearest neighbor) unconditionally
        assert!(
            (p_uni
                .apply_single(&v_third_nan, None, MissingValueMode::Heaviest)
                .unwrap()[0]
                - 10.0)
                .abs()
                < 1.0e-14
        );
        assert!(p_uni
            .apply_single(&v_first_nan, None, MissingValueMode::Heaviest)
            .unwrap()[0]
            .is_nan());

        // Case C: all-valid batch f32 vs f64 parity
        let b64 = [1.0_f64, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
        let o64 = p_uni
            .apply_batch(&b64, 2, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        let o32 = p_uni
            .apply_batch(&b32, 2, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        assert!((o64[0] - 2.5).abs() < 1.0e-14 && (o64[1] - 25.0).abs() < 1.0e-14);
        assert!(
            (f64::from(o32[0]) - 2.5).abs() < 1.0e-6 && (f64::from(o32[1]) - 25.0).abs() < 1.0e-5
        );

        // 2. LSM configured with zero coastal mismatches auto-promotes to `uniform_csr` (saves 67% RAM!)
        let ocean_only_lsm = LsmWeightConfig::new(vec![false; 4], vec![false]);
        let p_lsm_uni = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            Some(&ocean_only_lsm),
        )
        .unwrap();
        assert_eq!(p_lsm_uni.engine_name(), "uniform_csr");

        // 3. Extreme Shepard power overflow fallback (tiny non-zero d2, power = 100.0 -> no NaN!)
        let tiny_lons = [1.0e-8_f64, 2.0e-8, 3.0e-8, 4.0e-8];
        let p_extreme = KnnPlan::build(
            &src_lats,
            &tiny_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::Shepard { power: 100.0 },
            None,
        )
        .unwrap();
        let out_ext = p_extreme
            .apply_single(
                &[10.0, 20.0, 30.0, 40.0],
                None,
                MissingValueMode::Renormalize,
            )
            .unwrap()[0];
        assert!(out_ext.is_finite() && (out_ext - 10.0).abs() < 1.0e-12);
    }

    #[test]
    fn knn_and_restructure_caches_lru_eviction_and_clear() {
        let _cfg_guard = crate::plan::RUNTIME_CONFIG_TEST_LOCK
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let knn_cache = KnnPlanCache::new();
        let rest_cache = RestructurePlanCache::new();
        assert!(knn_cache.is_empty() && rest_cache.is_empty());

        let src_lats = [0.0_f64, 0.1, 0.2];
        let src_lons = [0.0_f64, 0.1, 0.2];
        let tgt_lats = [0.05_f64, 0.15];
        let tgt_lons = [0.05_f64, 0.15];

        // Insert MAX_CACHED_PLANS + 3 distinct entries -> bounded strictly at MAX_CACHED_PLANS
        let first_plan = knn_cache
            .get_or_build(
                &src_lats,
                &src_lons,
                &tgt_lats,
                &tgt_lons,
                KnnPick::NClosest(2),
                DistanceWeighting::Shepard { power: 1.0 },
                None,
            )
            .unwrap();
        for i in 1..=(MAX_CACHED_PLANS + 2) {
            let p = knn_cache
                .get_or_build(
                    &src_lats,
                    &src_lons,
                    &tgt_lats,
                    &tgt_lons,
                    KnnPick::NClosest(2),
                    DistanceWeighting::Shepard {
                        power: 1.0 + i as f64,
                    },
                    None,
                )
                .unwrap();
            assert_eq!(p.n_tgt, 2);
            // Keep first_plan hot on step 1 to exercise LRU touch
            if i == 1 {
                let hit = knn_cache
                    .get_or_build(
                        &src_lats,
                        &src_lons,
                        &tgt_lats,
                        &tgt_lons,
                        KnnPick::NClosest(2),
                        DistanceWeighting::Shepard { power: 1.0 },
                        None,
                    )
                    .unwrap();
                assert!(Arc::ptr_eq(&first_plan, &hit));
            }
        }
        assert_eq!(knn_cache.len(), MAX_CACHED_PLANS);
        knn_cache.clear();
        assert!(knn_cache.is_empty());

        for i in 0..(MAX_CACHED_PLANS + 3) {
            let _ = rest_cache
                .get_or_build(
                    &src_lats,
                    &src_lons,
                    &tgt_lats,
                    &tgt_lons,
                    Some(100_000.0 + i as f64 * 10_000.0),
                )
                .unwrap();
        }
        assert_eq!(rest_cache.len(), MAX_CACHED_PLANS);
        rest_cache.clear();
        assert!(rest_cache.is_empty());
    }

    #[test]
    fn knn_and_restructure_parallel_paths_exact_on_synthetic_grid() {
        // Synthetic grid > PAR_WORK_THRESHOLD (128 x 136 = 17_408 pts) exercising parallel build
        // and parallel apply across NearestMap, UniformCsr, SparseCsr, and RestructurePlan.
        let nlat = 128_usize;
        let nlon = 136_usize;
        let n = nlat * nlon;
        let mut lats = Vec::with_capacity(n);
        let mut lons = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for r in 0..nlat {
            let la = (0.5 - (r as f64 + 0.5) / (nlat as f64)) * PI;
            for c in 0..nlon {
                let lo = (c as f64) * (2.0 * PI / (nlon as f64));
                lats.push(la);
                lons.push(lo);
                vals.push(280.0 + 10.0 * la.sin() + 5.0 * lo.cos());
            }
        }
        let tree = SphereKdTree::build(&lats, &lons).unwrap();

        // 1. Parallel NearestMap identity check
        let p_nn = KnnPlan::build_with_tree(
            &tree,
            &lats,
            &lons,
            KnnPick::NearestLowestIndex,
            DistanceWeighting::NearestNeighbour,
            None,
        )
        .unwrap();
        assert_eq!(p_nn.engine_name(), "nearest_map");
        let out_nn = p_nn
            .apply_single(&vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert_eq!(out_nn, vals);

        // 2. Parallel UniformCsr on constant field = exact constant
        let const_vals = vec![42.25_f64; n];
        let p_uni = KnnPlan::build_with_tree(
            &tree,
            &lats,
            &lons,
            KnnPick::NClosest(4),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert_eq!(p_uni.engine_name(), "uniform_csr");
        let out_uni = p_uni
            .apply_single(&const_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        for &v in &out_uni {
            assert!((v - 42.25).abs() < 1.0e-13);
        }

        // 3. Parallel SparseCsr (InverseDistance) exact-match recovery on coincident grid
        let p_idw = KnnPlan::build_with_tree(
            &tree,
            &lats,
            &lons,
            KnnPick::NClosest(4),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap();
        // Every target coincides with a source point -> InverseDistance exact-match shortcut emits
        // unit single-entry rows -> auto-promotes to NearestMap!
        assert_eq!(p_idw.engine_name(), "nearest_map");
        let out_idw = p_idw
            .apply_single(&vals, None, MissingValueMode::Renormalize)
            .unwrap();
        assert_eq!(out_idw, vals);

        // Shifted targets -> genuine parallel SparseCsr with constant preservation
        let shifted_lons: Vec<f64> = lons.iter().map(|&lo| lo + 0.005).collect();
        let p_idw_shift = KnnPlan::build_with_tree(
            &tree,
            &lats,
            &shifted_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap();
        assert_eq!(p_idw_shift.engine_name(), "sparse_csr");
        let out_shift = p_idw_shift
            .apply_single(&const_vals, None, MissingValueMode::Renormalize)
            .unwrap();
        for &v in &out_shift {
            assert!((v - 42.25).abs() < 1.0e-13);
        }

        // 4. Parallel RestructurePlan identity check
        let p_rest = RestructurePlan::build_with_target_tree(&lats, &lons, &tree, None).unwrap();
        assert_eq!(p_rest.hit_count(), n);
        assert_eq!(p_rest.collision_count(), 0);
        let out_rest = p_rest.apply_single(&vals, None, f64::NAN).unwrap();
        assert_eq!(out_rest, vals);

        // 5. Digest256 4-lane ILP pair-slice single-bit & swap sensitivity
        let mut d_base = Digest256::new(0x1234);
        d_base.mix_f64_pair_slice(&lats[..17], &lons[..17]);
        let mut lats_flip = lats[..17].to_vec();
        lats_flip[11] = f64::from_bits(lats_flip[11].to_bits() ^ 1);
        let mut d_flip = Digest256::new(0x1234);
        d_flip.mix_f64_pair_slice(&lats_flip, &lons[..17]);
        assert_ne!(d_base, d_flip);
        let mut d_swap = Digest256::new(0x1234);
        d_swap.mix_f64_pair_slice(&lons[..17], &lats[..17]);
        assert_ne!(d_base, d_swap);

        // 6. IEEE-754 cold fallback triggers on ±Inf as well as NaN without affecting finite rows
        let mut vals_inf = const_vals.clone();
        vals_inf[0] = f64::INFINITY;
        vals_inf[1] = f64::NEG_INFINITY;
        let out_uni_inf = p_uni
            .apply_single(&vals_inf, None, MissingValueMode::Renormalize)
            .unwrap();
        let out_csr_inf = p_idw_shift
            .apply_single(&vals_inf, None, MissingValueMode::Renormalize)
            .unwrap();
        // Rows far from indices 0,1 stay exact 42.25 via hot fast path; rows touching 0,1 renormalize cleanly!
        assert!((out_uni_inf[n / 2] - 42.25).abs() < 1.0e-13);
        assert!((out_csr_inf[n / 2] - 42.25).abs() < 1.0e-13);
        assert!((out_uni_inf[0] - 42.25).abs() < 1.0e-13);
        assert!((out_csr_inf[0] - 42.25).abs() < 1.0e-13);
    }

    #[test]
    fn test_n_closest_or_nearest_linear_tie_tolerance_100km() {
        // At ~100 km spacing (~0.9 deg on equator) with default 1.0 m tie tolerance:
        // - 0.5 m diff triggers tie expansion (average 10.0 and 20.0 -> 15.0)
        // - 1.5 m point does NOT get pulled in when near=100 km, far=near+0.8 m (radius=near+1.0 m)
        // - 2.0 m diff does NOT trigger tie expansion (picks only nearest 10.0)
        let d0_rad = 100_000.0_f64 / EARTH_RADIUS_M;
        let d_05_rad = 100_000.5_f64 / EARTH_RADIUS_M;
        let d_20_rad = 100_002.0_f64 / EARTH_RADIUS_M;
        let tlat = [0.0_f64];
        let tlon = [0.0_f64];

        let slat_tie = [0.0_f64, 0.0_f64];
        let slon_tie = [-d0_rad, d_05_rad];
        let plan_tie = KnnPlan::build(
            &slat_tie,
            &slon_tie,
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_tie = plan_tie
            .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfAll)
            .unwrap();
        assert!((out_tie[0] - 15.0).abs() < 1.0e-12, "got {}", out_tie[0]);

        // Search radius must be near + tol (1.0 m), NOT far + tol (1.8 m):
        // 3rd point at +1.5 m from near (0.7 m past +0.8 m) must be excluded.
        let slat_rad_lim = [0.0_f64, 0.0_f64, 0.0_f64];
        let slon_rad_lim = [
            -d0_rad,
            100_000.8_f64 / EARTH_RADIUS_M,
            100_001.5_f64 / EARTH_RADIUS_M,
        ];
        // Displace 3rd point slightly in lat so it doesn't collide with 2nd
        let slat_rad_lim = [slat_rad_lim[0], slat_rad_lim[1], 1.0e-5];
        let plan_lim = KnnPlan::build(
            &slat_rad_lim,
            &slon_rad_lim,
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_lim = plan_lim
            .apply_single(
                &[10.0_f64, 20.0, 1000.0],
                None,
                MissingValueMode::MissingIfAll,
            )
            .unwrap();
        assert!(
            (out_lim[0] - 15.0).abs() < 1.0e-12,
            "3rd point at +1.5 m leaked into near+1.0m radius: got {}",
            out_lim[0]
        );

        let slat_notie = [0.0_f64, 0.0_f64];
        let slon_notie = [-d0_rad, d_20_rad];
        let plan_notie = KnnPlan::build(
            &slat_notie,
            &slon_notie,
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_notie = plan_notie
            .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfAll)
            .unwrap();
        assert!(
            (out_notie[0] - 10.0).abs() < 1.0e-12,
            "got {}",
            out_notie[0]
        );
    }

    #[test]
    fn test_n_closest_or_nearest_coincident_zero_and_10000km_boundary() {
        let tlat = [0.0_f64];
        let tlon = [0.0_f64];
        let chord_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();

        // 1. d0_sq == 0.0 (source 0 coincides with query point)
        let plan_zero_tie = KnnPlan::build(
            &[0.0, 0.0],
            &[0.0, chord_lon(1.0 - 1.0e-12)],
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_zero_tie = plan_zero_tie
            .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfAll)
            .unwrap();
        assert!(
            (out_zero_tie[0] - 15.0).abs() < 1.0e-12,
            "d0_sq == 0 tie missed: got {}",
            out_zero_tie[0]
        );

        let plan_zero_notie = KnnPlan::build(
            &[0.0, 0.0],
            &[0.0, chord_lon(1.5)],
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_zero_notie = plan_zero_notie
            .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfAll)
            .unwrap();
        assert!(
            (out_zero_notie[0] - 10.0).abs() < 1.0e-12,
            "d0_sq == 0 non-tie false positive: got {}",
            out_zero_notie[0]
        );

        // 2. Large separation (~10,000 km, d0_sq > 1) near-tie within 1.0 m vs 1.5 m
        let d_10000km = 10_000_000.0_f64;
        let plan_far_tie = KnnPlan::build(
            &[0.0, 0.0],
            &[-chord_lon(d_10000km), chord_lon(d_10000km + 0.999_999)],
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_far_tie = plan_far_tie
            .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfAll)
            .unwrap();
        assert!(
            (out_far_tie[0] - 15.0).abs() < 1.0e-12,
            "10,000 km near-tie missed: got {}",
            out_far_tie[0]
        );

        let plan_far_notie = KnnPlan::build(
            &[0.0, 0.0],
            &[-chord_lon(d_10000km), chord_lon(d_10000km + 1.5)],
            &tlat,
            &tlon,
            KnnPick::NClosestOrNearest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let out_far_notie = plan_far_notie
            .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfAll)
            .unwrap();
        assert!(
            (out_far_notie[0] - 10.0).abs() < 1.0e-12,
            "10,000 km non-tie false positive: got {}",
            out_far_notie[0]
        );
    }

    #[test]
    fn knn_cressman_fallback_sampling_and_stable_ties() {
        let chord_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        let s_lats = [0.0, 0.0];
        let s_lons = [chord_lon(50_000.0), chord_lon(60_000.0)];
        let t_lats = [0.0];
        let t_lons = [0.0];
        let vals = [12.5_f64, 99.0];

        // Cressman fallback_nearest true (default) vs false when target lies outside radius.
        let plan_fb = KnnPlan::build(
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            KnnPick::NClosest(2),
            DistanceWeighting::cressman(1_000.0),
            None,
        )
        .unwrap();
        let out_fb = plan_fb
            .apply_single(&vals, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        assert_eq!(out_fb[0], 12.5);

        let plan_strict = KnnPlan::build(
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            KnnPick::NClosest(2),
            DistanceWeighting::cressman_strict(1_000.0),
            None,
        )
        .unwrap();
        let out_strict = plan_strict
            .apply_single(&vals, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        assert!(out_strict[0].is_nan());

        // Stable ties vs legacy tie order within distance_tolerance_m = 1.0 m.
        let tie_lats = [0.0, 0.0];
        let tie_lons = [chord_lon(10_000.5), chord_lon(10_000.0)];
        let cache = KnnPlanCache::new();
        let p_stable = cache
            .get_or_build_with_options(
                &tie_lats,
                &tie_lons,
                &t_lats,
                &t_lons,
                KnnPick::NearestLowestIndex,
                DistanceWeighting::NearestNeighbour,
                None,
                KnnOptions {
                    distance_tolerance_m: Some(1.0),
                    stable_ties: true,
                    weight_prune_epsilon: None,
                    ..KnnOptions::default()
                },
            )
            .unwrap();
        let p_legacy = cache
            .get_or_build_with_options(
                &tie_lats,
                &tie_lons,
                &t_lats,
                &t_lons,
                KnnPick::NearestLowestIndex,
                DistanceWeighting::NearestNeighbour,
                None,
                KnnOptions {
                    distance_tolerance_m: Some(1.0),
                    stable_ties: false,
                    weight_prune_epsilon: None,
                    ..KnnOptions::default()
                },
            )
            .unwrap();
        assert!(!Arc::ptr_eq(&p_stable, &p_legacy));
        assert_eq!(
            p_stable
                .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfHeaviest)
                .unwrap()[0],
            10.0
        );
        assert_eq!(
            p_legacy
                .apply_single(&[10.0_f64, 20.0], None, MissingValueMode::MissingIfHeaviest)
                .unwrap()[0],
            20.0
        );

        // Sample & SortedSample determinism and subset consistency.
        let n_ring = 8_usize;
        let ring_lats = vec![0.0_f64; n_ring];
        let ring_lons: Vec<f64> = (0..n_ring)
            .map(|i| chord_lon(1_000.0 * (i + 1) as f64))
            .collect();
        let p_sample = KnnPlan::build(
            &ring_lats,
            &ring_lons,
            &t_lats,
            &t_lons,
            KnnPick::Sample {
                radius_m: 100_000.0,
                k: 3,
            },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let p_sorted = KnnPlan::build(
            &ring_lats,
            &ring_lons,
            &t_lats,
            &t_lons,
            KnnPick::SortedSample {
                radius_m: 100_000.0,
                k: 3,
            },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let csr_s = p_sample.to_csr().unwrap();
        let csr_ss = p_sorted.to_csr().unwrap();
        assert_eq!(csr_s.col_idx.len(), 3);
        assert_eq!(csr_ss.col_idx.len(), 3);
        let mut s_sorted = csr_s.col_idx.clone();
        s_sorted.sort_unstable();
        let mut ss_sorted = csr_ss.col_idx.clone();
        ss_sorted.sort_unstable();
        assert_eq!(s_sorted, ss_sorted);
        assert!((csr_s.weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);

        // NClosestOrNearest(k=2) with stable_ties=true: lowest orig_idx is slightly farther than
        // group 0 minimum, checking true distance extremes across both tied and untied cases.
        let ncn_lats = [0.0_f64, 0.0, 0.0];
        let ncn_lons = [chord_lon(1_000.6), chord_lon(1_000.0), chord_lon(1_000.8)];
        let p_ncn_all_tied = KnnPlan::build_with_options(
            &ncn_lats,
            &ncn_lons,
            &[0.0],
            &[0.0],
            KnnPick::NClosestOrNearest(2),
            DistanceWeighting::NoWeighting,
            None,
            KnnOptions {
                distance_tolerance_m: Some(1.0),
                stable_ties: true,
                weight_prune_epsilon: None,
                ..KnnOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_ncn_all_tied.to_csr().unwrap().col_idx, vec![0, 1, 2]);

        let ncn_far_lons = [chord_lon(1_000.6), chord_lon(1_000.0), chord_lon(1_050.0)];
        let p_ncn_not_tied = KnnPlan::build_with_options(
            &ncn_lats,
            &ncn_far_lons,
            &[0.0],
            &[0.0],
            KnnPick::NClosestOrNearest(2),
            DistanceWeighting::NoWeighting,
            None,
            KnnOptions {
                distance_tolerance_m: Some(0.5),
                stable_ties: true,
                weight_prune_epsilon: None,
                ..KnnOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_ncn_not_tied.to_csr().unwrap().col_idx, vec![1, 0]);

        // DistanceAndNClosest with stable_ties=true and tol_m=0.0 matches exact radius within ULP.
        let r_exact = 1_000.0_f64;
        let p_dnc = KnnPlan::build_with_options(
            &[0.0, 0.0],
            &[chord_lon(r_exact), chord_lon(2_000.0)],
            &[0.0],
            &[0.0],
            KnnPick::DistanceAndNClosest {
                radius_m: r_exact,
                k: 2,
            },
            DistanceWeighting::NoWeighting,
            None,
            KnnOptions {
                distance_tolerance_m: Some(0.0),
                stable_ties: true,
                weight_prune_epsilon: None,
                ..KnnOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_dnc.to_csr().unwrap().col_idx, vec![0]);

        // SparseCsr src_mask + MissingIfAny must ignore exact zero-weight entries.
        let sparse_plan = KnnPlan {
            n_src: 2,
            n_tgt: 1,
            kernel: KnnKernel::SparseCsr {
                row_ptr: vec![0, 2],
                col_idx: vec![0, 1],
                weights: vec![1.0, 0.0],
            },
        };
        let vals_zero_w = [7.5_f64, 99.0];
        let mask_zero_w = [true, false];
        let out_zero_w = sparse_plan
            .apply_single(
                &vals_zero_w,
                Some(&mask_zero_w),
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
        assert_eq!(out_zero_w[0], 7.5);
    }

    #[test]
    fn knn_distance_and_n_closest_out_of_radius_ties_do_not_evict_valid_neighbours() {
        let chord_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        // idx 0 at 1001.5 m is outside radius+tol (1001.0 m), but tied within 1.0 m of idx 1 (1000.6 m).
        // Filtering by radius before truncating to k ensures idx 0 cannot evict valid in-radius idx 1/2.
        let s_lats = [0.0, 0.0, 0.0];
        let s_lons = [chord_lon(1_001.5), chord_lon(1_000.6), chord_lon(1_000.8)];
        let opts = KnnOptions {
            distance_tolerance_m: Some(1.0),
            stable_ties: true,
            weight_prune_epsilon: None,
            ..KnnOptions::default()
        };
        let p_k1 = KnnPlan::build_with_options(
            &s_lats,
            &s_lons,
            &[0.0],
            &[0.0],
            KnnPick::DistanceAndNClosest {
                radius_m: 1_000.0,
                k: 1,
            },
            DistanceWeighting::NoWeighting,
            None,
            opts,
        )
        .unwrap();
        assert_eq!(p_k1.to_csr().unwrap().col_idx, vec![1]);

        let p_k2 = KnnPlan::build_with_options(
            &s_lats,
            &s_lons,
            &[0.0],
            &[0.0],
            KnnPick::DistanceAndNClosest {
                radius_m: 1_000.0,
                k: 2,
            },
            DistanceWeighting::NoWeighting,
            None,
            opts,
        )
        .unwrap();
        assert_eq!(p_k2.to_csr().unwrap().col_idx, vec![1, 2]);
    }

    #[test]
    fn knn_uniform_csr_honors_weight_prune_epsilon_with_sparse_parity() {
        let chord_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        let s_lats = [0.0, 0.0, 0.0, 0.0];
        let s_lons = [
            chord_lon(1_000.0),
            chord_lon(1_100.0),
            chord_lon(10_000.0),
            chord_lon(10_100.0),
        ];
        // Target 0 sees 2 points within 2 km (w=0.5); Target 1 sees 4 points within 20 km
        // when centered at 0, or test NClosest(4) + Distance { radius_m: 5_000.0 }.
        let t_lats = [0.0, 0.0];
        let t_lons = [0.0, chord_lon(5_500.0)];
        let vals = [10.0_f64, 20.0, 30.0, 40.0];
        let lsm_unit = LsmWeightConfig {
            src_lsm: vec![true, false, true, false],
            tgt_lsm: vec![true, false],
            adjustment: 1.0,
        };

        for lsm in [None, Some(&lsm_unit)] {
            for prune_eps in [0.20_f64, 0.30_f64] {
                let opts = KnnOptions {
                    distance_tolerance_m: Some(1.0),
                    stable_ties: true,
                    weight_prune_epsilon: Some(prune_eps),
                    ..KnnOptions::default()
                };
                for pick in [
                    KnnPick::NClosest(4),
                    KnnPick::Distance { radius_m: 5_000.0 },
                ] {
                    let p_uni = KnnPlan::build_with_options(
                        &s_lats,
                        &s_lons,
                        &t_lats,
                        &t_lons,
                        pick,
                        DistanceWeighting::NoWeighting,
                        lsm,
                        opts,
                    )
                    .unwrap();
                    let p_sparse = KnnPlan::build_with_options(
                        &s_lats,
                        &s_lons,
                        &t_lats,
                        &t_lons,
                        pick,
                        DistanceWeighting::Shepard { power: 1.0e-12 },
                        lsm,
                        opts,
                    )
                    .unwrap();
                    let out_uni = p_uni
                        .apply_single(&vals, None, MissingValueMode::MissingIfAll)
                        .unwrap();
                    let out_sparse = p_sparse
                        .apply_single(&vals, None, MissingValueMode::MissingIfAll)
                        .unwrap();
                    for (a, b) in out_uni.iter().zip(out_sparse.iter()) {
                        if a.is_nan() || b.is_nan() {
                            assert!(a.is_nan() && b.is_nan(), "NaN mismatch: {a} vs {b}");
                        } else {
                            assert!((a - b).abs() < 1.0e-10, "value mismatch: {a} vs {b}");
                        }
                    }
                    if matches!(pick, KnnPick::NClosest(4)) && prune_eps == 0.30 {
                        assert!(out_uni.iter().all(|v| v.is_nan()));
                    }
                }
            }
        }
    }

    #[test]
    fn knn_nearest_lsm_lowest_index_honors_tolerance_and_is_order_independent() {
        let chord_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        // idx 0 (land, 1000.4 m), idx 1 (land, 1000.0 m), idx 2 (sea, 500.0 m)
        let s_lats = [0.0, 0.0, 0.0];
        let s_lons = [chord_lon(1_000.4), chord_lon(1_000.0), chord_lon(500.0)];
        let lsm = LsmWeightConfig::new(vec![true, true, false], vec![true]);
        let vals = [10.0_f64, 20.0, 30.0];

        for stable in [true, false] {
            let opts = KnnOptions {
                distance_tolerance_m: Some(1.0),
                stable_ties: stable,
                weight_prune_epsilon: None,
                ..KnnOptions::default()
            };
            let p_lsm = KnnPlan::build_with_options(
                &s_lats,
                &s_lons,
                &[0.0],
                &[0.0],
                KnnPick::NClosest(3),
                DistanceWeighting::NearestLsm,
                Some(&lsm),
                opts,
            )
            .unwrap();
            let p_low = KnnPlan::build_with_options(
                &s_lats,
                &s_lons,
                &[0.0],
                &[0.0],
                KnnPick::NClosest(3),
                DistanceWeighting::NearestLsmLowestIndex,
                Some(&lsm),
                opts,
            )
            .unwrap();
            let expected = if stable { 10.0 } else { 20.0 };
            assert_eq!(
                p_lsm
                    .apply_single(&vals, None, MissingValueMode::MissingIfAll)
                    .unwrap()[0],
                expected
            );
            assert_eq!(
                p_low
                    .apply_single(&vals, None, MissingValueMode::MissingIfAll)
                    .unwrap()[0],
                expected
            );
        }

        // Direct ULP-chain order independence in compute_row_weights
        let tree = SphereKdTree::build(&s_lats, &s_lons).unwrap();
        let d_a = 1.0_f64;
        let d_b = f64::from_bits(1.0_f64.to_bits() + 10);
        let d_c = f64::from_bits(1.0_f64.to_bits() + 20);
        let cases = [
            [(2, d_a), (1, d_b), (0, d_c)],
            [(2, d_a), (0, d_c), (1, d_b)],
            [(1, d_b), (0, d_c), (2, d_a)],
        ];
        let lsm_all_land = LsmWeightConfig::new(vec![true, true, true], vec![true]);
        let mut deltas = Vec::new();
        let mut out = Vec::new();
        for c in &cases {
            compute_row_weights(
                &tree,
                [1.0, 0.0, 0.0],
                0,
                DistanceWeighting::NearestLsmLowestIndex,
                Some(&lsm_all_land),
                0.0,
                false,
                0.0,
                EARTH_RADIUS_M,
                c,
                &mut deltas,
                &mut out,
            );
            assert_eq!(out, vec![(1, 1.0)]);
        }
    }

    #[test]
    fn knn_sample_reservoir_order_nclosest_or_nearest_and_n1_parity() {
        let chord_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        let n_ring = 10_usize;
        let ring_lats = vec![0.0_f64; n_ring];
        let ring_lons: Vec<f64> = (0..n_ring)
            .map(|i| chord_lon(1_000.0 * (i + 1) as f64))
            .collect();

        // Sample preserves reservoir order (not re-sorted by distance), while SortedSample
        // preserves search distance order.
        let p_sample = KnnPlan::build(
            &ring_lats,
            &ring_lons,
            &[0.0],
            &[0.0],
            KnnPick::Sample {
                radius_m: 100_000.0,
                k: 3,
            },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let p_sorted = KnnPlan::build(
            &ring_lats,
            &ring_lons,
            &[0.0],
            &[0.0],
            KnnPick::SortedSample {
                radius_m: 100_000.0,
                k: 3,
            },
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        let ci_s = p_sample.to_csr().unwrap().col_idx;
        let ci_ss = p_sorted.to_csr().unwrap().col_idx;
        assert_eq!(ci_s.len(), 3);
        assert!(ci_ss.windows(2).all(|w| w[0] < w[1]));
        assert_ne!(ci_s, ci_ss);

        // NClosestOrNearest(2) with stable_ties=true returns untruncated tie group when
        // the 2nd-closest point ties with a 3rd point within tol_m.
        let p_ncn = KnnPlan::build_with_options(
            &[0.0, 0.0, 0.0],
            &[chord_lon(500.0), chord_lon(1_000.6), chord_lon(1_000.0)],
            &[0.0],
            &[0.0],
            KnnPick::NClosestOrNearest(2),
            DistanceWeighting::NoWeighting,
            None,
            KnnOptions {
                distance_tolerance_m: Some(1.0),
                stable_ties: true,
                weight_prune_epsilon: None,
                ..KnnOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_ncn.to_csr().unwrap().col_idx, vec![0, 1, 2]);

        // NClosest(1) matches NearestLowestIndex with stable_ties=true.
        let p_n1 = KnnPlan::build_with_options(
            &[0.0, 0.0],
            &[chord_lon(1_000.4), chord_lon(1_000.0)],
            &[0.0],
            &[0.0],
            KnnPick::NClosest(1),
            DistanceWeighting::NoWeighting,
            None,
            KnnOptions {
                distance_tolerance_m: Some(1.0),
                stable_ties: true,
                weight_prune_epsilon: None,
                ..KnnOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_n1.engine_name(), "nearest_map");
        assert_eq!(p_n1.to_csr().unwrap().col_idx, vec![0]);
    }

    #[test]
    fn custom_planet_radius_knn_weightings_cache_and_restructure() {
        const MARS_RADIUS_M: f64 = 3_389_500.0;
        let half_deg = 0.5_f64.to_radians(); // ~29.6 km on Mars, ~55.6 km on Earth

        // 1. Mars mesh with 29.6 km source-to-target distance (0.5 deg) and 40 km cutoff:
        //    4/4 finite on Mars (~29.6 km < 40 km), 0/4 on Earth (~55.6 km > 40 km).
        let one_deg = 1.0_f64.to_radians();
        let src_lats = [0.0, 0.0, one_deg, one_deg];
        let src_lons = [0.0, one_deg, 0.0, one_deg];
        let tgt_lats = [0.0, half_deg, half_deg, one_deg];
        let tgt_lons = [half_deg, 0.0, one_deg, half_deg];
        let vals = [10.0_f64, 20.0, 30.0, 40.0];

        let cache = KnnPlanCache::new();
        let earth_plan = cache
            .get_or_build_with_options(
                &src_lats,
                &src_lons,
                &tgt_lats,
                &tgt_lons,
                KnnPick::Distance { radius_m: 40_000.0 },
                DistanceWeighting::InverseDistance,
                None,
                KnnOptions::default(),
            )
            .unwrap();
        let mars_plan = cache
            .get_or_build_with_options(
                &src_lats,
                &src_lons,
                &tgt_lats,
                &tgt_lons,
                KnnPick::Distance { radius_m: 40_000.0 },
                DistanceWeighting::InverseDistance,
                None,
                KnnOptions {
                    radius_m: MARS_RADIUS_M,
                    ..KnnOptions::default()
                },
            )
            .unwrap();
        assert_eq!(
            cache.len(),
            2,
            "Earth and Mars plans must not collide in cache"
        );

        let out_earth = earth_plan
            .apply_single(&vals, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        let out_mars = mars_plan
            .apply_single(&vals, None, MissingValueMode::MissingIfHeaviest)
            .unwrap();
        assert_eq!(out_earth.iter().filter(|v| v.is_finite()).count(), 0);
        assert_eq!(out_mars.iter().filter(|v| v.is_finite()).count(), 4);

        // 2. Metric weightings (Gaussian / Cressman / ClimateFilter) scale with planet radius.
        let s_lats = [0.0, 0.0];
        let s_lons = [0.2_f64.to_radians(), 0.6_f64.to_radians()];
        let t_lats = [0.0];
        let t_lons = [0.0];
        let w_earth = KnnPlan::build_with_options(
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            KnnPick::NClosest(2),
            DistanceWeighting::Gaussian { sigma_m: 30_000.0 },
            None,
            KnnOptions::default(),
        )
        .unwrap()
        .to_csr()
        .unwrap()
        .weights;
        let w_mars = KnnPlan::build_with_options(
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            KnnPick::NClosest(2),
            DistanceWeighting::Gaussian { sigma_m: 30_000.0 },
            None,
            KnnOptions {
                radius_m: MARS_RADIUS_M,
                ..KnnOptions::default()
            },
        )
        .unwrap()
        .to_csr()
        .unwrap()
        .weights;
        assert!(
            (w_earth[0] - w_mars[0]).abs() > 1.0e-2,
            "Gaussian weights must reflect planet radius"
        );

        // 3. RestructurePlan::build_with_radius respects planet radius for max_distance_m.
        let r_cache = RestructurePlanCache::new();
        let r_earth = r_cache
            .get_or_build_with_radius(
                &[0.0],
                &[0.0],
                &[0.0],
                &[half_deg],
                Some(40_000.0),
                EARTH_RADIUS_M,
            )
            .unwrap();
        let r_mars = r_cache
            .get_or_build_with_radius(
                &[0.0],
                &[0.0],
                &[0.0],
                &[half_deg],
                Some(40_000.0),
                MARS_RADIUS_M,
            )
            .unwrap();
        assert_eq!(r_cache.len(), 2);
        assert_eq!(r_earth.hit_count(), 0);
        assert_eq!(r_mars.hit_count(), 1);

        // 4. Invalid radius_m rejected by both KnnOptions and RestructurePlan.
        for bad_r in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            assert!(KnnPlan::build_with_options(
                &[0.0],
                &[0.0],
                &[0.0],
                &[0.0],
                KnnPick::NearestLowestIndex,
                DistanceWeighting::NoWeighting,
                None,
                KnnOptions {
                    radius_m: bad_r,
                    ..KnnOptions::default()
                },
            )
            .is_err());
            assert!(RestructurePlan::build_with_radius(
                &[0.0],
                &[0.0],
                &[0.0],
                &[0.0],
                None,
                bad_r
            )
            .is_err());
        }
    }

    #[test]
    fn knn_pseudo_laplace_renormalization_rejects_negative_and_cancelled_wsum() {
        // Construct an asymmetric 4-point stencil around target (0, 0) where pseudo_laplace
        // produces both positive and negative weights summing to 1.0.
        let src_lats = [
            0.0_f64.to_radians(),
            0.2_f64.to_radians(),
            -0.2_f64.to_radians(),
            0.0_f64.to_radians(),
        ];
        let src_lons = [
            0.05_f64.to_radians(),
            0.4_f64.to_radians(),
            0.4_f64.to_radians(),
            0.9_f64.to_radians(),
        ];
        let tgt_lats = [0.0_f64.to_radians()];
        let tgt_lons = [0.0_f64.to_radians()];

        let plan = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::PseudoLaplace,
            None,
        )
        .unwrap();
        let csr = plan.to_csr().unwrap();
        assert!(
            csr.weights.iter().any(|&w| w < 0.0),
            "expected negative weight in pseudo_laplace stencil, got {:?}",
            csr.weights
        );

        let vals = [10.0_f64, 14.0, 16.0, 20.0];
        let mut mask = vec![true; src_lats.len()];
        let mut vals_nan = vals.to_vec();
        for (&c, &w) in csr.col_idx.iter().zip(csr.weights.iter()) {
            if w > 0.0 {
                mask[c as usize] = false;
                vals_nan[c as usize] = f64::NAN;
            }
        }

        // Both masked SparseCsr loop and unmasked NaN fallback must return NaN
        let out_masked = plan
            .apply_single(&vals, Some(&mask), MissingValueMode::Renormalize)
            .unwrap();
        let out_nan = plan
            .apply_single(&vals_nan, None, MissingValueMode::Renormalize)
            .unwrap();
        assert!(
            out_masked[0].is_nan(),
            "masked pseudo_laplace negative remaining wsum must be NaN, got {}",
            out_masked[0]
        );
        assert!(
            out_nan[0].is_nan(),
            "unmasked pseudo_laplace negative remaining wsum must be NaN, got {}",
            out_nan[0]
        );

        // Non-negative kNN stencil with one missing point continues to renormalize cleanly
        let idw_plan = KnnPlan::build(
            &src_lats,
            &src_lons,
            &tgt_lats,
            &tgt_lons,
            KnnPick::NClosest(4),
            DistanceWeighting::InverseDistance,
            None,
        )
        .unwrap();
        let idw_mask = vec![false, true, true, true];
        let idw_out = idw_plan
            .apply_single(&vals, Some(&idw_mask), MissingValueMode::Renormalize)
            .unwrap();
        assert!(
            idw_out[0].is_finite() && (14.0..=20.0).contains(&idw_out[0]),
            "non-negative kNN renormalization should remain bounded, got {}",
            idw_out[0]
        );
    }

    #[test]
    fn test_nearest_map_non_finite_normalizes_to_nan() {
        let s_lats = [0.0_f64, 0.0, 0.0, 0.0];
        let s_lons = [0.0_f64, 0.01, 0.02, 0.03];
        let t_lats = [0.0_f64, 0.0, 0.0, 0.0];
        let t_lons = [0.0_f64, 0.01, 0.02, 0.03];

        let plan = KnnPlan::build(
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            KnnPick::NClosest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert_eq!(plan.engine_name(), "nearest_map");

        let src_f64 = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 42.5_f64];
        let mut out_f64 = [0.0_f64; 4];
        plan.apply_field_into(
            &src_f64,
            None,
            MissingValueMode::MissingIfHeaviest,
            &mut out_f64,
            false,
        );
        assert!(out_f64[0].is_nan());
        assert!(out_f64[1].is_nan());
        assert!(out_f64[2].is_nan());
        assert_eq!(out_f64[3], 42.5_f64);

        let mask = [true, true, true, true];
        let mut out_f64_masked = [0.0_f64; 4];
        plan.apply_field_into(
            &src_f64,
            Some(&mask),
            MissingValueMode::MissingIfHeaviest,
            &mut out_f64_masked,
            false,
        );
        assert!(out_f64_masked[0].is_nan());
        assert!(out_f64_masked[1].is_nan());
        assert!(out_f64_masked[2].is_nan());
        assert_eq!(out_f64_masked[3], 42.5_f64);

        let mask_false = [true, true, true, false];
        let mut out_f64_masked_out = [0.0_f64; 4];
        plan.apply_field_into(
            &src_f64,
            Some(&mask_false),
            MissingValueMode::MissingIfHeaviest,
            &mut out_f64_masked_out,
            false,
        );
        assert!(out_f64_masked_out.iter().all(|v| v.is_nan()));

        let src_f32 = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -13.25_f32];
        let mut out_f32 = [0.0_f32; 4];
        plan.apply_field_into(
            &src_f32,
            None,
            MissingValueMode::MissingIfHeaviest,
            &mut out_f32,
            false,
        );
        assert!(out_f32[0].is_nan());
        assert!(out_f32[1].is_nan());
        assert!(out_f32[2].is_nan());
        assert_eq!(out_f32[3], -13.25_f32);

        let mut out_f32_masked = [0.0_f32; 4];
        plan.apply_field_into(
            &src_f32,
            Some(&mask),
            MissingValueMode::MissingIfHeaviest,
            &mut out_f32_masked,
            false,
        );
        assert!(out_f32_masked[0].is_nan());
        assert!(out_f32_masked[1].is_nan());
        assert!(out_f32_masked[2].is_nan());
        assert_eq!(out_f32_masked[3], -13.25_f32);
    }

    #[test]
    fn test_nearest_map_preserves_signed_zero_subnormals_and_extremes() {
        let src_f64 = [
            -0.0_f64,
            0.0_f64,
            f64::from_bits(1),
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let lats = [0.0_f64; 8];
        let lons: Vec<f64> = (0..8).map(|i| i as f64 * 0.01).collect();
        let plan = KnnPlan::build(
            &lats,
            &lons,
            &lats,
            &lons,
            KnnPick::NClosest(1),
            DistanceWeighting::NoWeighting,
            None,
        )
        .unwrap();
        assert_eq!(plan.engine_name(), "nearest_map");

        let mut out_f64 = [0.0_f64; 8];
        plan.apply_field_into(
            &src_f64,
            None,
            MissingValueMode::MissingIfHeaviest,
            &mut out_f64,
            false,
        );
        for i in 0..5 {
            assert_eq!(out_f64[i].to_bits(), src_f64[i].to_bits());
        }
        for i in 5..8 {
            assert!(out_f64[i].is_nan());
        }

        let src_f32 = [
            -0.0_f32,
            0.0_f32,
            f32::from_bits(1),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let mut out_f32 = [0.0_f32; 8];
        plan.apply_field_into(
            &src_f32,
            None,
            MissingValueMode::MissingIfHeaviest,
            &mut out_f32,
            false,
        );
        for i in 0..5 {
            assert_eq!(out_f32[i].to_bits(), src_f32[i].to_bits());
        }
        for i in 5..8 {
            assert!(out_f32[i].is_nan());
        }
    }
}

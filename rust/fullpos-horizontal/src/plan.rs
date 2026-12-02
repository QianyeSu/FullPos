//! Reusable horizontal interpolation plans (`RegularHorizontalPlan`, `HaloHorizontalPlan`)
//! and plan cache API supporting single-field, point-major batch, and field-major batch execution.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use fullpos_core::{FullposError, FullposFloat, GaussianGridSpec, Result, PAR_WORK_THRESHOLD};

use crate::suhow::{InterpolationMethod, MonotonicMode, Suhow1Weights, Suhox1Halo};

/// Return `true` when `work_items` exceeds [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    work_items >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
}

/// Cache key identifying a regular horizontal interpolation plan (`SUHOW1` + `FPINT4`/`FPINT12`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RegularPlanKey {
    /// Source `nloen` per latitude ring.
    pub nloen: Vec<usize>,
    /// Bit representation of `source_lats`.
    pub source_lats_bits: Vec<u64>,
    /// Bit representation of `target_lats`.
    pub target_lats_bits: Vec<u64>,
    /// Bit representation of `target_lons`.
    pub target_lons_bits: Vec<u64>,
    /// Interpolation method (`Bilinear` or `Quadratic12`).
    pub method: InterpolationMethod,
    /// Monotonicity clamping policy.
    pub monotonic: MonotonicMode,
}

/// Cache key identifying a halo horizontal interpolation plan (`SUHOX1` + `FPNEAR`/`FPAVG`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HaloPlanKey {
    /// Source `nloen` per latitude ring.
    pub nloen: Vec<usize>,
    /// Bit representation of `source_lats`.
    pub source_lats_bits: Vec<u64>,
    /// Bit representation of `target_lats`.
    pub target_lats_bits: Vec<u64>,
    /// Bit representation of `target_lons`.
    pub target_lons_bits: Vec<u64>,
    /// Halo interpolation method (`Nearest` or `Average`).
    pub method: InterpolationMethod,
    /// Halo half-width (`KSLWIDE`).
    pub kslwide: usize,
}

/// Precomputed horizontal interpolation plan for regular/reduced Gaussian rows (`SUHOW1`/`FPINT4`/`FPINT12`).
#[derive(Debug, Clone)]
pub struct RegularHorizontalPlan {
    /// Source grid geometry.
    pub source_spec: GaussianGridSpec,
    /// Target point count.
    pub n_targets: usize,
    /// Regular interpolation method (`Bilinear` or `Quadratic12`).
    pub method: InterpolationMethod,
    /// Monotonicity clamping mode (valid only with `Quadratic12`).
    pub monotonic: MonotonicMode,
    /// Underlying `SUHOW1` stencil weights and indices.
    pub weights: Suhow1Weights,
}

impl RegularHorizontalPlan {
    /// Build a [`RegularHorizontalPlan`] from source grid metadata and target coordinates.
    pub fn build(
        _source_spec: GaussianGridSpec,
        _source_lats: &[f64],
        _target_lats: &[f64],
        _target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
    ) -> Result<Self> {
        if !matches!(
            method,
            InterpolationMethod::Bilinear | InterpolationMethod::Quadratic12
        ) {
            return Err(FullposError::InvalidArgument(
                "RegularHorizontalPlan requires Bilinear or Quadratic12 method".to_string(),
            ));
        }
        if monotonic == MonotonicMode::Clamp4Point && method != InterpolationMethod::Quadratic12 {
            return Err(FullposError::InvalidArgument(
                "monotonic=True is only supported with method='quadratic12'".to_string(),
            ));
        }
        Err(FullposError::not_implemented(
            "fullpos-horizontal::RegularHorizontalPlan::build",
            "Phase 2 horizontal interpolation worker (OpenIFS SUHOW1/SUHOW2)",
        ))
    }

    /// Interpolate a single 1D field (`len == source_spec.npoints`) into `n_targets` values.
    pub fn apply_single<T: FullposFloat>(&self, _values: &[T]) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-horizontal::RegularHorizontalPlan::apply_single",
            "Phase 2 horizontal interpolation worker",
        ))
    }

    /// Interpolate a point-major batch `(nsrc, nfields)` (Fortran layout) into `(ntarget, nfields)`.
    pub fn apply_batch<T: FullposFloat>(&self, _values: &[T], _nfields: usize) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-horizontal::RegularHorizontalPlan::apply_batch",
            "Phase 2 horizontal interpolation worker",
        ))
    }

    /// Interpolate a C-contiguous field-major batch `(nfields, nsrc)` into `(nfields, ntarget)`
    /// without transposing into Fortran layout.
    pub fn apply_batch_field_major<T: FullposFloat>(
        &self,
        _values: &[T],
        _nfields: usize,
    ) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-horizontal::RegularHorizontalPlan::apply_batch_field_major",
            "Phase 2 horizontal interpolation worker",
        ))
    }
}

/// Precomputed halo interpolation plan for nearest/average kernels (`SUHOX1` + `FPNEAR`/`FPAVG`).
#[derive(Debug, Clone)]
pub struct HaloHorizontalPlan {
    /// Source grid geometry.
    pub source_spec: GaussianGridSpec,
    /// Target point count.
    pub n_targets: usize,
    /// Halo interpolation method (`Nearest` or `Average`).
    pub method: InterpolationMethod,
    /// Halo half-width (`KSLWIDE`).
    pub kslwide: usize,
    /// Underlying `SUHOX1` halo stencil indices.
    pub halo: Suhox1Halo,
}

impl HaloHorizontalPlan {
    /// Build a [`HaloHorizontalPlan`] from source grid metadata and target coordinates.
    pub fn build(
        _source_spec: GaussianGridSpec,
        _source_lats: &[f64],
        _target_lats: &[f64],
        _target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Self> {
        if !matches!(
            method,
            InterpolationMethod::Nearest | InterpolationMethod::Average
        ) {
            return Err(FullposError::InvalidArgument(
                "HaloHorizontalPlan requires Nearest or Average method".to_string(),
            ));
        }
        if kslwide == 0 {
            return Err(FullposError::InvalidArgument(
                "kslwide must be positive".to_string(),
            ));
        }
        Err(FullposError::not_implemented(
            "fullpos-horizontal::HaloHorizontalPlan::build",
            "Phase 2 horizontal interpolation worker (OpenIFS SUHOX1)",
        ))
    }

    /// Interpolate a single 1D field (`len == source_spec.npoints`) into `n_targets` values.
    pub fn apply_single<T: FullposFloat>(&self, _values: &[T]) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-horizontal::HaloHorizontalPlan::apply_single",
            "Phase 2 horizontal interpolation worker",
        ))
    }

    /// Interpolate a point-major batch `(nsrc, nfields)` (Fortran layout) into `(ntarget, nfields)`.
    pub fn apply_batch<T: FullposFloat>(&self, _values: &[T], _nfields: usize) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-horizontal::HaloHorizontalPlan::apply_batch",
            "Phase 2 horizontal interpolation worker",
        ))
    }
}

/// Thread-safe plan cache for [`RegularHorizontalPlan`] and [`HaloHorizontalPlan`].
#[derive(Debug, Default)]
pub struct HorizontalPlanCache {
    regular: RwLock<HashMap<RegularPlanKey, Arc<RegularHorizontalPlan>>>,
    halo: RwLock<HashMap<HaloPlanKey, Arc<HaloHorizontalPlan>>>,
}

impl HorizontalPlanCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Retrieve a cached [`RegularHorizontalPlan`] or build and insert a new one.
    pub fn get_or_build_regular(
        &self,
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
    ) -> Result<Arc<RegularHorizontalPlan>> {
        let key = RegularPlanKey {
            nloen: source_spec.nloen.clone(),
            source_lats_bits: source_lats.iter().map(|v| v.to_bits()).collect(),
            target_lats_bits: target_lats.iter().map(|v| v.to_bits()).collect(),
            target_lons_bits: target_lons.iter().map(|v| v.to_bits()).collect(),
            method,
            monotonic,
        };
        if let Ok(guard) = self.regular.read() {
            if let Some(plan) = guard.get(&key) {
                return Ok(Arc::clone(plan));
            }
        }
        let plan = Arc::new(RegularHorizontalPlan::build(
            source_spec,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
        )?);
        if let Ok(mut guard) = self.regular.write() {
            guard.insert(key, Arc::clone(&plan));
        }
        Ok(plan)
    }

    /// Retrieve a cached [`HaloHorizontalPlan`] or build and insert a new one.
    pub fn get_or_build_halo(
        &self,
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Arc<HaloHorizontalPlan>> {
        let key = HaloPlanKey {
            nloen: source_spec.nloen.clone(),
            source_lats_bits: source_lats.iter().map(|v| v.to_bits()).collect(),
            target_lats_bits: target_lats.iter().map(|v| v.to_bits()).collect(),
            target_lons_bits: target_lons.iter().map(|v| v.to_bits()).collect(),
            method,
            kslwide,
        };
        if let Ok(guard) = self.halo.read() {
            if let Some(plan) = guard.get(&key) {
                return Ok(Arc::clone(plan));
            }
        }
        let plan = Arc::new(HaloHorizontalPlan::build(
            source_spec,
            source_lats,
            target_lats,
            target_lons,
            method,
            kslwide,
        )?);
        if let Ok(mut guard) = self.halo.write() {
            guard.insert(key, Arc::clone(&plan));
        }
        Ok(plan)
    }

    /// Evict all cached horizontal plans.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.regular.write() {
            guard.clear();
        }
        if let Ok(mut guard) = self.halo.write() {
            guard.clear();
        }
    }
}

static GLOBAL_HORIZONTAL_CACHE: OnceLock<HorizontalPlanCache> = OnceLock::new();

/// Access the process-wide [`HorizontalPlanCache`].
pub fn global_horizontal_cache() -> &'static HorizontalPlanCache {
    GLOBAL_HORIZONTAL_CACHE.get_or_init(HorizontalPlanCache::new)
}

/// Clear all cached horizontal interpolation plans.
pub fn clear_caches() {
    if let Some(cache) = GLOBAL_HORIZONTAL_CACHE.get() {
        cache.clear();
    }
}

/// High-level single-field regular horizontal interpolation (`SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12`).
pub fn horizontal_regular_kernel<T: FullposFloat>(
    values: &[T],
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_regular(
        source_spec,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
    )?;
    plan.apply_single(values)
}

/// High-level point-major batch regular horizontal interpolation `(nsrc, nfields) -> (ntarget, nfields)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_regular(
        source_spec,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
    )?;
    plan.apply_batch(values, nfields)
}

/// High-level C-contiguous field-major batch regular horizontal interpolation `(nfields, nsrc) -> (nfields, ntarget)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_field_major<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_regular(
        source_spec,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
    )?;
    plan.apply_batch_field_major(values, nfields)
}

/// High-level single-field halo horizontal interpolation (`SUHOX1` + `FPNEAR`/`FPAVG`).
pub fn horizontal_halo_kernel<T: FullposFloat>(
    values: &[T],
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_halo(
        source_spec,
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )?;
    plan.apply_single(values)
}

/// High-level point-major batch halo horizontal interpolation `(nsrc, nfields) -> (ntarget, nfields)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_halo_kernel_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_halo(
        source_spec,
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )?;
    plan.apply_batch(values, nfields)
}

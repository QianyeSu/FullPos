//! High-level ECMWF `ecTrans` spectral transform plans, caching, and entry points.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use fullpos_core::{FullposError, FullposFloat, GaussianGridSpec, Result, PAR_WORK_THRESHOLD};

use crate::fft::RingFftTable;
use crate::gauss::GaussianQuadrature;
use crate::geometry::SpectralGeometry;
use crate::legendre::LegendreTable;

/// Return `true` when `work_items` exceeds [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    work_items >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
}

/// Cache key identifying a [`SpectralPlan`] (`nloen` + truncation `trunc`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpectralPlanKey {
    /// Per-latitude longitude counts (`NLOEN` / `pl`).
    pub nloen: Vec<usize>,
    /// Triangular spectral truncation (`T`).
    pub trunc: usize,
}

/// Precomputed transform plan combining `SUGAW`, `SULEG`, `SpectralGeometry`, and `RingFftTable`.
#[derive(Debug)]
pub struct SpectralPlan {
    /// Validated grid & spectral wavenumber geometry.
    pub geometry: SpectralGeometry,
    /// Gaussian quadrature nodes and weights (`SUGAW`).
    pub quadrature: GaussianQuadrature,
    /// Hemispheric Legendre transform matrices (`SULEG`).
    pub legendre: LegendreTable,
    /// Per-ring zonal real FFT plans (`FTINV`/`FTDIR`).
    pub fft: RingFftTable,
}

impl SpectralPlan {
    /// Build a [`SpectralPlan`] for `grid` and triangular truncation `trunc`.
    pub fn build(grid: GaussianGridSpec, trunc: usize) -> Result<Self> {
        grid.validate_spectral_truncation(trunc)?;
        let _ = (
            crate::gauss::sugaw(grid.nlat)?,
            SpectralGeometry::build(grid, trunc)?,
        );
        Err(FullposError::not_implemented(
            "fullpos-spectral::SpectralPlan::build",
            "Phase 2 spectral ecTrans worker",
        ))
    }

    /// Direct scalar transform (`grid -> spectral`, shape `(nfld, nspec2)`).
    pub fn fit<T: FullposFloat>(&self, _values: &[T], _nfld: usize) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-spectral::SpectralPlan::fit",
            "Phase 2 spectral ecTrans worker (DIR_TRANS scalar)",
        ))
    }

    /// Inverse scalar transform (`spectral -> grid`, shape `(nfld, npoints)`).
    pub fn synthesis<T: FullposFloat>(&self, _coefficients: &[T], _nfld: usize) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-spectral::SpectralPlan::synthesis",
            "Phase 2 spectral ecTrans worker (INV_TRANS scalar)",
        ))
    }

    /// Inverse wind synthesis from spectral `(vorticity, divergence)` to grid `(u, v)` stacked `(2*nvordiv, npoints)`.
    pub fn vordiv_synthesis<T: FullposFloat>(
        &self,
        _vorticity: &[T],
        _divergence: &[T],
        _nvordiv: usize,
    ) -> Result<Vec<T>> {
        Err(FullposError::not_implemented(
            "fullpos-spectral::SpectralPlan::vordiv_synthesis",
            "Phase 2 spectral ecTrans worker (VDTUV + INV_TRANS)",
        ))
    }

    /// Diagnose grid-point vorticity, divergence, and scalar N-S / E-W derivatives from grid `(u, v, scalars)`.
    pub fn vector_scalar_diagnostics<T: FullposFloat>(
        &self,
        _u: &[T],
        _v: &[T],
        _scalars: &[T],
        _nvordiv: usize,
        _nscalar: usize,
    ) -> Result<VectorScalarDiagnostics<T>> {
        Err(FullposError::not_implemented(
            "fullpos-spectral::SpectralPlan::vector_scalar_diagnostics",
            "Phase 2 spectral ecTrans worker (DIR_TRANS + INV_TRANS with LVORDIVGP/LSCALARDERS)",
        ))
    }
}

/// Output bundle for [`vector_scalar_diagnostics`].
#[derive(Debug, Clone)]
pub struct VectorScalarDiagnostics<T: FullposFloat> {
    /// Grid-point relative vorticity, shape `(nvordiv, npoints)`.
    pub vorticity: Vec<T>,
    /// Grid-point horizontal divergence, shape `(nvordiv, npoints)`.
    pub divergence: Vec<T>,
    /// North-south scalar derivatives `(1/a) dS/d(lat)`, shape `(nscalar, npoints)`.
    pub scalar_ns: Vec<T>,
    /// East-west scalar derivatives `(1/(a cos lat)) dS/d(lon)`, shape `(nscalar, npoints)`.
    pub scalar_ew: Vec<T>,
}

/// Thread-safe cache of [`SpectralPlan`] instances keyed by `(nloen, trunc)`.
#[derive(Debug, Default)]
pub struct SpectralPlanCache {
    plans: RwLock<HashMap<SpectralPlanKey, Arc<SpectralPlan>>>,
}

impl SpectralPlanCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Retrieve a cached [`SpectralPlan`] or build and store a new one.
    pub fn get_or_build(&self, grid: GaussianGridSpec, trunc: usize) -> Result<Arc<SpectralPlan>> {
        let key = SpectralPlanKey {
            nloen: grid.nloen.clone(),
            trunc,
        };
        if let Ok(guard) = self.plans.read() {
            if let Some(plan) = guard.get(&key) {
                return Ok(Arc::clone(plan));
            }
        }
        let plan = Arc::new(SpectralPlan::build(grid, trunc)?);
        if let Ok(mut guard) = self.plans.write() {
            guard.insert(key, Arc::clone(&plan));
        }
        Ok(plan)
    }

    /// Remove all cached spectral plans.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.plans.write() {
            guard.clear();
        }
    }
}

static GLOBAL_SPECTRAL_CACHE: OnceLock<SpectralPlanCache> = OnceLock::new();

/// Access the process-wide [`SpectralPlanCache`].
pub fn global_spectral_cache() -> &'static SpectralPlanCache {
    GLOBAL_SPECTRAL_CACHE.get_or_init(SpectralPlanCache::new)
}

/// Clear all cached spectral transform plans.
pub fn clear_caches() {
    if let Some(cache) = GLOBAL_SPECTRAL_CACHE.get() {
        cache.clear();
    }
}

/// Transform global Gaussian scalar field(s) `(nfld, npoints)` to ECMWF spectral coefficients `(nfld, nspec2)`.
pub fn fit<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.fit(values, nfld)
}

/// Synthesize global Gaussian scalar field(s) `(nfld, npoints)` from spectral coefficients `(nfld, nspec2)`.
pub fn synthesis<T: FullposFloat>(
    coefficients: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.synthesis(coefficients, nfld)
}

/// Regrid global Gaussian scalar field(s) from `source_spec` to `target_spec` via spectral truncation `trunc`.
pub fn regrid<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    source_spec: GaussianGridSpec,
    target_spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let cache = global_spectral_cache();
    let src_plan = cache.get_or_build(source_spec, trunc)?;
    let dst_plan = cache.get_or_build(target_spec, trunc)?;
    let coeffs = src_plan.fit(values, nfld)?;
    dst_plan.synthesis(&coeffs, nfld)
}

/// Synthesize grid-point `(u, v)` winds stacked `(2 * nvordiv, npoints)` from spectral `(vorticity, divergence)`.
pub fn vordiv_synthesis<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.vordiv_synthesis(vorticity, divergence, nvordiv)
}

/// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from grid `(u, v, scalars)`.
pub fn vector_scalar_diagnostics<T: FullposFloat>(
    u: &[T],
    v: &[T],
    scalars: &[T],
    nvordiv: usize,
    nscalar: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<VectorScalarDiagnostics<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.vector_scalar_diagnostics(u, v, scalars, nvordiv, nscalar)
}

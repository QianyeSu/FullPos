//! Standalone Pure-Rust ECMWF `ecTrans` spherical harmonic transform engine.
//!
//! Standalone zero-FFI Pure-Rust implementation with no external Fortran/C library dependencies.
//!
//! Architecture matches authentic ECMWF OpenIFS CY49R1 `ecTrans`:
//! - [`gauss`]: `SUGAW` / `GAWLA` Gauss-Legendre quadrature nodes, weights, and latitudes.
//! - [`geometry`]: `LDFOU2`, `FSC`, `VDTUV`, `UVTVD`, `SPNSDE` spectral geometry and operators.
//! - [`legendre`]: `SUPOL` / `SULEG` associated Legendre polynomials and `LEINV` / `LEDIR` GEMM kernels.
//! - [`fft`]: `FTINV` / `FTDIR` per-latitude-ring real FFT engine for regular & reduced Gaussian grids.
//! - [`filter`]: `FPFILTER` / `CPFPFILTER` / `SPOS` diagonal, level-specific, and Schmidt-stretched filters.
//! - [`healpix`]: HEALPix (`RING` and `NESTED`) spherical harmonic synthesis, `VDTUV` wind synthesis, and iterative fit.
//! - [`helmholtz`]: `FPUV2KP`, Helmholtz decomposition, stretched map-factor scaling, and `SPECNORM` / `FPSPNORMS`.
//! - [`lam`]: Biperiodic 2D LAM spectral engine (`EDIR_TRANS`, `EINV_TRANS`, `ESPNSDE`, `EUVTVD`, `EVDTUV`).
//! - [`lam_ezone`]: Biperiodic LAM extension zone (`E-zone`, `FPGELZ0` / `EBI_GRID` / Boyd & Davies blending).
//! - [`engine`]: [`SpectralPlan`], [`SpectralPlanCache`], and typed `f32`/`f64` entry points.
//! - [`mass_correction`]: CY49R1 `GPMASSCOR` surface-pressure mass conservation and global spherical Poisson / flux-divergence operators.

#![forbid(unsafe_code)]

pub mod engine;
pub mod fft;
pub mod filter;
pub mod gauss;
pub mod geometry;
pub mod healpix;
pub mod helmholtz;
pub mod lam;
pub mod lam_ezone;
pub mod legendre;
pub mod mass_correction;
pub mod schmidt;
pub mod workspace;

pub use engine::{
    clear_caches, fit, global_spectral_cache, regrid, sync_cache_limits, synthesis,
    vector_scalar_diagnostics, vordiv_synthesis, SpectralPlan, SpectralPlanCache, SpectralPlanKey,
    VectorScalarDiagnostics, DEFAULT_MAX_CACHED_PLANS,
};
pub use fft::{ftdir, ftinv, RingFftTable};
pub use filter::{
    apply_bandpass_spectral, apply_bandpass_spectral_into, apply_cesaro_spectral,
    apply_cesaro_spectral_into, build_filter_profile, cesaro_filter_profile,
    gaussian_filter_profile, global_stretched_filter_cache, is_unit_stretch,
    low_pass_filter_profile, resolve_stretched_dims, schmidt_map_factor_sq, schmidt_stretched_mu,
    stretched_block_offsets, stretched_matrix_len, truncation_filter_profile,
    validate_bandpass_bounds, FilterKind, StretchedFilterCache, StretchedFilterKey,
    StretchedFilterMatrix, DEFAULT_MAX_CACHED_FILTERS,
};
pub use gauss::{gaussian_latitudes_ecmwf, sugaw, GaussianQuadrature};
pub use geometry::{
    fsc_scalar_ew_derivative, fsc_scale_and_ew_derivative, spnsde, uvtvd, vdtuv, SpectralGeometry,
};
pub use healpix::{
    global_healpix_spectral_cache, healpix_fit, healpix_fit_into, healpix_synthesis,
    healpix_synthesis_into, healpix_vordiv_synthesis, healpix_vordiv_synthesis_into,
    HealpixSpectralPlan, HealpixSpectralPlanCache, HealpixSpectralPlanKey,
    DEFAULT_HEALPIX_FIT_ITERATIONS, DEFAULT_MAX_CACHED_HEALPIX_PLANS, MAX_HEALPIX_FIT_ITERATIONS,
};
pub use helmholtz::{
    apply_inverse_laplacian_into, apply_laplacian_into, fpuv2kp_spectral, fpuv2kp_spectral_into,
    kinetic_energy_spectrum_spectral, spectral_norms, stretched_map_factor_grid,
    stretched_map_factor_per_lat, HelmholtzOutputs, MapFactor, SpectralNorms,
};
pub use lam::{
    global_lam_spectral_cache, lam_derivatives, lam_derivatives_spectral, lam_fit,
    lam_mode_in_ellipse, lam_spectral_filter, lam_spectral_filter_coeffs, lam_spectral_norms,
    lam_synthesis, lam_uv_to_vordiv, lam_vordiv_to_uv, LamFilterKind, LamSpectralGeometry,
    LamSpectralNorms, LamSpectralPlan, LamSpectralPlanCache, LamSpectralPlanKey, LamVorDivSpectral,
    DEFAULT_MAX_CACHED_LAM_PLANS,
};
pub use lam_ezone::{
    auto_ezone_total_dim, is_fft_smooth, lam_crop_ci_domain, lam_crop_ci_domain_into,
    lam_extend_ezone, lam_extend_ezone_into, next_fft_smooth, EzoneMethod, LamEzoneGeometry,
    LamEzonePlan, DEFAULT_BOYD_SCALE, DEFAULT_MIN_EZONE_WIDTH,
};
pub use legendre::{ledir, leinv, suleg, suleg_for_geometry, supol, LegendreTable};
pub use mass_correction::{
    gpmasscor_surface_pressure, solve_spherical_poisson, spectral_flux_divergence, GpmasscorMode,
    GpmasscorResult, MassCorrectionConstants, SphericalPoissonResult,
};
pub use workspace::SpectralWorkspace;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[inline]
pub(crate) fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity().saturating_mul(core::mem::size_of::<T>())
}

#[inline]
pub(crate) fn mat_bytes(m: &faer::Mat<f64>) -> usize {
    m.nrows()
        .saturating_mul(m.ncols())
        .saturating_mul(core::mem::size_of::<f64>())
}

#[derive(Debug)]
struct ByteLruEntry<K, V> {
    key: K,
    bytes: usize,
    value: Arc<V>,
}

#[derive(Debug)]
struct ByteLruInner<K, V> {
    total_bytes: usize,
    entries: Vec<ByteLruEntry<K, V>>,
}

/// Thread-safe entry- and byte-bounded LRU cache shared across spectral caches.
#[derive(Debug)]
pub(crate) struct ByteLruCache<K, V> {
    max_entries: AtomicUsize,
    max_bytes: AtomicUsize,
    inner: Mutex<ByteLruInner<K, V>>,
}

impl<K, V> ByteLruCache<K, V> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        let cap = max_entries.max(1);
        let byte_cap = max_bytes.max(1);
        Self {
            max_entries: AtomicUsize::new(cap),
            max_bytes: AtomicUsize::new(byte_cap),
            inner: Mutex::new(ByteLruInner {
                total_bytes: 0,
                entries: Vec::with_capacity(cap),
            }),
        }
    }

    fn evict_excess(guard: &mut ByteLruInner<K, V>, max_entries: usize, max_bytes: usize) {
        while guard.entries.len() > max_entries {
            let removed = guard.entries.remove(0);
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes);
        }
        while guard.entries.len() > 1 && guard.total_bytes > max_bytes {
            let removed = guard.entries.remove(0);
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes);
        }
    }

    pub(crate) fn set_max_entries(&self, max_entries: usize) {
        let cap = max_entries.max(1);
        self.max_entries.store(cap, Ordering::Relaxed);
        let byte_cap = self.max_bytes.load(Ordering::Relaxed).max(1);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::evict_excess(&mut guard, cap, byte_cap);
    }

    pub(crate) fn set_max_bytes(&self, max_bytes: usize) {
        let byte_cap = max_bytes.max(1);
        self.max_bytes.store(byte_cap, Ordering::Relaxed);
        let cap = self.max_entries.load(Ordering::Relaxed).max(1);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::evict_excess(&mut guard, cap, byte_cap);
    }

    pub(crate) fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        let cap = max_entries.max(1);
        let byte_cap = max_bytes.max(1);
        self.max_entries.store(cap, Ordering::Relaxed);
        self.max_bytes.store(byte_cap, Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::evict_excess(&mut guard, cap, byte_cap);
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.total_bytes).unwrap_or(0)
    }

    pub(crate) fn get_by(&self, mut pred: impl FnMut(&K) -> bool) -> Option<Arc<V>> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pos = guard.entries.iter().position(|e| pred(&e.key))?;
        let entry = guard.entries.remove(pos);
        let value = Arc::clone(&entry.value);
        guard.entries.push(entry);
        Some(value)
    }

    pub(crate) fn find_value(&self, mut pred: impl FnMut(&K) -> bool) -> Option<Arc<V>> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entries
            .iter()
            .find(|e| pred(&e.key))
            .map(|e| Arc::clone(&e.value))
    }

    pub(crate) fn insert_or_get(
        &self,
        key: K,
        value: Arc<V>,
        bytes: usize,
        mut pred: impl FnMut(&K, &K) -> bool,
    ) -> Arc<V> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.entries.iter().position(|e| pred(&e.key, &key)) {
            let entry = guard.entries.remove(pos);
            let existing = Arc::clone(&entry.value);
            guard.entries.push(entry);
            return existing;
        }
        let cap = self.max_entries.load(Ordering::Relaxed).max(1);
        let byte_cap = self.max_bytes.load(Ordering::Relaxed).max(1);
        while guard.entries.len() >= cap {
            let removed = guard.entries.remove(0);
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes);
        }
        guard.total_bytes = guard.total_bytes.saturating_add(bytes);
        guard.entries.push(ByteLruEntry {
            key,
            bytes,
            value: Arc::clone(&value),
        });
        while guard.entries.len() > 1 && guard.total_bytes > byte_cap {
            let removed = guard.entries.remove(0);
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes);
        }
        value
    }

    pub(crate) fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.clear();
        guard.total_bytes = 0;
    }
}

/// Return the total estimated memory footprint (in bytes) of all currently cached spectral plans.
pub fn cached_bytes() -> usize {
    engine::try_global_spectral_cache().map_or(0, |c| c.total_bytes())
        + lam::try_global_lam_spectral_cache().map_or(0, |c| c.total_bytes())
        + healpix::try_global_healpix_spectral_cache().map_or(0, |c| c.total_bytes())
        + filter::try_global_stretched_filter_cache().map_or(0, |c| c.total_bytes())
        + schmidt::try_global_schmidt_cache().map_or(0, |c| c.total_bytes())
}
pub use schmidt::{
    geographic_to_schmidt, geographic_to_schmidt_point, schmidt_grid_coordinates,
    schmidt_grid_coordinates_with_quad, schmidt_map_factor_at_geo_point,
    schmidt_map_factor_at_mu_comp, schmidt_map_factor_geo, schmidt_map_factor_per_lat,
    schmidt_rotate_winds_grid_into, schmidt_rotate_winds_into, schmidt_spectral_fit_into,
    schmidt_spectral_regrid_into, schmidt_spectral_regrid_vector_into,
    schmidt_spectral_synthesis_into, schmidt_to_geographic, schmidt_to_geographic_point,
    schmidt_unstretch_mu_and_cos, SchmidtCoordsOutput, SchmidtGridCoordinates, SchmidtParams,
    SchmidtPoint, WindFrame,
};

#[cfg(test)]
pub(crate) static RUNTIME_CONFIG_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[cfg(test)]
pub(crate) fn read_runtime_config_lock() -> std::sync::RwLockReadGuard<'static, ()> {
    RUNTIME_CONFIG_TEST_LOCK
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn with_runtime_config<T>(
    mutate: impl FnOnce(&mut fullpos_core::runtime_config::RuntimeConfig),
    f: impl FnOnce() -> T,
) -> T {
    struct ResetGuard(fullpos_core::runtime_config::RuntimeConfig);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            let _ = fullpos_core::runtime_config::set_runtime_config(self.0);
        }
    }
    let _lock = RUNTIME_CONFIG_TEST_LOCK
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let prev = fullpos_core::runtime_config::snapshot();
    let _guard = ResetGuard(prev);
    let mut next = prev;
    mutate(&mut next);
    fullpos_core::runtime_config::set_runtime_config(next).unwrap();
    f()
}

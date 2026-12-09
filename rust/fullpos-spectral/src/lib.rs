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
pub mod schmidt;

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
pub(crate) static RUNTIME_CONFIG_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev = fullpos_core::runtime_config::snapshot();
    let _guard = ResetGuard(prev);
    let mut next = prev;
    mutate(&mut next);
    fullpos_core::runtime_config::set_runtime_config(next).unwrap();
    f()
}

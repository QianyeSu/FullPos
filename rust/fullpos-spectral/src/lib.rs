//! Standalone Pure-Rust ECMWF `ecTrans` spherical harmonic transform engine.
//!
//! Standalone zero-FFI Pure-Rust implementation with no external Fortran/C library dependencies.
//!
//! Architecture matches authentic ECMWF OpenIFS CY49R1 `ecTrans`:
//! - [`gauss`]: `SUGAW` / `GAWLA` Gauss-Legendre quadrature nodes, weights, and latitudes.
//! - [`geometry`]: `LDFOU2`, `FSC`, `VDTUV`, `UVTVD`, `SPNSDE` spectral geometry and operators.
//! - [`legendre`]: `SUPOL` / `SULEG` associated Legendre polynomials and `LEINV` / `LEDIR` GEMM kernels.
//! - [`fft`]: `FTINV` / `FTDIR` per-latitude-ring real FFT engine for regular & reduced Gaussian grids.
//! - [`engine`]: [`SpectralPlan`], [`SpectralPlanCache`], and typed `f32`/`f64` entry points.

pub mod engine;
pub mod fft;
pub mod gauss;
pub mod geometry;
pub mod legendre;

pub use engine::{
    clear_caches, fit, global_spectral_cache, regrid, synthesis, vector_scalar_diagnostics,
    vordiv_synthesis, SpectralPlan, SpectralPlanCache, SpectralPlanKey, VectorScalarDiagnostics,
    DEFAULT_MAX_CACHED_PLANS,
};
pub use fft::{ftdir, ftinv, RingFftTable};
pub use gauss::{gaussian_latitudes_ecmwf, sugaw, GaussianQuadrature};
pub use geometry::{
    fsc_scalar_ew_derivative, fsc_scale_and_ew_derivative, spnsde, uvtvd, vdtuv, SpectralGeometry,
};
pub use legendre::{ledir, leinv, suleg, suleg_for_geometry, supol, LegendreTable};

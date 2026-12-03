//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS horizontal interpolation crate.
//!
//! Mirrors the authentic OpenIFS horizontal interpolation pipeline:
//! - [`suhow`]: Stencil address & weight computation (`SUHOW1`, `SUHOW2`, `SUHOWLSM`, `SUHOX1`, `SLEXTPOL`, `LASCAW_CLO`, `SUHSLMER`, `LAITRI_WENO`).
//! - [`kernels`]: Low-level point/halo kernels (`FPINT4`, `FPINT12`, `FPINT4X`, `FPAVG`, `FPNEAR`).
//! - [`plan`]: Reusable plans ([`RegularHorizontalPlan`], [`HaloHorizontalPlan`]) and bounded LRU cache API (`FPINT4`, `FPINT12`, `LAQMLIMITER` `cubic_qm`, `LAITRI_WENO` `weno`).
//! - [`masked`]: Mask-aware surface/SST interpolation ([`MaskedHorizontalPlan`], `SUHOWLSM`/`FPINT4X` + nearest-valid fallback).
//! - [`physical`]: Orography-difference surface corrections (`FPCORPHY`/`FPPS`/`FPSATURCAP`), physical bounds clipping (`FPCLIPHY`/`FPCORDYN`/`FPHOR12`), precipitation pre-modification (`FPMODPREC`), and screen-level Monin–Obukhov diagnostics (`FPACHMT`).
//! - [`projection`]: Vector & 2nd-order tensor rotation (`FPTENSOR`/`FPGEO`) and regional map projection grids (Lambert Conformal, Mercator, Polar Stereographic, Rotated Lat-Lon).
//! - [`conservative`]: Authentic ECMWF `MIR` first-order area-weighted conservative regridding (`gridbox` + `HEALPixMethod` power-of-2 quadtree).
//! - [`healpix`]: High-speed, low-memory HEALPix (`H<N>`/`HN<N>`) bilinear & nearest horizontal interpolation.

pub mod conservative;
pub mod healpix;
pub mod kernels;
pub mod masked;
pub mod physical;
pub mod plan;
pub mod projection;
pub mod suhow;

#[cfg(test)]
mod tests;

pub use conservative::{
    apply_conservative_batch, apply_conservative_single, clear_conservative_caches,
    global_conservative_cache, grid_cell_areas, ConservativeGrid, ConservativePlan,
    ConservativePlanCache, MIR_351_TOL_RAD,
};
pub use healpix::{
    clear_healpix_caches, global_healpix_cache, grid_to_healpix_batch, healpix_interpolate_batch,
    healpix_interpolate_single, healpix_pixel_latlon_rad, healpix_to_healpix_batch,
    HealpixInterpMethod, HealpixPlan, HealpixPlanCache,
};

pub use kernels::{
    fpavg_kernel, fpint12_kernel, fpint4_kernel, fpint4x_kernel, fpnear_kernel, Fpint12Inputs,
    Fpint4Inputs, Fpint4xInputs, HaloKernelInputs,
};
pub use masked::{
    clear_masked_caches, global_masked_cache, horizontal_masked_kernel_batch_field_major_for_grid,
    horizontal_masked_kernel_for_grid, MaskedApplyOptions, MaskedHorizontalPlan, MaskedPlanCache,
};
pub use physical::{
    clip_physical_field, correct_surface_orography, diagnose_surface_achmt, foealfa, fphor12_clip,
    modify_precipitation_field, modify_precipitation_field_batch, relative_humidity_from_q,
    saturation_specific_humidity, saturation_vapor_pressure, specific_humidity_from_rh,
    AchmtDiagnostics, AchmtOptions, ClipFieldOptions, Fphor12Mode, OrographyCorrectionOptions,
    OrographyCorrectionOutput, PhysicalFieldKind, DEFAULT_SMASK,
};
pub use plan::{
    clear_caches, global_horizontal_cache, horizontal_halo_kernel, horizontal_halo_kernel_batch,
    horizontal_halo_kernel_batch_for_grid, horizontal_halo_kernel_for_grid,
    horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major,
    horizontal_regular_kernel_batch_field_major_for_grid,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_regular_kernel_batch_for_grid,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode, horizontal_regular_kernel_for_grid,
    horizontal_regular_kernel_for_grid_with_polar_mode, is_regular_stencil_safe_lat,
    HaloHorizontalPlan, HaloPlanKey, HorizontalPlanCache, RegularHorizontalPlan, RegularPlanKey,
    DEFAULT_PUNDEF, MAX_CACHED_PLANS,
};
pub use projection::{
    rotate_tensor_field, rotate_vector_field, scale_tensor_by_map_factor, ProjectedGridGeometry,
    ProjectionSpec,
};
pub use suhow::{
    suhow1, suhow1_for_grid, suhow1_raw, suhow2, suhow2_raw, suhowlsm_bilinear_16_patterns,
    suhowlsm_bilinear_weights, suhowlsm_quadratic12_weights, suhox1, suhox1_for_grid,
    InterpolationMethod, MonotonicMode, PolarMode, SourceRowGrid, Suhow1Raw, Suhow1Weights,
    Suhow2Raw, Suhow2Weights, Suhox1Halo,
};

//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS horizontal interpolation crate.
//!
//! Mirrors the authentic OpenIFS horizontal interpolation pipeline:
//! - [`suhow`]: Stencil address & weight computation (`SUHOW1`, `SUHOW2`, `SUHOX1`, `SLEXTPOL`).
//! - [`kernels`]: Low-level point/halo kernels (`FPINT4`, `FPINT12`, `FPINT4X`, `FPAVG`, `FPNEAR`).
//! - [`plan`]: Reusable plans ([`RegularHorizontalPlan`], [`HaloHorizontalPlan`]) and bounded LRU cache API.

pub mod kernels;
pub mod plan;
pub mod suhow;

#[cfg(test)]
mod tests;

pub use kernels::{
    fpavg_kernel, fpint12_kernel, fpint4_kernel, fpint4x_kernel, fpnear_kernel, Fpint12Inputs,
    Fpint4Inputs, Fpint4xInputs, HaloKernelInputs,
};
pub use plan::{
    clear_caches, global_horizontal_cache, horizontal_halo_kernel, horizontal_halo_kernel_batch,
    horizontal_halo_kernel_batch_for_grid, horizontal_halo_kernel_for_grid,
    horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major,
    horizontal_regular_kernel_batch_field_major_for_grid, horizontal_regular_kernel_batch_for_grid,
    horizontal_regular_kernel_for_grid, is_regular_stencil_safe_lat, HaloHorizontalPlan,
    HaloPlanKey, HorizontalPlanCache, RegularHorizontalPlan, RegularPlanKey, DEFAULT_PUNDEF,
    MAX_CACHED_PLANS,
};
pub use suhow::{
    suhow1, suhow1_for_grid, suhow1_raw, suhow2, suhow2_raw, suhox1, suhox1_for_grid,
    InterpolationMethod, MonotonicMode, SourceRowGrid, Suhow1Raw, Suhow1Weights, Suhow2Raw,
    Suhow2Weights, Suhox1Halo,
};

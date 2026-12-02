//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS horizontal interpolation crate.
//!
//! Mirrors the authentic OpenIFS horizontal interpolation pipeline:
//! - [`suhow`]: Stencil address & weight computation (`SUHOW1`, `SUHOW2`, `SUHOX1`).
//! - [`kernels`]: Low-level point/halo kernels (`FPINT4`, `FPINT12`, `FPAVG`, `FPNEAR`).
//! - [`plan`]: Reusable plans ([`RegularHorizontalPlan`], [`HaloHorizontalPlan`]) and cache API.

pub mod kernels;
pub mod plan;
pub mod suhow;

pub use kernels::{
    fpavg_kernel, fpint12_kernel, fpint4_kernel, fpnear_kernel, Fpint12Inputs, Fpint4Inputs,
    HaloKernelInputs,
};
pub use plan::{
    clear_caches, global_horizontal_cache, horizontal_halo_kernel, horizontal_halo_kernel_batch,
    horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major, HaloHorizontalPlan, HaloPlanKey,
    HorizontalPlanCache, RegularHorizontalPlan, RegularPlanKey,
};
pub use suhow::{
    suhow1, suhow2, suhox1, InterpolationMethod, MonotonicMode, Suhow1Weights, Suhow2Weights,
    Suhox1Halo,
};

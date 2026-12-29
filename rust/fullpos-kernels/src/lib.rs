//! Concrete `opt-level = 3` kernel instantiations and hot FFI loops for `fullpos-py`.
//!
//! Production Python wheels compile `fullpos-py`, `pyo3`, and `numpy` at `opt-level = "z"` to
//! stay compact. Without a dedicated `opt-level = 3` dispatch crate, generic `<T: FullposFloat>`
//! kernels from the five core crates are monomorphized inside `fullpos-py`'s codegen units and
//! inherit LLVM `minsize`/`optsize` attributes, disabling auto-vectorization and loop unrolling.
//!
//! This crate inherits the workspace `opt-level = 3` release and distribution profiles and exports
//! concrete non-generic `f32`/`f64` (and width-erased integer/byte) entry points marked
//! `#[inline(never)]` so ThinLTO preserves full `opt-level = 3` code generation.

pub mod core;
pub mod digest;
pub mod ffi_copy;
pub mod horizontal;
#[cfg(feature = "physics")]
pub mod physics;
pub mod spectral;
pub mod vertical;

/// Unified float marker trait implemented for `f32` and `f64` covering all concrete
/// `opt-level = 3` dispatch traits in `fullpos-kernels`.
#[cfg(feature = "physics")]
pub trait KernelFloat:
    core::CoreFloat
    + horizontal::HorizontalFloat
    + spectral::SpectralFloat
    + vertical::VerticalFloat
    + vertical::VerticalFloatPair<f32>
    + vertical::VerticalFloatPair<f64>
    + physics::PhysicsFloat
{
}

/// Unified float marker trait implemented for `f32` and `f64` covering all concrete
/// `opt-level = 3` dispatch traits in `fullpos-kernels` (without optional `physics`).
#[cfg(not(feature = "physics"))]
pub trait KernelFloat:
    core::CoreFloat
    + horizontal::HorizontalFloat
    + spectral::SpectralFloat
    + vertical::VerticalFloat
    + vertical::VerticalFloatPair<f32>
    + vertical::VerticalFloatPair<f64>
{
}

impl KernelFloat for f32 {}
impl KernelFloat for f64 {}

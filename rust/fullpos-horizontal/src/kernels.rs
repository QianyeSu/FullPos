//! Low-level OpenIFS FULLPOS horizontal interpolation kernels:
//! `FPINT4`, `FPINT12`, `FPAVG`, and `FPNEAR`.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/interpol/fpint4.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpint12.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpavg.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpnear.F90`
//! - `legacy/src/_fpint_wrappers.F90`

use fullpos_core::{FullposError, FullposFloat, Result};

/// Inputs for the low-level OpenIFS `FPINT4` 4-point bilinear interpolation kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fpint4Inputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Stencil base addresses (`KFPROMA x KFPROW`, Fortran column-major, 1-based OpenIFS indices).
    pub kl0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Number of stencil address rows (`KFPROW >= 4`).
    pub kfprow: usize,
    /// Unmasked 4-point weights (`KFPROMA x 4`, Fortran column-major).
    pub pwxx: &'a [T],
    /// Masked 12-point/fallback weights (`KFPROMA x 12`, Fortran column-major).
    pub pwxy: &'a [T],
    /// Target box flags (`KFPROMA`).
    pub kbox: &'a [i32],
    /// Field indices (`KFIELDS`).
    pub kder: &'a [i32],
    /// Buffer mapping indices (`KFLDBUF`).
    pub kdmp: &'a [i32],
    /// Nearest-neighbour fallback flags per field (`KFIELDS`, non-zero = true).
    pub ldnrst: &'a [i32],
    /// Mask-active flags per field (`KFIELDS`, non-zero = true).
    pub ldmask: &'a [i32],
    /// Multi-linear / special mask flag (`LDML`).
    pub ldml: bool,
    /// Undefined/missing fill value (`PUNDEF`, default `1.0e20`).
    pub pundef: T,
}

/// Inputs for the low-level OpenIFS `FPINT12` 12-point quadratic interpolation kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fpint12Inputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Stencil base addresses (`KFPROMA x KFPROW`, Fortran column-major, 1-based OpenIFS indices).
    pub kl0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Number of stencil address rows (`KFPROW >= 4`).
    pub kfprow: usize,
    /// Unmasked 12-point weights (`KFPROMA x 12`, Fortran column-major).
    pub pwxx: &'a [T],
    /// Masked 12-point weights (`KFPROMA x 12`, Fortran column-major).
    pub pwxy: &'a [T],
    /// Target box flags (`KFPROMA`).
    pub kbox: &'a [i32],
    /// Field indices (`KFIELDS`).
    pub kder: &'a [i32],
    /// Buffer mapping indices (`KFLDBUF`).
    pub kdmp: &'a [i32],
    /// Nearest-neighbour fallback flags per field (`KFIELDS`).
    pub ldnrst: &'a [i32],
    /// Monotonicity clamping flags per field (`KFIELDS`).
    pub ldmono: &'a [i32],
    /// Mask-active flags per field (`KFIELDS`).
    pub ldmask: &'a [i32],
    /// Multi-linear / special mask flag (`LDML`).
    pub ldml: bool,
    /// Undefined/missing fill value (`PUNDEF`, default `1.0e20`).
    pub pundef: T,
}

/// Inputs for the low-level OpenIFS `FPAVG` and `FPNEAR` halo interpolation kernels.
#[derive(Debug, Clone, Copy)]
pub struct HaloKernelInputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Halo addresses (`KFPROMA x (2 * KSLWIDE)`, Fortran column-major, 1-based OpenIFS indices).
    pub ks0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Halo half-width (`KSLWIDE >= 1`).
    pub kslwide: usize,
    /// Mask weights (`KFPROMA x KMASKS`, Fortran column-major).
    pub pmask: &'a [T],
    /// Number of mask columns (`KMASKS`).
    pub kmasks: usize,
    /// Mask selector index per field (`KFIELDS`).
    pub kmask: &'a [i32],
    /// Mask-active flags per field (`KFIELDS`).
    pub ldmask: &'a [i32],
    /// Undefined/missing fill value (`PUNDEF`, default `1.0e20`).
    pub pundef: T,
}

/// Execute the OpenIFS `FPINT4` 4-point bilinear interpolation kernel.
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpint4_kernel<T: FullposFloat>(_inputs: &Fpint4Inputs<'_, T>) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::fpint4_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPINT4)",
    ))
}

/// Execute the OpenIFS `FPINT12` 12-point bi-quadratic interpolation kernel (with optional monotonicity).
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpint12_kernel<T: FullposFloat>(_inputs: &Fpint12Inputs<'_, T>) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::fpint12_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPINT12)",
    ))
}

/// Execute the OpenIFS `FPAVG` halo averaging kernel.
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpavg_kernel<T: FullposFloat>(_inputs: &HaloKernelInputs<'_, T>) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::fpavg_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPAVG)",
    ))
}

/// Execute the OpenIFS `FPNEAR` halo nearest-neighbour kernel.
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpnear_kernel<T: FullposFloat>(_inputs: &HaloKernelInputs<'_, T>) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::fpnear_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPNEAR)",
    ))
}

//! Precision abstraction (`f32` / `f64`) and parallel dispatch threshold.

use core::fmt::Debug;

/// Minimum element/work count before dispatching Rayon parallel loops.
///
/// Below this threshold, sequential execution avoids thread-pool synchronization
/// overhead on small test grids (e.g., `N4`, `O16`, single vertical columns).
pub const PAR_WORK_THRESHOLD: usize = 16_384;

/// Borrowed precision-tagged view of a homogeneous `f32` or `f64` slice.
#[derive(Debug, Clone, Copy)]
pub enum FloatSliceRef<'a> {
    /// Single-precision slice (`&[f32]`).
    F32(&'a [f32]),
    /// Double-precision slice (`&[f64]`).
    F64(&'a [f64]),
}

/// Mutably borrowed precision-tagged view of a homogeneous `f32` or `f64` slice.
#[derive(Debug)]
pub enum FloatSliceMut<'a> {
    /// Single-precision mutable slice (`&mut [f32]`).
    F32(&'a mut [f32]),
    /// Double-precision mutable slice (`&mut [f64]`).
    F64(&'a mut [f64]),
}

/// Floating-point scalar trait supported natively across FULLPOS kernels.
///
/// OpenIFS CY49R1 supports both single (`f32`, `JPRS`) and double (`f64`, `JPRD`)
/// working precision. Geometry setup and sensitive quadrature/thermodynamic steps
/// can widen via [`FullposFloat::to_f64`] and narrow back via [`FullposFloat::from_f64`],
/// while precision-aware tolerances (such as CY49R1 `PPLTW` `ZSECUR = EPSILON * 1000`)
/// use [`FullposFloat::EPSILON`].
pub trait FullposFloat: Copy + Clone + Send + Sync + PartialOrd + Debug + 'static {
    /// Additive identity (`0.0`).
    const ZERO: Self;
    /// Multiplicative identity (`1.0`).
    const ONE: Self;
    /// Machine epsilon (`f32::EPSILON` or `f64::EPSILON`), matching Fortran `EPSILON(1.0_JPRB)`.
    const EPSILON: Self;

    /// Return `0.0`.
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    /// Return `1.0`.
    #[inline]
    fn one() -> Self {
        Self::ONE
    }

    /// Convert to double precision (`f64`).
    fn to_f64(self) -> f64;

    /// Convert from double precision (`f64`).
    fn from_f64(value: f64) -> Self;

    /// Return `true` if neither `NaN` nor infinite.
    fn is_finite(self) -> bool;

    /// Return the absolute value.
    fn abs(self) -> Self;

    /// Return the smaller of two values (IEEE `min`).
    fn min_val(self, other: Self) -> Self;

    /// Return the larger of two values (IEEE `max`).
    fn max_val(self, other: Self) -> Self;

    /// View `slice` as a typed [`FloatSliceRef`] without runtime `TypeId` or raw pointer casts.
    fn as_float_slice(slice: &[Self]) -> FloatSliceRef<'_>;

    /// View `slice` as a typed [`FloatSliceMut`] without runtime `TypeId` or raw pointer casts.
    fn as_float_slice_mut(slice: &mut [Self]) -> FloatSliceMut<'_>;
}

impl FullposFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = f32::EPSILON;

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    #[inline]
    fn abs(self) -> Self {
        f32::abs(self)
    }

    #[inline]
    fn min_val(self, other: Self) -> Self {
        f32::min(self, other)
    }

    #[inline]
    fn max_val(self, other: Self) -> Self {
        f32::max(self, other)
    }

    #[inline(always)]
    fn as_float_slice(slice: &[Self]) -> FloatSliceRef<'_> {
        FloatSliceRef::F32(slice)
    }

    #[inline(always)]
    fn as_float_slice_mut(slice: &mut [Self]) -> FloatSliceMut<'_> {
        FloatSliceMut::F32(slice)
    }
}

impl FullposFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = f64::EPSILON;

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }

    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }

    #[inline]
    fn min_val(self, other: Self) -> Self {
        f64::min(self, other)
    }

    #[inline]
    fn max_val(self, other: Self) -> Self {
        f64::max(self, other)
    }

    #[inline(always)]
    fn as_float_slice(slice: &[Self]) -> FloatSliceRef<'_> {
        FloatSliceRef::F64(slice)
    }

    #[inline(always)]
    fn as_float_slice_mut(slice: &mut [Self]) -> FloatSliceMut<'_> {
        FloatSliceMut::F64(slice)
    }
}

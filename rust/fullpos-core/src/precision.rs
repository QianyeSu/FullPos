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

impl<'a> FloatSliceRef<'a> {
    /// Total number of elements in the borrowed slice.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Return `true` if the borrowed slice has length zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a subslice spanning `start..end`.
    #[inline]
    pub fn subslice(&self, start: usize, end: usize) -> FloatSliceRef<'a> {
        match self {
            Self::F32(s) => FloatSliceRef::F32(&s[start..end]),
            Self::F64(s) => FloatSliceRef::F64(&s[start..end]),
        }
    }

    /// Read element `index` widened to `f64`.
    #[inline(always)]
    pub fn get_f64(&self, index: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[index]),
            Self::F64(s) => s[index],
        }
    }
}

/// Borrowed mutable precision-tagged view of a homogeneous `f32` or `f64` slice.
#[derive(Debug)]
pub enum FloatSliceMut<'a> {
    /// Single-precision mutable slice (`&mut [f32]`).
    F32(&'a mut [f32]),
    /// Double-precision mutable slice (`&mut [f64]`).
    F64(&'a mut [f64]),
}

impl<'a> FloatSliceMut<'a> {
    /// Total number of elements in the borrowed mutable slice.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Return `true` if the borrowed mutable slice has length zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Split `self` into two disjoint mutable subslices at `mid`.
    #[inline]
    pub fn split_at_mut(self, mid: usize) -> (FloatSliceMut<'a>, FloatSliceMut<'a>) {
        match self {
            Self::F32(s) => {
                let (a, b) = s.split_at_mut(mid);
                (FloatSliceMut::F32(a), FloatSliceMut::F32(b))
            }
            Self::F64(s) => {
                let (a, b) = s.split_at_mut(mid);
                (FloatSliceMut::F64(a), FloatSliceMut::F64(b))
            }
        }
    }

    /// Reborrow a mutable subslice spanning `start..end`.
    #[inline]
    pub fn subslice_mut(&mut self, start: usize, end: usize) -> FloatSliceMut<'_> {
        match self {
            Self::F32(s) => FloatSliceMut::F32(&mut s[start..end]),
            Self::F64(s) => FloatSliceMut::F64(&mut s[start..end]),
        }
    }

    /// Copy `src` (`f64`) into the destination slice, narrowing only for `F32`.
    #[inline]
    pub fn write_from_f64(&mut self, src: &[f64]) {
        match self {
            Self::F32(dst) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_from_f64 destination length mismatch"
                );
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v as f32;
                }
            }
            Self::F64(dst) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_from_f64 destination length mismatch"
                );
                dst.copy_from_slice(src);
            }
        }
    }

    /// Copy `src` (`f64`) scaled by `factor` into the destination slice.
    #[inline]
    pub fn write_scaled_from_f64(&mut self, src: &[f64], factor: f64) {
        match self {
            Self::F32(dst) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_scaled_from_f64 destination length mismatch"
                );
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = (v * factor) as f32;
                }
            }
            Self::F64(dst) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_scaled_from_f64 destination length mismatch"
                );
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v * factor;
                }
            }
        }
    }

    /// Copy `src` (`f64`) multiplied per-point by `gm` (or `gm * gm` when `sq`) into `self`.
    #[inline]
    pub fn write_point_scaled_from_f64(&mut self, src: &[f64], gm: &[f64], sq: bool) {
        assert_eq!(
            gm.len(),
            src.len(),
            "write_point_scaled_from_f64 map factor length mismatch"
        );
        match (self, sq) {
            (Self::F32(dst), true) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_point_scaled_from_f64 destination length mismatch"
                );
                for ((d, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gm.iter()) {
                    *d = (v * g * g) as f32;
                }
            }
            (Self::F32(dst), false) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_point_scaled_from_f64 destination length mismatch"
                );
                for ((d, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gm.iter()) {
                    *d = (v * g) as f32;
                }
            }
            (Self::F64(dst), true) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_point_scaled_from_f64 destination length mismatch"
                );
                for ((d, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gm.iter()) {
                    *d = v * g * g;
                }
            }
            (Self::F64(dst), false) => {
                assert_eq!(
                    dst.len(),
                    src.len(),
                    "write_point_scaled_from_f64 destination length mismatch"
                );
                for ((d, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gm.iter()) {
                    *d = v * g;
                }
            }
        }
    }
}

impl<'a> From<&'a [f32]> for FloatSliceRef<'a> {
    #[inline]
    fn from(slice: &'a [f32]) -> Self {
        Self::F32(slice)
    }
}

impl<'a> From<&'a [f64]> for FloatSliceRef<'a> {
    #[inline]
    fn from(slice: &'a [f64]) -> Self {
        Self::F64(slice)
    }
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

    /// Branchlessly return `self` bit-identically if finite (preserving `-0.0` and subnormals),
    /// or `NaN` if `±Inf` or `NaN`, via IEEE-754 `self - (self - self)`.
    fn finite_or_nan(self) -> Self;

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

    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn finite_or_nan(self) -> Self {
        self - (self - self)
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

    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn finite_or_nan(self) -> Self {
        self - (self - self)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "destination length mismatch")]
    fn f32_write_from_f64_rejects_length_mismatch() {
        let mut dst = [0.0_f32; 2];
        let mut view = FloatSliceMut::F32(&mut dst);
        view.write_from_f64(&[1.0_f64, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "destination length mismatch")]
    fn f32_write_scaled_rejects_length_mismatch() {
        let mut dst = [0.0_f32; 3];
        let mut view = FloatSliceMut::F32(&mut dst);
        view.write_scaled_from_f64(&[1.0_f64, 2.0], 2.0);
    }

    #[test]
    #[should_panic(expected = "map factor length mismatch")]
    fn f32_write_point_scaled_rejects_gm_mismatch() {
        let mut dst = [0.0_f32; 2];
        let mut view = FloatSliceMut::F32(&mut dst);
        view.write_point_scaled_from_f64(&[1.0_f64, 2.0], &[3.0_f64], false);
    }

    #[test]
    #[should_panic(expected = "destination length mismatch")]
    fn f64_write_point_scaled_rejects_dst_mismatch() {
        let mut dst = [0.0_f64; 1];
        let mut view = FloatSliceMut::F64(&mut dst);
        view.write_point_scaled_from_f64(&[1.0_f64, 2.0], &[3.0_f64, 4.0], true);
    }
}

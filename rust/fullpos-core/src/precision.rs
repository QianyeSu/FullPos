//! Precision abstraction (`f32` / `f64`) and parallel dispatch threshold.

use core::fmt::Debug;
use core::ops::Range;

use crate::error::{FullposError, Result};
use crate::streaming::StackScratchBuf;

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
    /// Construct a [`FloatSliceRef`] from any `&[T]` where `T: FullposFloat`.
    #[inline(always)]
    pub fn from_slice<T: FullposFloat>(slice: &'a [T]) -> Self {
        T::as_float_slice(slice)
    }

    /// Number of elements in the underlying slice.
    #[inline(always)]
    pub fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Return `true` when the underlying slice has zero elements.
    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Return `true` if this slice holds `f32` values.
    #[inline(always)]
    pub fn is_f32(self) -> bool {
        matches!(self, Self::F32(_))
    }

    /// Return `true` if this slice holds `f64` values.
    #[inline(always)]
    pub fn is_f64(self) -> bool {
        matches!(self, Self::F64(_))
    }

    /// Borrow the underlying `&[f32]` slice, returning an error if `self` is `F64`.
    #[inline]
    pub fn as_f32(self) -> Result<&'a [f32]> {
        match self {
            Self::F32(s) => Ok(s),
            Self::F64(_) => Err(FullposError::InvalidArgument(
                "expected float32 buffer".to_owned(),
            )),
        }
    }

    /// Borrow the underlying `&[f64]` slice, returning an error if `self` is `F32`.
    #[inline]
    pub fn as_f64(self) -> Result<&'a [f64]> {
        match self {
            Self::F64(s) => Ok(s),
            Self::F32(_) => Err(FullposError::InvalidArgument(
                "expected float64 buffer".to_owned(),
            )),
        }
    }

    /// Return a subslice covering `start..end`.
    #[inline(always)]
    pub fn slice(self, start: usize, end: usize) -> Self {
        match self {
            Self::F32(s) => Self::F32(&s[start..end]),
            Self::F64(s) => Self::F64(&s[start..end]),
        }
    }

    /// Return a subslice covering `range`.
    #[inline(always)]
    pub fn subslice(self, range: Range<usize>) -> Self {
        match self {
            Self::F32(s) => Self::F32(&s[range]),
            Self::F64(s) => Self::F64(&s[range]),
        }
    }

    /// Read element `idx` widened to `f64`.
    #[inline(always)]
    pub fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[idx]),
            Self::F64(s) => s[idx],
        }
    }

    /// Borrow `self[range]` zero-copy when `F64`, or widen into `scratch[..range.len()]` when `F32`.
    #[inline]
    pub fn read_f64<'b>(self, range: Range<usize>, scratch: &'b mut [f64]) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => &s[range],
            Self::F32(s) => {
                let src = &s[range];
                let dst = &mut scratch[..src.len()];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
                dst
            }
        }
    }

    /// Borrow `self[start..start + len]` zero-copy when `F64`, or widen into an L1-resident
    /// [`StackScratchBuf`] when `F32`.
    #[inline]
    pub fn read_slice_f64<'b, const N: usize>(
        self,
        start: usize,
        len: usize,
        buf: &'b mut StackScratchBuf<N>,
    ) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => &s[start..start + len],
            Self::F32(s) => {
                let dst = buf.as_mut_slice(len);
                for (d, &v) in dst.iter_mut().zip(&s[start..start + len]) {
                    *d = f64::from(v);
                }
                dst
            }
        }
    }

    /// Borrow 4 contiguous columns of length `nlev` starting at `off0` zero-copy when `F64`,
    /// or widen all `4 * nlev` elements into `buf` when `F32`.
    #[inline]
    pub fn read_4cols_f64<'b, const N: usize>(
        self,
        off0: usize,
        nlev: usize,
        buf: &'b mut StackScratchBuf<N>,
    ) -> (&'b [f64], &'b [f64], &'b [f64], &'b [f64])
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => (
                &s[off0..off0 + nlev],
                &s[off0 + nlev..off0 + 2 * nlev],
                &s[off0 + 2 * nlev..off0 + 3 * nlev],
                &s[off0 + 3 * nlev..off0 + 4 * nlev],
            ),
            Self::F32(s) => {
                let total = 4 * nlev;
                let dst = buf.as_mut_slice(total);
                for (d, &v) in dst.iter_mut().zip(&s[off0..off0 + total]) {
                    *d = f64::from(v);
                }
                let (c0, rest) = dst.split_at(nlev);
                let (c1, rest) = rest.split_at(nlev);
                let (c2, c3) = rest.split_at(nlev);
                (c0, c1, c2, c3)
            }
        }
    }

    /// Gather a `(p_nlev, tile_cols)` strided N-D tile into column-major `dst[lj * p_nlev + k]`,
    /// widening `f32` to `f64` on the fly.
    #[inline]
    pub fn gather_nd_tile(
        self,
        o: usize,
        col_start: usize,
        tile_cols: usize,
        p_nlev: usize,
        n_inner: usize,
        dst: &mut [f64],
    ) {
        let p_base = o * p_nlev * n_inner + col_start;
        match self {
            Self::F64(s) => {
                for k in 0..p_nlev {
                    let row = &s[p_base + k * n_inner..p_base + k * n_inner + tile_cols];
                    for (lj, &val) in row.iter().enumerate() {
                        dst[lj * p_nlev + k] = val;
                    }
                }
            }
            Self::F32(s) => {
                for k in 0..p_nlev {
                    let row = &s[p_base + k * n_inner..p_base + k * n_inner + tile_cols];
                    for (lj, &val) in row.iter().enumerate() {
                        dst[lj * p_nlev + k] = f64::from(val);
                    }
                }
            }
        }
    }

    /// Scatter a contiguous row slice `self[start..start + tile_len]` into column-major
    /// `dst[lj * nlev + k]`, widening `f32` to `f64`.
    #[inline]
    pub fn copy_strided_row(
        self,
        start: usize,
        tile_len: usize,
        nlev: usize,
        dst: &mut [f64],
        k: usize,
    ) {
        match self {
            Self::F64(s) => {
                for (lj, &val) in s[start..start + tile_len].iter().enumerate() {
                    dst[lj * nlev + k] = val;
                }
            }
            Self::F32(s) => {
                for (lj, &val) in s[start..start + tile_len].iter().enumerate() {
                    dst[lj * nlev + k] = f64::from(val);
                }
            }
        }
    }

    /// Copy/widen `self[start..start + nlev]` into `dst[..nlev]`.
    #[inline]
    pub fn copy_col(self, start: usize, nlev: usize, dst: &mut [f64]) {
        match self {
            Self::F64(s) => dst[..nlev].copy_from_slice(&s[start..start + nlev]),
            Self::F32(s) => {
                for (d, &val) in dst[..nlev].iter_mut().zip(&s[start..start + nlev]) {
                    *d = f64::from(val);
                }
            }
        }
    }

    /// Copy/widen `self[start..start + dst.len()]` into `dst`.
    #[inline]
    pub fn copy_range_to_f64(self, start: usize, dst: &mut [f64]) {
        let len = dst.len();
        match self {
            Self::F64(s) => dst.copy_from_slice(&s[start..start + len]),
            Self::F32(s) => {
                for (d, &val) in dst.iter_mut().zip(&s[start..start + len]) {
                    *d = f64::from(val);
                }
            }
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
    /// Construct a [`FloatSliceMut`] from any `&mut [T]` where `T: FullposFloat`.
    #[inline(always)]
    pub fn from_slice<T: FullposFloat>(slice: &'a mut [T]) -> Self {
        T::as_float_slice_mut(slice)
    }

    /// Number of elements in the underlying slice.
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Return `true` when the underlying slice has zero elements.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return `true` if this slice holds `f32` values.
    #[inline(always)]
    pub fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    /// Return `true` if this slice holds `f64` values.
    #[inline(always)]
    pub fn is_f64(&self) -> bool {
        matches!(self, Self::F64(_))
    }

    /// Write an `f64` value at `idx`, narrowing to `f32` when `self` is `F32`.
    #[inline(always)]
    pub fn set_f64(&mut self, idx: usize, val: f64) {
        match self {
            Self::F32(s) => s[idx] = val as f32,
            Self::F64(s) => s[idx] = val,
        }
    }

    /// Write `src` into `self[offset..offset + src.len()]`, narrowing to `f32` when `self` is `F32`.
    #[inline]
    pub fn write_from_f64(&mut self, offset: usize, src: &[f64]) {
        let len = src.len();
        match self {
            Self::F64(dst) => dst[offset..offset + len].copy_from_slice(src),
            Self::F32(dst) => {
                for (d, &v) in dst[offset..offset + len].iter_mut().zip(src.iter()) {
                    *d = v as f32;
                }
            }
        }
    }

    /// Reborrow `self` with a shorter lifetime.
    #[inline(always)]
    pub fn reborrow(&mut self) -> FloatSliceMut<'_> {
        match self {
            Self::F32(s) => FloatSliceMut::F32(s),
            Self::F64(s) => FloatSliceMut::F64(s),
        }
    }

    /// Borrow a mutable subslice covering `range`.
    #[inline(always)]
    pub fn subslice_mut(&mut self, range: core::ops::Range<usize>) -> FloatSliceMut<'_> {
        match self {
            Self::F32(s) => FloatSliceMut::F32(&mut s[range]),
            Self::F64(s) => FloatSliceMut::F64(&mut s[range]),
        }
    }

    /// Split `self` into two disjoint mutable views at `mid`.
    #[inline]
    pub fn split_at_mut(self, mid: usize) -> (Self, Self) {
        match self {
            Self::F32(s) => {
                let (a, b) = s.split_at_mut(mid);
                (Self::F32(a), Self::F32(b))
            }
            Self::F64(s) => {
                let (a, b) = s.split_at_mut(mid);
                (Self::F64(a), Self::F64(b))
            }
        }
    }

    /// Split `self` into non-overlapping mutable chunks of at most `chunk_size` elements.
    #[inline]
    pub fn split_chunks_mut(self, chunk_size: usize) -> Vec<Self> {
        match self {
            Self::F32(s) => s.chunks_mut(chunk_size).map(Self::F32).collect(),
            Self::F64(s) => s.chunks_mut(chunk_size).map(Self::F64).collect(),
        }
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

    /// Return the absolute value.
    fn abs(self) -> Self;

    /// Return the smaller of two values (IEEE `min`).
    fn min_val(self, other: Self) -> Self;

    /// Return the larger of two values (IEEE `max`).
    fn max_val(self, other: Self) -> Self;

    /// View `slice` as a typed [`FloatSliceRef`] without runtime `TypeId` or raw pointer casts.
    fn as_float_slice(slice: &[Self]) -> FloatSliceRef<'_>;

    /// View `slice` as a mutable typed [`FloatSliceMut`] without runtime `TypeId` or raw pointer casts.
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

/// Precision-erased mutable view of a disjoint column tile in a `(nlev, ncol)` output matrix.
///
/// Wraps [`crate::ColTileMut`] so column-major `f64` kernels can write tiled outputs into
/// either `f32` or `f64` destination buffers without monomorphizing the tile loop over `T`.
pub enum FloatColTileMut<'a> {
    /// Mutable `f32` column tile.
    F32(crate::ColTileMut<'a, f32>),
    /// Mutable `f64` column tile.
    F64(crate::ColTileMut<'a, f64>),
}

impl FloatColTileMut<'_> {
    /// Global starting column index `j0` of this tile.
    #[inline(always)]
    pub fn col_start(&self) -> usize {
        match self {
            Self::F32(t) => t.col_start(),
            Self::F64(t) => t.col_start(),
        }
    }

    /// Number of columns in this tile.
    #[inline(always)]
    pub fn width(&self) -> usize {
        match self {
            Self::F32(t) => t.width(),
            Self::F64(t) => t.width(),
        }
    }

    /// Write `value` (cast to `f32` when `Self::F32`) at `(level, local_col)`.
    #[inline(always)]
    pub fn set_local_f64(&mut self, level: usize, local_col: usize, value: f64) {
        match self {
            Self::F32(t) => t.set_local(level, local_col, value as f32),
            Self::F64(t) => t.set_local(level, local_col, value),
        }
    }

    /// Write an entire `nlev`-length `f64` column into `local_col`.
    #[inline(always)]
    pub fn write_col_f64(&mut self, local_col: usize, src: &[f64]) {
        match self {
            Self::F32(t) => t.write_col_f64(local_col, src),
            Self::F64(t) => t.write_col_f64(local_col, src),
        }
    }

    /// Fill every level of `local_col` with `val` (cast to `f32` when `Self::F32`).
    #[inline(always)]
    pub fn fill_col_f64(&mut self, local_col: usize, val: f64) {
        match self {
            Self::F32(t) => t.fill_col(local_col, val as f32),
            Self::F64(t) => t.fill_col(local_col, val),
        }
    }

    /// Scatter a column-major `(sub_w, nlev)` `f64` micro-tile into local columns
    /// `[local_col_off .. local_col_off + sub_w]`.
    #[inline]
    pub fn scatter_tile_f64(&mut self, local_col_off: usize, sub_w: usize, src_col_major: &[f64]) {
        match self {
            Self::F32(t) => t.scatter_tile_f64(local_col_off, sub_w, src_col_major),
            Self::F64(t) => t.scatter_tile_f64(local_col_off, sub_w, src_col_major),
        }
    }
}

/// Gather a level-major `(nlev, ncol)` [`FloatSliceRef`] sub-tile `[col_off .. col_off + sub_w]`
/// into column-major `dst[mj * nlev + k]`, widening `f32` to `f64` on the fly.
#[inline]
pub fn gather_level_major_tile_ref_f64(
    src: FloatSliceRef<'_>,
    nlev: usize,
    ncol: usize,
    col_off: usize,
    sub_w: usize,
    dst: &mut [f64],
) {
    match src {
        FloatSliceRef::F32(s) => {
            crate::gather_level_major_tile_f64(s, nlev, ncol, col_off, sub_w, dst)
        }
        FloatSliceRef::F64(s) => {
            crate::gather_level_major_tile_f64(s, nlev, ncol, col_off, sub_w, dst)
        }
    }
}

/// Split a mutable `(nlev, ncol)` level-major buffer into disjoint [`FloatColTileMut`] tiles
/// of at most `tile_cols` columns each.
pub fn split_float_col_tiles(
    buf: FloatSliceMut<'_>,
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> crate::Result<Vec<FloatColTileMut<'_>>> {
    match buf {
        FloatSliceMut::F32(s) => Ok(crate::split_col_tiles(s, nlev, ncol, tile_cols)?
            .into_iter()
            .map(FloatColTileMut::F32)
            .collect()),
        FloatSliceMut::F64(s) => Ok(crate::split_col_tiles(s, nlev, ncol, tile_cols)?
            .into_iter()
            .map(FloatColTileMut::F64)
            .collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_slice_ref_zero_copy_f64_and_widen_f32() {
        let data_f64 = [1.25_f64, -2.5, 3.75, f64::NAN];
        let r64 = FloatSliceRef::from_slice(&data_f64);
        assert!(r64.is_f64() && !r64.is_f32());
        assert_eq!(r64.len(), 4);
        let mut buf = StackScratchBuf::<8>::new();
        let borrowed = r64.read_slice_f64(1, 2, &mut buf);
        // Zero-copy: pointer matches original f64 slice
        assert_eq!(borrowed.as_ptr(), data_f64[1..3].as_ptr());
        assert_eq!(borrowed, &[-2.5, 3.75]);

        let data_f32 = [1.25_f32, -2.5, 3.75, f32::NAN];
        let r32 = FloatSliceRef::from_slice(&data_f32);
        assert!(r32.is_f32() && !r32.is_f64());
        let widened = r32.read_slice_f64(0, 4, &mut buf);
        assert_eq!(widened[0], 1.25);
        assert_eq!(widened[1], -2.5);
        assert_eq!(widened[2], 3.75);
        assert!(widened[3].is_nan());
    }

    #[test]
    fn float_slice_mut_write_and_split() {
        let mut out_f32 = [0.0_f32; 4];
        {
            let mut m = FloatSliceMut::from_slice(&mut out_f32);
            m.write_from_f64(1, &[2.5, -3.25]);
            m.set_f64(0, 1.0);
        }
        assert_eq!(out_f32, [1.0, 2.5, -3.25, 0.0]);
    }
}

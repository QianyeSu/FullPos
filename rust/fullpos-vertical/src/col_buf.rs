//! Shared type-erased float input slices and per-worker L1-resident column widening buffers.
//!
//! Allows tiled/Rayon vertical kernels in [`crate::targets`] and [`crate::diagnostics`] to
//! compile once against concrete `&[f64]` column slices while streaming `f32` or `f64` 3D arrays
//! directly without full-grid temporary copies.

use fullpos_core::{FloatSliceRef, FullposFloat};

/// Type-erased read-only input slice (`f32` or `f64`) so tiled/Rayon kernels compile once
/// instead of duplicating LLVM codegen across `T = f32 / f64`.
#[derive(Clone, Copy)]
pub(crate) enum FloatSliceIn<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> FloatSliceIn<'a> {
    #[inline]
    pub(crate) fn from_slice<T: FullposFloat>(slice: &'a [T]) -> Self {
        Self::from_ref(T::as_float_slice(slice))
    }

    #[inline]
    pub(crate) fn from_ref(slice: FloatSliceRef<'a>) -> Self {
        match slice {
            FloatSliceRef::F32(s) => Self::F32(s),
            FloatSliceRef::F64(s) => Self::F64(s),
        }
    }

    #[inline(always)]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Borrow `self[start..start + len]` as `&[f64]` without copying when `F64`,
    /// or widen `F32` into worker-reused `scratch` and return `&scratch[..len]`.
    #[inline(always)]
    pub(crate) fn read_col_into<'b>(
        self,
        start: usize,
        len: usize,
        scratch: &'b mut ColBuf,
    ) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => &s[start..start + len],
            Self::F32(s) => {
                let dst = scratch.as_mut_slice(len);
                let src = &s[start..start + len];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
                dst
            }
        }
    }
}

/// Worker-reused `f64` column buffer (`[f64; 256]` stack for `<= 256` levels, `Empty` when unused).
#[expect(
    clippy::large_enum_variant,
    reason = "inline 256-level stack buffer avoids per-worker heap allocation on standard <=256-level grids"
)]
pub(crate) enum ColBuf {
    Empty,
    Stack([f64; 256]),
    Heap(Vec<f64>),
}

impl ColBuf {
    #[inline]
    pub(crate) fn for_slice(slice: FloatSliceIn<'_>, len: usize) -> Self {
        match slice {
            FloatSliceIn::F64(_) => Self::Empty,
            FloatSliceIn::F32(_) if len <= 256 => Self::Stack([0.0; 256]),
            FloatSliceIn::F32(_) => Self::Heap(vec![0.0; len]),
        }
    }

    #[inline]
    pub(crate) fn for_opt_slice(slice: Option<FloatSliceIn<'_>>, len: usize) -> Self {
        match slice {
            Some(s) => Self::for_slice(s, len),
            None => Self::Empty,
        }
    }

    #[inline]
    pub(crate) fn for_f64(len: usize) -> Self {
        if len <= 256 {
            Self::Stack([0.0; 256])
        } else {
            Self::Heap(vec![0.0; len])
        }
    }

    #[inline]
    pub(crate) fn for_f64_out(len: usize, is_f32: bool) -> Self {
        if is_f32 {
            Self::for_f64(len)
        } else {
            Self::Empty
        }
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self, len: usize) -> &[f64] {
        match self {
            Self::Empty => &[],
            Self::Stack(arr) => &arr[..len],
            Self::Heap(vec) => &vec[..len],
        }
    }

    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self, len: usize) -> &mut [f64] {
        match self {
            Self::Empty => &mut [],
            Self::Stack(arr) => &mut arr[..len],
            Self::Heap(vec) => &mut vec[..len],
        }
    }
}

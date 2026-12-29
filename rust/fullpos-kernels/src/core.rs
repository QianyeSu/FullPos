//! Concrete `opt-level = 3` dispatch entry points for `fullpos-core` layout and HEALPix kernels.

use fullpos_core::{
    apply_optional_mask_to_nan, healpix_reorder_batch, pack_c_contiguous, pack_strided,
    unpack_c_contiguous, unpack_strided_2d, ColumnLayout, HealpixGridSpec, HealpixOrder, Result,
    SyncConstBytePtr,
};

macro_rules! define_pod_layout_kernels {
    ($($pack_c:ident, $pack_s:ident, $unpack_c:ident, $unpack_s:ident => $ty:ty);+ $(;)?) => {
        $(
            /// Pack a C-contiguous slice into 2D column layout at `opt-level = 3`.
            #[inline(never)]
            pub fn $pack_c(
                src: &[$ty],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                layout: ColumnLayout,
            ) -> Vec<$ty> {
                pack_c_contiguous(src, n_outer, nlev, n_inner, layout, |x| x)
            }

            /// Pack an arbitrarily strided buffer into 2D column layout at `opt-level = 3`.
            ///
            /// # Safety
            /// `src_p` must be valid for all byte offsets described by `shape` and `strides`.
            #[inline(never)]
            pub unsafe fn $pack_s(
                src_p: SyncConstBytePtr,
                shape: &[usize],
                strides: &[isize],
                v_axis: usize,
                layout: ColumnLayout,
            ) -> Vec<$ty> {
                // SAFETY: Forwarded from caller's pointer/shape/stride validity guarantee.
                unsafe { pack_strided::<$ty, $ty>(src_p, shape, strides, v_axis, layout, |x| x) }
            }

            /// Unpack a C-contiguous 2D column layout into N-D C-contiguous order at `opt-level = 3`.
            #[inline(never)]
            pub fn $unpack_c(
                src: &[$ty],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                layout: ColumnLayout,
            ) -> Vec<$ty> {
                unpack_c_contiguous(src, n_outer, nlev, n_inner, layout)
            }

            /// Unpack a strided 2D column layout into N-D C-contiguous order at `opt-level = 3`.
            ///
            /// # Safety
            /// `src_p` must be valid for all byte offsets described by `(rows, cols, s0, s1)`.
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn $unpack_s(
                src_p: SyncConstBytePtr,
                rows: usize,
                cols: usize,
                s0: isize,
                s1: isize,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                layout: ColumnLayout,
            ) -> Vec<$ty> {
                // SAFETY: Forwarded from caller's pointer/shape/stride validity guarantee.
                unsafe {
                    unpack_strided_2d::<$ty>(
                        src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout,
                    )
                }
            }
        )+
    };
}

/// Reinterpret a `Vec<A>` as `Vec<B>` when both are POD types with identical size and alignment.
#[inline]
unsafe fn cast_vec_pod<A: Copy, B: Copy>(v: Vec<A>) -> Vec<B> {
    const {
        assert!(std::mem::size_of::<A>() == std::mem::size_of::<B>());
        assert!(std::mem::align_of::<A>() == std::mem::align_of::<B>());
    }
    let mut v = std::mem::ManuallyDrop::new(v);
    let ptr = v.as_mut_ptr().cast::<B>();
    let len = v.len();
    let cap = v.capacity();
    // SAFETY: Caller guarantees every bit pattern of `A` is valid for `B`, and
    // compile-time assertions guarantee identical size and alignment for the global allocator.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

define_pod_layout_kernels!(
    pack_c_contiguous_u8,  pack_strided_u8,  unpack_c_contiguous_u8,  unpack_strided_2d_u8  => u8;
    pack_c_contiguous_u32, pack_strided_u32, unpack_c_contiguous_u32, unpack_strided_2d_u32 => u32;
    pack_c_contiguous_u64, pack_strided_u64, unpack_c_contiguous_u64, unpack_strided_2d_u64 => u64;
);

macro_rules! define_pod_layout_alias {
    (
        $pack_c:ident -> $pack_c_raw:ident,
        $pack_s:ident -> $pack_s_raw:ident,
        $unpack_c:ident -> $unpack_c_raw:ident,
        $unpack_s:ident -> $unpack_s_raw:ident
        => $ty:ty as $raw:ty
    ) => {
        /// Pack a C-contiguous slice into 2D column layout at `opt-level = 3`.
        #[inline]
        pub fn $pack_c(
            src: &[$ty],
            n_outer: usize,
            nlev: usize,
            n_inner: usize,
            layout: ColumnLayout,
        ) -> Vec<$ty> {
            let raw_src = {
                // SAFETY: `$ty` and `$raw` are POD scalars with identical size and alignment.
                unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<$raw>(), src.len()) }
            };
            let out = $pack_c_raw(raw_src, n_outer, nlev, n_inner, layout);
            // SAFETY: Every bit pattern of `$raw` is a valid `$ty`.
            unsafe { cast_vec_pod::<$raw, $ty>(out) }
        }

        /// Pack an arbitrarily strided buffer into 2D column layout at `opt-level = 3`.
        ///
        /// # Safety
        /// `src_p` must be valid for all byte offsets described by `shape` and `strides`.
        #[inline]
        pub unsafe fn $pack_s(
            src_p: SyncConstBytePtr,
            shape: &[usize],
            strides: &[isize],
            v_axis: usize,
            layout: ColumnLayout,
        ) -> Vec<$ty> {
            let out = {
                // SAFETY: Forwarded from caller's pointer/shape/stride validity guarantee.
                unsafe { $pack_s_raw(src_p, shape, strides, v_axis, layout) }
            };
            // SAFETY: Every bit pattern of `$raw` is a valid `$ty`.
            unsafe { cast_vec_pod::<$raw, $ty>(out) }
        }

        /// Unpack a C-contiguous 2D column layout into N-D C-contiguous order at `opt-level = 3`.
        #[inline]
        pub fn $unpack_c(
            src: &[$ty],
            n_outer: usize,
            nlev: usize,
            n_inner: usize,
            layout: ColumnLayout,
        ) -> Vec<$ty> {
            let raw_src = {
                // SAFETY: `$ty` and `$raw` are POD scalars with identical size and alignment.
                unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<$raw>(), src.len()) }
            };
            let out = $unpack_c_raw(raw_src, n_outer, nlev, n_inner, layout);
            // SAFETY: Every bit pattern of `$raw` is a valid `$ty`.
            unsafe { cast_vec_pod::<$raw, $ty>(out) }
        }

        /// Unpack a strided 2D column layout into N-D C-contiguous order at `opt-level = 3`.
        ///
        /// # Safety
        /// `src_p` must be valid for all byte offsets described by `(rows, cols, s0, s1)`.
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $unpack_s(
            src_p: SyncConstBytePtr,
            rows: usize,
            cols: usize,
            s0: isize,
            s1: isize,
            n_outer: usize,
            nlev: usize,
            n_inner: usize,
            layout: ColumnLayout,
        ) -> Vec<$ty> {
            let out = {
                // SAFETY: Forwarded from caller's pointer/shape/stride validity guarantee.
                unsafe { $unpack_s_raw(src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout) }
            };
            // SAFETY: Every bit pattern of `$raw` is a valid `$ty`.
            unsafe { cast_vec_pod::<$raw, $ty>(out) }
        }
    };
}

define_pod_layout_alias!(
    pack_c_contiguous_f32 -> pack_c_contiguous_u32,
    pack_strided_f32 -> pack_strided_u32,
    unpack_c_contiguous_f32 -> unpack_c_contiguous_u32,
    unpack_strided_2d_f32 -> unpack_strided_2d_u32
    => f32 as u32
);

define_pod_layout_alias!(
    pack_c_contiguous_f64 -> pack_c_contiguous_u64,
    pack_strided_f64 -> pack_strided_u64,
    unpack_c_contiguous_f64 -> unpack_c_contiguous_u64,
    unpack_strided_2d_f64 -> unpack_strided_2d_u64
    => f64 as u64
);

/// Pack C-contiguous `f64` data while casting to `f32` at `opt-level = 3`.
#[inline(never)]
pub fn pack_c_contiguous_f64_to_f32(
    src: &[f64],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<f32> {
    pack_c_contiguous(src, n_outer, nlev, n_inner, layout, |x| x as f32)
}

/// Pack strided `f64` data while casting to `f32` at `opt-level = 3`.
///
/// # Safety
/// `src_p` must be valid for all byte offsets described by `shape` and `strides`.
#[inline(never)]
pub unsafe fn pack_strided_f64_to_f32(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<f32> {
    // SAFETY: Forwarded from caller's pointer/shape/stride validity guarantee.
    unsafe { pack_strided::<f64, f32>(src_p, shape, strides, v_axis, layout, |x| x as f32) }
}

/// Pack C-contiguous `f32` data while casting to `f64` at `opt-level = 3`.
#[inline(never)]
pub fn pack_c_contiguous_f32_to_f64(
    src: &[f32],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<f64> {
    pack_c_contiguous(src, n_outer, nlev, n_inner, layout, f64::from)
}

/// Pack strided `f32` data while casting to `f64` at `opt-level = 3`.
///
/// # Safety
/// `src_p` must be valid for all byte offsets described by `shape` and `strides`.
#[inline(never)]
pub unsafe fn pack_strided_f32_to_f64(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<f64> {
    // SAFETY: Forwarded from caller's pointer/shape/stride validity guarantee.
    unsafe { pack_strided::<f32, f64>(src_p, shape, strides, v_axis, layout, f64::from) }
}

/// Concrete `f32` mask-to-NaN helper compiled at `opt-level = 3`.
#[inline(never)]
pub fn apply_optional_mask_to_nan_f32(
    values: &[f32],
    nfields: usize,
    nsrc: usize,
    mask: Option<&[bool]>,
) -> Option<Vec<f32>> {
    apply_optional_mask_to_nan(values, nfields, nsrc, mask)
}

/// Concrete `f64` mask-to-NaN helper compiled at `opt-level = 3`.
#[inline(never)]
pub fn apply_optional_mask_to_nan_f64(
    values: &[f64],
    nfields: usize,
    nsrc: usize,
    mask: Option<&[bool]>,
) -> Option<Vec<f64>> {
    apply_optional_mask_to_nan(values, nfields, nsrc, mask)
}

/// Concrete `f32` HEALPix ring/nested reorder batch kernel compiled at `opt-level = 3`.
#[inline(never)]
pub fn healpix_reorder_batch_f32(
    values: &[f32],
    nfields: usize,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
) -> Result<Vec<f32>> {
    healpix_reorder_batch(values, nfields, spec, to_order)
}

/// Concrete `f64` HEALPix ring/nested reorder batch kernel compiled at `opt-level = 3`.
#[inline(never)]
pub fn healpix_reorder_batch_f64(
    values: &[f64],
    nfields: usize,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
) -> Result<Vec<f64>> {
    healpix_reorder_batch(values, nfields, spec, to_order)
}

/// Sealed trait dispatching POD layout pack/unpack to concrete `opt-level = 3` symbols.
pub trait PodLayoutElem: Copy + Send + Sync + Sized {
    /// Pack a C-contiguous slice into 2D column layout.
    fn pack_c_contiguous(
        src: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        layout: ColumnLayout,
    ) -> Vec<Self>;

    /// Pack a strided buffer into 2D column layout.
    ///
    /// # Safety
    /// `src_p` must be valid for all byte offsets described by `shape` and `strides`.
    unsafe fn pack_strided(
        src_p: SyncConstBytePtr,
        shape: &[usize],
        strides: &[isize],
        v_axis: usize,
        layout: ColumnLayout,
    ) -> Vec<Self>;

    /// Unpack a C-contiguous 2D column layout into N-D C-contiguous order.
    fn unpack_c_contiguous(
        src: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        layout: ColumnLayout,
    ) -> Vec<Self>;

    /// Unpack a strided 2D column layout into N-D C-contiguous order.
    ///
    /// # Safety
    /// `src_p` must be valid for all byte offsets described by `(rows, cols, s0, s1)`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn unpack_strided_2d(
        src_p: SyncConstBytePtr,
        rows: usize,
        cols: usize,
        s0: isize,
        s1: isize,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        layout: ColumnLayout,
    ) -> Vec<Self>;
}

macro_rules! impl_pod_layout_elem {
    ($($ty:ty => $pc:ident, $ps:ident, $uc:ident, $us:ident);+ $(;)?) => {
        $(
            impl PodLayoutElem for $ty {
                #[inline]
                fn pack_c_contiguous(
                    src: &[Self],
                    n_outer: usize,
                    nlev: usize,
                    n_inner: usize,
                    layout: ColumnLayout,
                ) -> Vec<Self> {
                    $pc(src, n_outer, nlev, n_inner, layout)
                }

                #[inline]
                unsafe fn pack_strided(
                    src_p: SyncConstBytePtr,
                    shape: &[usize],
                    strides: &[isize],
                    v_axis: usize,
                    layout: ColumnLayout,
                ) -> Vec<Self> {
                    // SAFETY: Forwarded from caller.
                    unsafe { $ps(src_p, shape, strides, v_axis, layout) }
                }

                #[inline]
                fn unpack_c_contiguous(
                    src: &[Self],
                    n_outer: usize,
                    nlev: usize,
                    n_inner: usize,
                    layout: ColumnLayout,
                ) -> Vec<Self> {
                    $uc(src, n_outer, nlev, n_inner, layout)
                }

                #[inline]
                unsafe fn unpack_strided_2d(
                    src_p: SyncConstBytePtr,
                    rows: usize,
                    cols: usize,
                    s0: isize,
                    s1: isize,
                    n_outer: usize,
                    nlev: usize,
                    n_inner: usize,
                    layout: ColumnLayout,
                ) -> Vec<Self> {
                    // SAFETY: Forwarded from caller.
                    unsafe { $us(src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout) }
                }
            }
        )+
    };
}

impl_pod_layout_elem!(
    u8  => pack_c_contiguous_u8,  pack_strided_u8,  unpack_c_contiguous_u8,  unpack_strided_2d_u8;
    u32 => pack_c_contiguous_u32, pack_strided_u32, unpack_c_contiguous_u32, unpack_strided_2d_u32;
    u64 => pack_c_contiguous_u64, pack_strided_u64, unpack_c_contiguous_u64, unpack_strided_2d_u64;
    f32 => pack_c_contiguous_f32, pack_strided_f32, unpack_c_contiguous_f32, unpack_strided_2d_f32;
    f64 => pack_c_contiguous_f64, pack_strided_f64, unpack_c_contiguous_f64, unpack_strided_2d_f64;
);

/// Sealed trait dispatching `fullpos-core` float kernels to concrete `opt-level = 3` symbols.
pub trait CoreFloat: fullpos_core::FullposFloat {
    /// Apply an optional boolean mask by writing `NaN` at invalid positions.
    fn apply_optional_mask_to_nan(
        values: &[Self],
        nfields: usize,
        nsrc: usize,
        mask: Option<&[bool]>,
    ) -> Option<Vec<Self>>;

    /// Reorder a batch of HEALPix fields between RING and NESTED ordering.
    fn healpix_reorder_batch(
        values: &[Self],
        nfields: usize,
        spec: HealpixGridSpec,
        to_order: HealpixOrder,
    ) -> Result<Vec<Self>>;
}

impl CoreFloat for f32 {
    #[inline]
    fn apply_optional_mask_to_nan(
        values: &[Self],
        nfields: usize,
        nsrc: usize,
        mask: Option<&[bool]>,
    ) -> Option<Vec<Self>> {
        apply_optional_mask_to_nan_f32(values, nfields, nsrc, mask)
    }

    #[inline]
    fn healpix_reorder_batch(
        values: &[Self],
        nfields: usize,
        spec: HealpixGridSpec,
        to_order: HealpixOrder,
    ) -> Result<Vec<Self>> {
        healpix_reorder_batch_f32(values, nfields, spec, to_order)
    }
}

impl CoreFloat for f64 {
    #[inline]
    fn apply_optional_mask_to_nan(
        values: &[Self],
        nfields: usize,
        nsrc: usize,
        mask: Option<&[bool]>,
    ) -> Option<Vec<Self>> {
        apply_optional_mask_to_nan_f64(values, nfields, nsrc, mask)
    }

    #[inline]
    fn healpix_reorder_batch(
        values: &[Self],
        nfields: usize,
        spec: HealpixGridSpec,
        to_order: HealpixOrder,
    ) -> Result<Vec<Self>> {
        healpix_reorder_batch_f64(values, nfields, spec, to_order)
    }
}

/// Dispatch `apply_optional_mask_to_nan` to the concrete `f32`/`f64` `opt-level = 3` kernel.
#[inline]
pub fn apply_optional_mask_to_nan_typed<T: CoreFloat>(
    values: &[T],
    nfields: usize,
    nsrc: usize,
    mask: Option<&[bool]>,
) -> Option<Vec<T>> {
    T::apply_optional_mask_to_nan(values, nfields, nsrc, mask)
}

/// Dispatch `healpix_reorder_batch` to the concrete `f32`/`f64` `opt-level = 3` kernel.
#[inline]
pub fn healpix_reorder_batch_typed<T: CoreFloat>(
    values: &[T],
    nfields: usize,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
) -> Result<Vec<T>> {
    T::healpix_reorder_batch(values, nfields, spec, to_order)
}

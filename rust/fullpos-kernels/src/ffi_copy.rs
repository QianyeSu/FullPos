//! Cache-tiled Rayon strided copy and transpose helpers compiled at `opt-level = 3`.
//!
//! Moved from `fullpos-py/src/ffi.rs` so strided copies, tiled transposes, and
//! bool-mask normalizations are auto-vectorized without `minsize`/`optsize` suppression.

use std::mem::MaybeUninit;

use rayon::prelude::*;

/// Element count threshold at or above which copies use Rayon parallelism.
pub const PAR_COPY_THRESHOLD: usize = 65_536;
const TILE_CONTIG: usize = 64;
const TILE_STRIDED: usize = 8;
const PAR_CHUNK_ELEMS: usize = 4_096;

#[derive(Copy, Clone)]
struct SendConstPtr<T>(*const T);
// SAFETY: Read-only view over a pinned caller buffer for the duration of the copy.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Read-only view over a pinned caller buffer for the duration of the copy.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    fn ptr(self) -> *const T {
        self.0
    }
}

#[derive(Copy, Clone)]
struct SendMutUninitPtr<T>(*mut MaybeUninit<T>);
// SAFETY: Callers partition output indices into strictly disjoint ranges or tiles.
unsafe impl<T: Send> Send for SendMutUninitPtr<T> {}
// SAFETY: Callers partition output indices into strictly disjoint ranges or tiles.
unsafe impl<T: Send> Sync for SendMutUninitPtr<T> {}
impl<T> SendMutUninitPtr<T> {
    #[inline]
    fn ptr(self) -> *mut MaybeUninit<T> {
        self.0
    }
}

#[inline]
fn is_ptr_aligned<T>(ptr: *const T) -> bool {
    (ptr as usize).is_multiple_of(std::mem::align_of::<T>())
}

#[inline]
unsafe fn read_elem<T: Copy>(ptr: *const T, aligned: bool) -> T {
    if aligned {
        // SAFETY: Caller guarantees `ptr` is aligned and valid for `T`.
        unsafe { *ptr }
    } else {
        // SAFETY: Caller guarantees `ptr` is valid for `size_of::<T>()` bytes.
        unsafe { ptr.read_unaligned() }
    }
}

#[inline]
unsafe fn copy_elems<T: Copy>(src: *const T, dst: *mut T, len: usize, aligned: bool) {
    if aligned {
        // SAFETY: Caller guarantees `src` is aligned and both ranges are valid & non-overlapping.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        for i in 0..len {
            // SAFETY: Unaligned element copy within valid `len`-element range.
            unsafe { *dst.add(i) = src.add(i).read_unaligned() };
        }
    }
}

fn init_vec_chunks<T: Copy + Send + Sync>(
    total: usize,
    chunk_len: usize,
    use_par: bool,
    fill_chunk: impl Fn(usize, &mut [MaybeUninit<T>]) + Sync,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let mut dst: Vec<T> = Vec::with_capacity(total);
    let uninit = &mut dst.spare_capacity_mut()[..total];
    if use_par {
        uninit
            .par_chunks_mut(chunk_len)
            .enumerate()
            .for_each(|(ci, chunk)| fill_chunk(ci, chunk));
    } else {
        uninit
            .chunks_mut(chunk_len)
            .enumerate()
            .for_each(|(ci, chunk)| fill_chunk(ci, chunk));
    }
    // SAFETY: `fill_chunk` initializes every slot in `0..total`.
    unsafe { dst.set_len(total) };
    dst
}

fn init_vec_strips<T: Copy + Send + Sync>(
    total: usize,
    n_strips: usize,
    use_par: bool,
    fill_strip: impl Fn(usize, SendMutUninitPtr<T>) + Sync,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let mut dst: Vec<T> = Vec::with_capacity(total);
    let dst_ptr = SendMutUninitPtr(dst.spare_capacity_mut()[..total].as_mut_ptr());
    if use_par {
        (0..n_strips)
            .into_par_iter()
            .for_each(|s| fill_strip(s, dst_ptr));
    } else {
        (0..n_strips).for_each(|s| fill_strip(s, dst_ptr));
    }
    // SAFETY: `fill_strip` partitions `0..total` into disjoint initialized strips.
    unsafe { dst.set_len(total) };
    dst
}

fn copy_contiguous_slice_impl<T: Copy + Send + Sync>(
    src: *const T,
    len: usize,
    use_par: bool,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let aligned = is_ptr_aligned(src);
    if !use_par && aligned {
        // SAFETY: Caller guarantees `src` is valid and aligned for `len` contiguous `T` elements.
        return unsafe { std::slice::from_raw_parts(src, len) }.to_vec();
    }
    let src = SendConstPtr(src);
    let chunk_elems = PAR_CHUNK_ELEMS * 4;
    init_vec_chunks(len, chunk_elems, use_par, |ci, chunk| {
        let offset = ci * chunk_elems;
        // SAFETY: Disjoint chunks within `[0..len]` and valid source range.
        unsafe {
            copy_elems(
                src.ptr().add(offset),
                chunk.as_mut_ptr().cast::<T>(),
                chunk.len(),
                aligned,
            );
        }
    })
}

fn fill_scalar_vec_impl<T: Copy + Send + Sync>(val: T, len: usize, use_par: bool) -> Vec<T> {
    if !use_par {
        return vec![val; len];
    }
    init_vec_chunks(len, PAR_CHUNK_ELEMS * 4, true, |_, chunk| {
        for slot in chunk {
            slot.write(val);
        }
    })
}

fn copy_1d_impl<T: Copy + Send + Sync>(
    ptr: *const T,
    n: usize,
    s0: isize,
    use_par: bool,
) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());
    if s0 == 1 {
        return copy_contiguous_slice_impl(src.ptr(), n, use_par);
    }
    if s0 == 0 {
        // SAFETY: `n > 0`, so `src.ptr()` points to the broadcast scalar.
        return fill_scalar_vec_impl(unsafe { read_elem(src.ptr(), aligned) }, n, use_par);
    }
    init_vec_chunks(n, PAR_CHUNK_ELEMS, use_par, |ci, chunk| {
        let base = ci * PAR_CHUNK_ELEMS;
        for (k, slot) in chunk.iter_mut().enumerate() {
            // SAFETY: Index `base + k < n` is within the valid caller buffer.
            slot.write(unsafe { read_elem(src.ptr().offset((base + k) as isize * s0), aligned) });
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn copy_tiled_transpose_planes<T: Copy + Send + Sync>(
    src: SendConstPtr<T>,
    aligned: bool,
    total: usize,
    n_planes: usize,
    src_plane_stride: isize,
    dst_plane_stride: usize,
    nrows: usize,
    ncols: usize,
    col_stride: isize,
    dst_row_stride: usize,
    use_par: bool,
) -> Vec<T> {
    let n_rstrips = nrows.div_ceil(TILE_CONTIG);
    let n_strips = n_planes * n_rstrips;
    init_vec_strips(total, n_strips, use_par, |strip_idx, dst_ptr| {
        let plane = strip_idx / n_rstrips;
        let rt = strip_idx % n_rstrips;
        let r0 = rt * TILE_CONTIG;
        let nr = (r0 + TILE_CONTIG).min(nrows) - r0;
        let src_plane = plane as isize * src_plane_stride + r0 as isize;
        let dst_plane = plane * dst_plane_stride;
        let mut tile = [MaybeUninit::<T>::uninit(); TILE_CONTIG * TILE_STRIDED];

        for c0 in (0..ncols).step_by(TILE_STRIDED) {
            let nc = (c0 + TILE_STRIDED).min(ncols) - c0;
            for dc in 0..nc {
                // SAFETY: Column `c0 + dc` is unit-stride contiguous along `r0..r0+nr`.
                let col_ptr = unsafe {
                    src.ptr()
                        .offset(src_plane + (c0 + dc) as isize * col_stride)
                };
                for dr in 0..nr {
                    // SAFETY: `dr < nr` is within column `c0 + dc`.
                    tile[dr * TILE_STRIDED + dc]
                        .write(unsafe { read_elem(col_ptr.add(dr), aligned) });
                }
            }
            for dr in 0..nr {
                let dst_off = dst_plane + (r0 + dr) * dst_row_stride + c0;
                // SAFETY: Disjoint `(plane, r0+dr, c0..c0+nc)` output slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile.as_ptr().add(dr * TILE_STRIDED).cast::<T>(),
                        dst_ptr.ptr().add(dst_off).cast::<T>(),
                        nc,
                    );
                }
            }
        }
    })
}

fn copy_2d_row_major_impl<T: Copy + Send + Sync>(
    ptr: *const T,
    rows: usize,
    cols: usize,
    sr: isize,
    sc: isize,
    total: usize,
    use_par: bool,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());

    if sc == 1 {
        if sr == cols as isize {
            return copy_contiguous_slice_impl(src.ptr(), total, use_par);
        }
        let chunk_rows = (PAR_CHUNK_ELEMS / cols.max(1)).max(1);
        let chunk_elems = chunk_rows * cols;
        return init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
            let r_start = ci * chunk_rows;
            let nr = chunk.len() / cols;
            for dr in 0..nr {
                // SAFETY: Each row `r_start + dr` has `cols` contiguous elements.
                unsafe {
                    copy_elems(
                        src.ptr().offset((r_start + dr) as isize * sr),
                        chunk.as_mut_ptr().add(dr * cols).cast::<T>(),
                        cols,
                        aligned,
                    );
                }
            }
        });
    }

    if sr == 1 {
        return copy_tiled_transpose_planes(
            src, aligned, total, 1, 0, 0, rows, cols, sc, cols, use_par,
        );
    }

    let chunk_rows = (PAR_CHUNK_ELEMS / cols.max(1)).max(1);
    let chunk_elems = chunk_rows * cols;
    init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
        let r_start = ci * chunk_rows;
        let nr = chunk.len() / cols;
        for dr in 0..nr {
            let r_off = (r_start + dr) as isize * sr;
            let dst_row = &mut chunk[dr * cols..(dr + 1) * cols];
            for (c, slot) in dst_row.iter_mut().enumerate() {
                // SAFETY: `(r_start + dr, c)` is within the valid caller buffer.
                slot.write(unsafe {
                    read_elem(src.ptr().offset(r_off + c as isize * sc), aligned)
                });
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn copy_3d_row_major_impl<T: Copy + Send + Sync>(
    ptr: *const T,
    d0: usize,
    d1: usize,
    d2: usize,
    s0: isize,
    s1: isize,
    s2: isize,
    total: usize,
    use_par: bool,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());

    if s2 == 1 {
        if s1 == d2 as isize && s0 == (d1 * d2) as isize {
            return copy_contiguous_slice_impl(src.ptr(), total, use_par);
        }
        let chunk_fibers = (PAR_CHUNK_ELEMS / d2.max(1)).max(1);
        let chunk_elems = chunk_fibers * d2;
        return init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
            let f_start = ci * chunk_fibers;
            let nf = chunk.len() / d2;
            for df in 0..nf {
                let fiber = f_start + df;
                let i0 = fiber / d1;
                let i1 = fiber % d1;
                // SAFETY: Each `(i0, i1, 0..d2)` fiber is contiguous.
                unsafe {
                    copy_elems(
                        src.ptr().offset(i0 as isize * s0 + i1 as isize * s1),
                        chunk.as_mut_ptr().add(df * d2).cast::<T>(),
                        d2,
                        aligned,
                    );
                }
            }
        });
    }

    if s1 == 1 {
        return copy_tiled_transpose_planes(
            src,
            aligned,
            total,
            d0,
            s0,
            d1 * d2,
            d1,
            d2,
            s2,
            d2,
            use_par,
        );
    }

    if s0 == 1 {
        return copy_tiled_transpose_planes(
            src,
            aligned,
            total,
            d1,
            s1,
            d2,
            d0,
            d2,
            s2,
            d1 * d2,
            use_par,
        );
    }

    let chunk_fibers = (PAR_CHUNK_ELEMS / d2.max(1)).max(1);
    let chunk_elems = chunk_fibers * d2;
    init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
        let f_start = ci * chunk_fibers;
        let nf = chunk.len() / d2;
        for df in 0..nf {
            let fiber = f_start + df;
            let i0 = fiber / d1;
            let i1 = fiber % d1;
            let base_off = i0 as isize * s0 + i1 as isize * s1;
            let dst_row = &mut chunk[df * d2..(df + 1) * d2];
            for (k, slot) in dst_row.iter_mut().enumerate() {
                // SAFETY: `(i0, i1, k)` is within the valid caller buffer.
                slot.write(unsafe {
                    read_elem(src.ptr().offset(base_off + k as isize * s2), aligned)
                });
            }
        }
    })
}

fn copy_nd_c_impl<T: Copy + Send + Sync>(
    ptr: *const T,
    shape: &[usize],
    strides: &[isize],
    total: usize,
    use_par: bool,
) -> Vec<T> {
    let ndim = shape.len();
    if total == 0 {
        return Vec::new();
    }
    match ndim {
        0 => {
            // SAFETY: 0D array has exactly 1 element at `ptr`.
            return vec![unsafe { read_elem(ptr, is_ptr_aligned(ptr)) }];
        }
        1 => return copy_1d_impl(ptr, shape[0], strides[0], use_par),
        2 => {
            return copy_2d_row_major_impl(
                ptr, shape[0], shape[1], strides[0], strides[1], total, use_par,
            );
        }
        3 => {
            return copy_3d_row_major_impl(
                ptr, shape[0], shape[1], shape[2], strides[0], strides[1], strides[2], total,
                use_par,
            );
        }
        _ => {}
    }
    let mut inner_contig = 1usize;
    let mut outer_ndim = ndim;
    while outer_ndim > 0 && strides[outer_ndim - 1] == inner_contig as isize {
        inner_contig *= shape[outer_ndim - 1];
        outer_ndim -= 1;
    }
    if outer_ndim == 0 {
        return copy_contiguous_slice_impl(ptr, total, use_par);
    }
    let outer_shape = &shape[..outer_ndim];
    let outer_strides = &strides[..outer_ndim];
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());
    let chunk_outer = (PAR_CHUNK_ELEMS / inner_contig.max(1)).max(1);
    let chunk_elems = chunk_outer * inner_contig;

    init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
        let start_outer = ci * chunk_outer;
        let n_outer = chunk.len() / inner_contig;
        let mut idx_stack = [0usize; 32];
        let mut idx_heap = if outer_ndim > 32 {
            vec![0usize; outer_ndim]
        } else {
            Vec::new()
        };
        let idx: &mut [usize] = if outer_ndim <= 32 {
            &mut idx_stack[..outer_ndim]
        } else {
            &mut idx_heap
        };
        let mut rem = start_outer;
        let mut off = 0isize;
        for d in (0..outer_ndim).rev() {
            let dim = outer_shape[d];
            let coord = rem % dim;
            rem /= dim;
            idx[d] = coord;
            off += coord as isize * outer_strides[d];
        }
        for step in 0..n_outer {
            if inner_contig == 1 {
                // SAFETY: `off` points to a valid element within the caller buffer.
                chunk[step].write(unsafe { read_elem(src.ptr().offset(off), aligned) });
            } else {
                // SAFETY: `inner_contig` elements starting at `off` are contiguous.
                unsafe {
                    copy_elems(
                        src.ptr().offset(off),
                        chunk.as_mut_ptr().add(step * inner_contig).cast::<T>(),
                        inner_contig,
                        aligned,
                    );
                }
            }
            if step + 1 < n_outer {
                for d in (0..outer_ndim).rev() {
                    idx[d] += 1;
                    off += outer_strides[d];
                    if idx[d] < outer_shape[d] {
                        break;
                    }
                    off -= outer_shape[d] as isize * outer_strides[d];
                    idx[d] = 0;
                }
            }
        }
    })
}

fn copy_byte_strided_impl<T: Copy + Send + Sync>(
    ptr: *const u8,
    shape: &[usize],
    byte_strides: &[isize],
    total: usize,
    use_par: bool,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let ndim = shape.len();
    if ndim == 0 {
        // SAFETY: 0D array has 1 element at `src.ptr()`.
        return vec![unsafe { std::ptr::read_unaligned(src.ptr().cast::<T>()) }];
    }
    init_vec_chunks(total, PAR_CHUNK_ELEMS, use_par, |ci, chunk| {
        let start = ci * PAR_CHUNK_ELEMS;
        let mut idx_stack = [0usize; 32];
        let mut idx_heap = if ndim > 32 {
            vec![0usize; ndim]
        } else {
            Vec::new()
        };
        let idx: &mut [usize] = if ndim <= 32 {
            &mut idx_stack[..ndim]
        } else {
            &mut idx_heap
        };
        let mut rem = start;
        let mut off = 0isize;
        for d in (0..ndim).rev() {
            let dim = shape[d];
            let coord = rem % dim;
            rem /= dim;
            idx[d] = coord;
            off += coord as isize * byte_strides[d];
        }
        let n = chunk.len();
        for (step, slot) in chunk.iter_mut().enumerate() {
            // SAFETY: `off` points to a valid element inside the caller buffer.
            slot.write(unsafe { std::ptr::read_unaligned(src.ptr().offset(off).cast::<T>()) });
            if step + 1 < n {
                for d in (0..ndim).rev() {
                    idx[d] += 1;
                    off += byte_strides[d];
                    if idx[d] < shape[d] {
                        break;
                    }
                    off -= shape[d] as isize * byte_strides[d];
                    idx[d] = 0;
                }
            }
        }
    })
}

macro_rules! define_copy_kernels {
    ($($suffix:ident => $ty:ty),+ $(,)?) => {
        $(
            /// Copy an N-D strided buffer into a C-contiguous `Vec` at `opt-level = 3`.
            ///
            /// # Safety
            /// `ptr` must remain valid for all element offsets reachable via `shape` and
            /// element-unit `strides`, and `total` must equal the product of `shape`.
            #[inline(never)]
            pub unsafe fn $suffix(
                ptr: *const $ty,
                shape: &[usize],
                strides: &[isize],
                total: usize,
                use_par: bool,
            ) -> Vec<$ty> {
                copy_nd_c_impl::<$ty>(ptr, shape, strides, total, use_par)
            }
        )+
    };
}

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

define_copy_kernels!(
    copy_nd_c_u8 => u8,
    copy_nd_c_u32 => u32,
    copy_nd_c_u64 => u64,
);

macro_rules! define_copy_kernel_alias {
    ($($suffix:ident -> $raw_fn:ident => $ty:ty as $raw:ty),+ $(,)?) => {
        $(
            /// Copy an N-D strided buffer into a C-contiguous `Vec` at `opt-level = 3`.
            ///
            /// # Safety
            /// `ptr` must remain valid for all element offsets reachable via `shape` and
            /// element-unit `strides`, and `total` must equal the product of `shape`.
            #[inline]
            pub unsafe fn $suffix(
                ptr: *const $ty,
                shape: &[usize],
                strides: &[isize],
                total: usize,
                use_par: bool,
            ) -> Vec<$ty> {
                // SAFETY: Forwarded from caller's validity guarantee; `$ty` and `$raw` share size/align.
                let out = unsafe { $raw_fn(ptr.cast::<$raw>(), shape, strides, total, use_par) };
                // SAFETY: Every bit pattern of `$raw` is a valid `$ty`.
                unsafe { cast_vec_pod::<$raw, $ty>(out) }
            }
        )+
    };
}

define_copy_kernel_alias!(
    copy_nd_c_f32 -> copy_nd_c_u32 => f32 as u32,
    copy_nd_c_f64 -> copy_nd_c_u64 => f64 as u64,
);

macro_rules! define_byte_strided_kernels {
    ($($suffix:ident => $ty:ty),+ $(,)?) => {
        $(
            /// Copy an arbitrarily byte-strided buffer into a C-contiguous `Vec` at `opt-level = 3`.
            ///
            /// # Safety
            /// `ptr` must remain valid for all byte offsets reachable via `shape` and
            /// `byte_strides`, and `total` must equal the product of `shape`.
            #[inline(never)]
            pub unsafe fn $suffix(
                ptr: *const u8,
                shape: &[usize],
                byte_strides: &[isize],
                total: usize,
                use_par: bool,
            ) -> Vec<$ty> {
                copy_byte_strided_impl::<$ty>(ptr, shape, byte_strides, total, use_par)
            }
        )+
    };
}

define_byte_strided_kernels!(
    copy_byte_strided_u8 => u8,
    copy_byte_strided_u32 => u32,
    copy_byte_strided_u64 => u64,
);

macro_rules! define_byte_strided_alias {
    ($($suffix:ident -> $raw_fn:ident => $ty:ty as $raw:ty),+ $(,)?) => {
        $(
            /// Copy an arbitrarily byte-strided buffer into a C-contiguous `Vec` at `opt-level = 3`.
            ///
            /// # Safety
            /// `ptr` must remain valid for all byte offsets reachable via `shape` and
            /// `byte_strides`, and `total` must equal the product of `shape`.
            #[inline]
            pub unsafe fn $suffix(
                ptr: *const u8,
                shape: &[usize],
                byte_strides: &[isize],
                total: usize,
                use_par: bool,
            ) -> Vec<$ty> {
                // SAFETY: Forwarded from caller's validity guarantee; `$ty` and `$raw` share size/align.
                let out = unsafe { $raw_fn(ptr, shape, byte_strides, total, use_par) };
                // SAFETY: Every bit pattern of `$raw` is a valid `$ty`.
                unsafe { cast_vec_pod::<$raw, $ty>(out) }
            }
        )+
    };
}

define_byte_strided_alias!(
    copy_byte_strided_f32 -> copy_byte_strided_u32 => f32 as u32,
    copy_byte_strided_f64 -> copy_byte_strided_u64 => f64 as u64,
    copy_byte_strided_i32 -> copy_byte_strided_u32 => i32 as u32,
    copy_byte_strided_i64 -> copy_byte_strided_u64 => i64 as u64,
);

/// Normalize a contiguous byte buffer into canonical `0`/`1` bytes at `opt-level = 3`.
///
/// # Safety
/// `ptr` must be valid for `total` readable contiguous bytes.
#[inline(never)]
pub unsafe fn copy_bool_bytes_contiguous(ptr: *const u8, total: usize, use_par: bool) -> Vec<u8> {
    if total == 0 {
        return Vec::new();
    }
    if !use_par {
        // SAFETY: Caller guarantees `ptr` is valid for `total` contiguous bytes.
        let src_bytes = unsafe { std::slice::from_raw_parts(ptr, total) };
        return src_bytes.iter().map(|&b| u8::from(b != 0)).collect();
    }
    let src = SendConstPtr(ptr);
    init_vec_chunks(total, PAR_CHUNK_ELEMS * 4, true, |ci, chunk| {
        let off = ci * (PAR_CHUNK_ELEMS * 4);
        // SAFETY: `off + chunk.len() <= total` stays within the caller buffer.
        let slice = unsafe { std::slice::from_raw_parts(src.ptr().add(off), chunk.len()) };
        for (slot, &b) in chunk.iter_mut().zip(slice.iter()) {
            slot.write(u8::from(b != 0));
        }
    })
}

/// Normalize a 1-D strided byte buffer into canonical `0`/`1` bytes at `opt-level = 3`.
///
/// # Safety
/// `ptr` must be valid for all byte offsets `i * s0` for `i in 0..n`.
#[inline(never)]
pub unsafe fn copy_bool_bytes_1d_strided(
    ptr: *const u8,
    n: usize,
    s0: isize,
    use_par: bool,
) -> Vec<u8> {
    if n == 0 {
        return Vec::new();
    }
    if !use_par {
        return (0..n)
            .map(|i| {
                // SAFETY: `i < n` and `ptr` is valid for all strided offsets.
                let b = unsafe { *ptr.offset(i as isize * s0) };
                u8::from(b != 0)
            })
            .collect();
    }
    let src = SendConstPtr(ptr);
    init_vec_chunks(n, PAR_CHUNK_ELEMS * 4, true, |ci, chunk| {
        let base = ci * (PAR_CHUNK_ELEMS * 4);
        for (k, slot) in chunk.iter_mut().enumerate() {
            // SAFETY: `base + k < n` and `ptr` is valid for all strided offsets.
            let b = unsafe { *src.ptr().offset((base + k) as isize * s0) };
            slot.write(u8::from(b != 0));
        }
    })
}

/// Generic fallback N-D strided copy for non-width-erased element types.
///
/// # Safety
/// `ptr` must remain valid for all element offsets reachable via `shape` and `strides`.
pub unsafe fn copy_nd_c_generic<T: Copy + Send + Sync>(
    ptr: *const T,
    shape: &[usize],
    strides: &[isize],
    total: usize,
    use_par: bool,
) -> Vec<T> {
    copy_nd_c_impl(ptr, shape, strides, total, use_par)
}

/// Generic fallback byte-strided copy for non-width-erased element types.
///
/// # Safety
/// `ptr` must remain valid for all byte offsets reachable via `shape` and `byte_strides`.
pub unsafe fn copy_byte_strided_generic<T: Copy + Send + Sync>(
    ptr: *const u8,
    shape: &[usize],
    byte_strides: &[isize],
    total: usize,
    use_par: bool,
) -> Vec<T> {
    copy_byte_strided_impl(ptr, shape, byte_strides, total, use_par)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_2d_transpose_matches_seq_and_par() {
        // 3x4 F-order (col-major): strides [1, 3]
        let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let shape = [3usize, 4usize];
        let strides = [1isize, 3isize];
        // SAFETY: `data` has 12 elements matching 3x4 F-order strides.
        let seq = unsafe { copy_nd_c_f64(data.as_ptr(), &shape, &strides, 12, false) };
        // SAFETY: `data` has 12 elements matching 3x4 F-order strides.
        let par = unsafe { copy_nd_c_f64(data.as_ptr(), &shape, &strides, 12, true) };
        let expected = vec![0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0];
        assert_eq!(seq, expected);
        assert_eq!(par, expected);
    }
}

//! Parallel, cache-tiled strided N-D copy and transpose helpers compiled at `opt-level = 3`.
//!
//! Exposed as concrete non-generic entry points (`u8`, `u32`, `u64`, `f32`, `f64`) so
//! size-optimized downstream crates (such as `fullpos-py` at `opt-level = "z"`) execute
//! strided buffer packing and transposes inside `fullpos-core`'s `opt-level = 3` codegen units.

use std::mem::MaybeUninit;

use rayon::prelude::*;

/// Element-count threshold above which strided copies may run in parallel.
pub const PAR_COPY_THRESHOLD: usize = 65_536;
const TILE_CONTIG: usize = 64;
const TILE_STRIDED: usize = 8;
const PAR_CHUNK_ELEMS: usize = 4_096;

#[derive(Copy, Clone)]
struct SendConstPtr<T>(*const T);
// SAFETY: Read-only pointer over a pinned buffer valid for the duration of the copy.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Read-only pointer over a pinned buffer valid for the duration of the copy.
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
    (ptr as usize) % std::mem::align_of::<T>() == 0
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

fn copy_contiguous_slice<T: Copy + Send + Sync>(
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

fn fill_scalar_vec<T: Copy + Send + Sync>(val: T, len: usize, use_par: bool) -> Vec<T> {
    if !use_par {
        return vec![val; len];
    }
    init_vec_chunks(len, PAR_CHUNK_ELEMS * 4, true, |_, chunk| {
        for slot in chunk {
            slot.write(val);
        }
    })
}

fn copy_1d_raw<T: Copy + Send + Sync>(ptr: *const T, n: usize, s0: isize, use_par: bool) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());
    if s0 == 1 {
        return copy_contiguous_slice(src.ptr(), n, use_par);
    }
    if s0 == 0 {
        // SAFETY: `n > 0`, so `src.ptr()` points to the broadcast scalar.
        return fill_scalar_vec(unsafe { read_elem(src.ptr(), aligned) }, n, use_par);
    }
    init_vec_chunks(n, PAR_CHUNK_ELEMS, use_par, |ci, chunk| {
        let base = ci * PAR_CHUNK_ELEMS;
        for (k, slot) in chunk.iter_mut().enumerate() {
            // SAFETY: Index `base + k < n` is within the valid strided buffer.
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

fn copy_2d_raw<T: Copy + Send + Sync>(
    ptr: *const T,
    rows: usize,
    cols: usize,
    sr: isize,
    sc: isize,
    use_par: bool,
) -> Vec<T> {
    let total = rows * cols;
    if total == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());

    if sc == 1 {
        if sr == cols as isize {
            return copy_contiguous_slice(src.ptr(), total, use_par);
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
                // SAFETY: `(r_start + dr, c)` is within the valid strided buffer.
                slot.write(unsafe {
                    read_elem(src.ptr().offset(r_off + c as isize * sc), aligned)
                });
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn copy_3d_raw<T: Copy + Send + Sync>(
    ptr: *const T,
    d0: usize,
    d1: usize,
    d2: usize,
    s0: isize,
    s1: isize,
    s2: isize,
    use_par: bool,
) -> Vec<T> {
    let total = d0 * d1 * d2;
    if total == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let aligned = is_ptr_aligned(src.ptr());

    if s2 == 1 {
        if s1 == d2 as isize && s0 == (d1 * d2) as isize {
            return copy_contiguous_slice(src.ptr(), total, use_par);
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
                // SAFETY: `(i0, i1, k)` is within the valid strided buffer.
                slot.write(unsafe {
                    read_elem(src.ptr().offset(base_off + k as isize * s2), aligned)
                });
            }
        }
    })
}

/// Copy an arbitrary strided N-D array (element strides) into a C-contiguous `Vec<T>`.
///
/// # Safety
/// `ptr` must be valid for all element offsets reachable by `shape` and `strides`.
pub unsafe fn copy_nd_c_raw<T: Copy + Send + Sync>(
    ptr: *const T,
    shape: &[usize],
    strides: &[isize],
    use_par: bool,
) -> Vec<T> {
    let ndim = shape.len();
    let total: usize = shape.iter().product();
    if total == 0 {
        return Vec::new();
    }
    match ndim {
        0 => {
            // SAFETY: 0D array has exactly 1 element at `ptr`.
            return vec![unsafe { read_elem(ptr, is_ptr_aligned(ptr)) }];
        }
        1 => return copy_1d_raw(ptr, shape[0], strides[0], use_par),
        2 => return copy_2d_raw(ptr, shape[0], shape[1], strides[0], strides[1], use_par),
        3 => {
            return copy_3d_raw(
                ptr, shape[0], shape[1], shape[2], strides[0], strides[1], strides[2], use_par,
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
        return copy_contiguous_slice(ptr, total, use_par);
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
                // SAFETY: `off` points to a valid element within the strided buffer.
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

/// Copy an arbitrary byte-strided N-D array into a C-contiguous `Vec<T>` using unaligned reads.
///
/// # Safety
/// `ptr` must be valid for all byte offsets reachable by `shape` and `byte_strides`.
pub unsafe fn copy_byte_strided_raw<T: Copy + Send + Sync>(
    ptr: *const u8,
    shape: &[usize],
    byte_strides: &[isize],
    use_par: bool,
) -> Vec<T> {
    let total: usize = shape.iter().product();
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

/// Normalize a contiguous byte buffer to canonical `{0, 1}` boolean bytes.
///
/// # Safety
/// `ptr` must be valid for `total` contiguous bytes.
#[inline(never)]
pub unsafe fn normalize_bool_contiguous_u8(ptr: *const u8, total: usize, use_par: bool) -> Vec<u8> {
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
        // SAFETY: `off + chunk.len() <= total` stays within the caller's valid byte buffer.
        let slice = unsafe { std::slice::from_raw_parts(src.ptr().add(off), chunk.len()) };
        for (slot, &b) in chunk.iter_mut().zip(slice.iter()) {
            slot.write(u8::from(b != 0));
        }
    })
}

/// Normalize a 1D byte-strided buffer to canonical `{0, 1}` boolean bytes.
///
/// # Safety
/// `ptr` must be valid for all byte offsets `i * s0` with `0 <= i < n`.
#[inline(never)]
pub unsafe fn normalize_bool_strided_1d_u8(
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
                // SAFETY: `i < n` and caller guarantees `ptr` is valid for `i * s0`.
                let b = unsafe { *ptr.offset(i as isize * s0) };
                u8::from(b != 0)
            })
            .collect();
    }
    let src = SendConstPtr(ptr);
    init_vec_chunks(n, PAR_CHUNK_ELEMS * 4, true, |ci, chunk| {
        let base = ci * (PAR_CHUNK_ELEMS * 4);
        for (k, slot) in chunk.iter_mut().enumerate() {
            // SAFETY: `base + k < n` and caller guarantees `ptr` is valid for `(base + k) * s0`.
            let b = unsafe { *src.ptr().offset((base + k) as isize * s0) };
            slot.write(u8::from(b != 0));
        }
    })
}

macro_rules! define_concrete_strided_copy {
    ($nd_fn:ident, $byte_fn:ident, $T:ty, $doc_nd:literal, $doc_byte:literal) => {
        #[doc = $doc_nd]
        ///
        /// # Safety
        /// `ptr` must be valid for all element offsets reachable by `shape` and `strides`.
        #[inline(never)]
        pub unsafe fn $nd_fn(
            ptr: *const $T,
            shape: &[usize],
            strides: &[isize],
            use_par: bool,
        ) -> Vec<$T> {
            // SAFETY: Caller upholds the pointer/shape/strides validity contract.
            unsafe { copy_nd_c_raw::<$T>(ptr, shape, strides, use_par) }
        }

        #[doc = $doc_byte]
        ///
        /// # Safety
        /// `ptr` must be valid for all byte offsets reachable by `shape` and `byte_strides`.
        #[inline(never)]
        pub unsafe fn $byte_fn(
            ptr: *const u8,
            shape: &[usize],
            byte_strides: &[isize],
            use_par: bool,
        ) -> Vec<$T> {
            // SAFETY: Caller upholds the pointer/shape/byte_strides validity contract.
            unsafe { copy_byte_strided_raw::<$T>(ptr, shape, byte_strides, use_par) }
        }
    };
}

define_concrete_strided_copy!(
    copy_nd_c_u8,
    copy_byte_strided_u8,
    u8,
    "Non-generic `u8` entry point for [`copy_nd_c_raw`].",
    "Non-generic `u8` entry point for [`copy_byte_strided_raw`]."
);
define_concrete_strided_copy!(
    copy_nd_c_u32,
    copy_byte_strided_u32,
    u32,
    "Non-generic `u32` entry point for [`copy_nd_c_raw`].",
    "Non-generic `u32` entry point for [`copy_byte_strided_raw`]."
);
define_concrete_strided_copy!(
    copy_nd_c_u64,
    copy_byte_strided_u64,
    u64,
    "Non-generic `u64` entry point for [`copy_nd_c_raw`].",
    "Non-generic `u64` entry point for [`copy_byte_strided_raw`]."
);
define_concrete_strided_copy!(
    copy_nd_c_f32,
    copy_byte_strided_f32,
    f32,
    "Non-generic `f32` entry point for [`copy_nd_c_raw`].",
    "Non-generic `f32` entry point for [`copy_byte_strided_raw`]."
);
define_concrete_strided_copy!(
    copy_nd_c_f64,
    copy_byte_strided_f64,
    f64,
    "Non-generic `f64` entry point for [`copy_nd_c_raw`].",
    "Non-generic `f64` entry point for [`copy_byte_strided_raw`]."
);

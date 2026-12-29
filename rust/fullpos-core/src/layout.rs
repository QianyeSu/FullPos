//! Shared array layout, masking, and cache-blocked contiguous transpose helpers.

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]

use std::mem::MaybeUninit;

use rayon::prelude::*;

use crate::precision::{FloatSliceMut, FloatSliceRef, FullposFloat, PAR_WORK_THRESHOLD};
use crate::streaming::{for_each_col_tile_work, should_parallelize};

const MASK_PAR_THRESHOLD: usize = 16_384;
const TRANSPOSE_BLOCK_2D: usize = 32;
const TRANSPOSE_BLOCK_3D: usize = 16;
const PACK_TILE_C: usize = 64;
const PACK_TILE_K: usize = 16;
const STITCH_CHUNK_BYTES: usize = 262_144;

fn mask_all_valid(mask: &[bool]) -> bool {
    if mask.len() >= MASK_PAR_THRESHOLD && crate::streaming::should_parallelize(mask.len()) {
        mask.par_iter().all(|&ok| ok)
    } else {
        mask.iter().all(|&ok| ok)
    }
}

fn apply_mask_into_impl<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nsrc: usize,
    mask: &[bool],
    out: &mut [T],
) {
    let nan = T::from_f64(f64::NAN);
    if values.len() >= MASK_PAR_THRESHOLD
        && nsrc > 0
        && crate::streaming::should_parallelize(values.len())
    {
        if mask.len() == values.len() {
            out.par_chunks_mut(MASK_PAR_THRESHOLD)
                .zip(values.par_chunks(MASK_PAR_THRESHOLD))
                .zip(mask.par_chunks(MASK_PAR_THRESHOLD))
                .for_each(|((dst_c, src_c), m_c)| {
                    for ((dst, &v), &ok) in dst_c.iter_mut().zip(src_c.iter()).zip(m_c.iter()) {
                        *dst = if ok { v } else { nan };
                    }
                });
        } else {
            out.par_chunks_exact_mut(nsrc)
                .zip(values.par_chunks_exact(nsrc))
                .for_each(|(dst_row, src_row)| {
                    for ((dst, &v), &ok) in dst_row.iter_mut().zip(src_row.iter()).zip(mask.iter())
                    {
                        *dst = if ok { v } else { nan };
                    }
                });
        }
        return;
    }
    if mask.len() == nsrc {
        if nsrc > 0 {
            for (dst_row, src_row) in out
                .chunks_exact_mut(nsrc)
                .zip(values.chunks_exact(nsrc))
                .take(nfields)
            {
                for ((dst, &v), &ok) in dst_row.iter_mut().zip(src_row.iter()).zip(mask.iter()) {
                    *dst = if ok { v } else { nan };
                }
            }
        }
    } else {
        for ((dst, &v), &ok) in out.iter_mut().zip(values.iter()).zip(mask.iter()) {
            *dst = if ok { v } else { nan };
        }
    }
}

#[inline(never)]
fn apply_optional_mask_to_nan_into_f64(
    values: &[f64],
    nfields: usize,
    nsrc: usize,
    mask: &[bool],
    out: &mut [f64],
) {
    apply_mask_into_impl(values, nfields, nsrc, mask, out);
}

#[inline(never)]
fn apply_optional_mask_to_nan_into_f32(
    values: &[f32],
    nfields: usize,
    nsrc: usize,
    mask: &[bool],
    out: &mut [f32],
) {
    apply_mask_into_impl(values, nfields, nsrc, mask, out);
}

/// Apply an optional validity mask (`true` = valid, `false` = invalid/NaN) across `nfields`
/// fields of length `nsrc`, returning `None` when no mask is supplied or all entries are valid.
pub fn apply_optional_mask_to_nan<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nsrc: usize,
    mask: Option<&[bool]>,
) -> Option<Vec<T>> {
    let m = mask?;
    if mask_all_valid(m) {
        return None;
    }
    let mut masked = vec![T::ZERO; values.len()];
    match (
        T::as_float_slice(values),
        T::as_float_slice_mut(&mut masked),
    ) {
        (FloatSliceRef::F64(src), FloatSliceMut::F64(dst)) => {
            apply_optional_mask_to_nan_into_f64(src, nfields, nsrc, m, dst);
        }
        (FloatSliceRef::F32(src), FloatSliceMut::F32(dst)) => {
            apply_optional_mask_to_nan_into_f32(src, nfields, nsrc, m, dst);
        }
        _ => {}
    }
    Some(masked)
}

/// Cache-blocked transpose from contiguous row-major `(rows, cols)` to Fortran column-major
/// `(rows, cols)` layout (`dst[c * rows + r] = src[r * cols + c]`).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "rows * cols <= usize::MAX verified via checked_mul; r < rows and c < cols"
)]
pub fn transpose_2d_row_to_col<T: Copy>(src: &[T], rows: usize, cols: usize) -> Vec<T> {
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let expected = rows.checked_mul(cols).expect("2D transpose size overflow");
    assert_eq!(
        src.len(),
        expected,
        "2D transpose expected {expected} elements, got {}",
        src.len()
    );
    if expected == 0 {
        return Vec::new();
    }
    let mut dst = Vec::with_capacity(expected);
    dst.resize(expected, src[0]);
    for r0 in (0..rows).step_by(TRANSPOSE_BLOCK_2D) {
        let r1 = (r0 + TRANSPOSE_BLOCK_2D).min(rows);
        for c0 in (0..cols).step_by(TRANSPOSE_BLOCK_2D) {
            let c1 = (c0 + TRANSPOSE_BLOCK_2D).min(cols);
            for r in r0..r1 {
                let row = &src[r * cols..r * cols + cols];
                for c in c0..c1 {
                    dst[c * rows + r] = row[c];
                }
            }
        }
    }
    dst
}
/// Cache-blocked transpose from contiguous row-major `(d0, d1, d2)` to Fortran column-major
/// `(d0, d1, d2)` layout (`dst[(k * d1 + j) * d0 + i] = src[(i * d1 + j) * d2 + k]`).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "d0 * d1 * d2 <= usize::MAX verified via checked_mul; i < d0, j < d1, k < d2"
)]
pub fn transpose_3d_row_to_col<T: Copy>(src: &[T], d0: usize, d1: usize, d2: usize) -> Vec<T> {
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let expected = d0
        .checked_mul(d1)
        .and_then(|v| v.checked_mul(d2))
        .expect("3D transpose size overflow");
    assert_eq!(
        src.len(),
        expected,
        "3D transpose expected {expected} elements, got {}",
        src.len()
    );
    if expected == 0 {
        return Vec::new();
    }
    let mut dst = Vec::with_capacity(expected);
    dst.resize(expected, src[0]);
    let stride_src_i = d1 * d2;
    let stride_dst_k = d0 * d1;
    for j in 0..d1 {
        let src_j_off = j * d2;
        let dst_j_off = j * d0;
        for i0 in (0..d0).step_by(TRANSPOSE_BLOCK_3D) {
            let i1 = (i0 + TRANSPOSE_BLOCK_3D).min(d0);
            for k0 in (0..d2).step_by(TRANSPOSE_BLOCK_3D) {
                let k1 = (k0 + TRANSPOSE_BLOCK_3D).min(d2);
                for i in i0..i1 {
                    let src_row = &src[i * stride_src_i + src_j_off..];
                    for k in k0..k1 {
                        dst[k * stride_dst_k + dst_j_off + i] = src_row[k];
                    }
                }
            }
        }
    }
    dst
}

/// Target 2D column layout for vertical pack/unpack helpers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColumnLayout {
    /// `(nlev, ncol)` C-contiguous.
    LevCol,
    /// `(ncol, nlev)` C-contiguous.
    ColLev,
}

#[derive(Clone, Copy)]
struct SyncUninitPtr<T>(*mut MaybeUninit<T>);
// SAFETY: Callers write only to disjoint element indices across worker threads and synchronize before reading.
unsafe impl<T> Send for SyncUninitPtr<T> {}
// SAFETY: Callers write only to disjoint element indices across worker threads and synchronize before reading.
unsafe impl<T> Sync for SyncUninitPtr<T> {}

impl<T> SyncUninitPtr<T> {
    #[inline(always)]
    unsafe fn write_at(self, idx: usize, val: T) {
        // SAFETY: Caller guarantees `idx` is within the destination allocation and disjoint from concurrent writes.
        unsafe {
            (*self.0.add(idx)).write(val);
        }
    }

    #[inline(always)]
    unsafe fn add(self, count: usize) -> *mut MaybeUninit<T> {
        // SAFETY: Caller guarantees `count` stays within or one-past the destination allocation.
        unsafe { self.0.add(count) }
    }
}

#[derive(Clone, Copy)]
pub struct SyncConstBytePtr(pub *const u8);
// SAFETY: Wraps a read-only pointer to an immutable source slice shared across threads.
unsafe impl Send for SyncConstBytePtr {}
// SAFETY: Wraps a read-only pointer to an immutable source slice shared across threads.
unsafe impl Sync for SyncConstBytePtr {}

impl SyncConstBytePtr {
    #[inline(always)]
    unsafe fn add(self, count: usize) -> *const u8 {
        // SAFETY: Caller guarantees `count` stays within or one-past the source allocation.
        unsafe { self.0.add(count) }
    }

    #[inline(always)]
    unsafe fn offset(self, count: isize) -> *const u8 {
        // SAFETY: Caller guarantees `count` stays within or one-past the source allocation.
        unsafe { self.0.offset(count) }
    }

    #[inline(always)]
    fn cast<T>(self) -> *const T {
        self.0.cast::<T>()
    }

    #[inline(always)]
    fn as_ptr(self) -> *const u8 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub struct SyncMutBytePtr(pub *mut u8);
// SAFETY: Callers write only to disjoint byte ranges across worker threads before synchronization.
unsafe impl Send for SyncMutBytePtr {}
// SAFETY: Callers write only to disjoint byte ranges across worker threads before synchronization.
unsafe impl Sync for SyncMutBytePtr {}

impl SyncMutBytePtr {
    #[inline(always)]
    unsafe fn add(self, count: usize) -> *mut u8 {
        // SAFETY: Caller guarantees `count` stays within or one-past the destination allocation.
        unsafe { self.0.add(count) }
    }

    #[inline(always)]
    fn as_ptr(self) -> *mut u8 {
        self.0
    }
}

#[inline]
fn alloc_uninit_vec<T>(len: usize) -> Vec<MaybeUninit<T>> {
    let mut v = Vec::with_capacity(len);
    // Safety: `MaybeUninit<T>` has no validity invariant.
    unsafe { v.set_len(len) };
    v
}

#[inline]
unsafe fn assume_init_vec<T>(v: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut md = std::mem::ManuallyDrop::new(v);
    // SAFETY: Caller guarantees all elements of `v` are initialized and `MaybeUninit<T>` has identical layout to `T`.
    unsafe { Vec::from_raw_parts(md.as_mut_ptr().cast::<T>(), md.len(), md.capacity()) }
}

/// Sequential L1/L2-tiled transpose `(rows, cols) -> (cols, rows)` into `MaybeUninit`.
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "bounded by src/dst slice dimensions rows * cols <= isize::MAX"
)]
fn transpose_2d_seq<S: Copy, D: Copy>(
    src: &[S],
    dst: &mut [MaybeUninit<D>],
    rows: usize,
    cols: usize,
    cast: fn(S) -> D,
) {
    for r0 in (0..rows).step_by(PACK_TILE_C) {
        let r1 = (r0 + PACK_TILE_C).min(rows);
        for c0 in (0..cols).step_by(PACK_TILE_K) {
            let c1 = (c0 + PACK_TILE_K).min(cols);
            for r in r0..r1 {
                let s_row = &src[r * cols..r * cols + cols];
                for c in c0..c1 {
                    dst[c * rows + r].write(cast(s_row[c]));
                }
            }
        }
    }
}

/// Rayon-parallel L1/L2-tiled transpose `(rows, cols) -> (cols, rows)` into `MaybeUninit`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "r < rows and c < cols with rows * cols bounded by src/dst slice length"
)]
fn transpose_2d_tiled<S: Copy + Sync, D: Copy + Send>(
    src: &[S],
    dst: &mut [MaybeUninit<D>],
    rows: usize,
    cols: usize,
    cast: fn(S) -> D,
) {
    let total = rows * cols;
    if total == 0 {
        return;
    }
    if total < PAR_WORK_THRESHOLD || !should_parallelize(total) {
        transpose_2d_seq(src, dst, rows, cols, cast);
        return;
    }
    let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
    let dst_p = SyncUninitPtr(dst.as_mut_ptr());

    if rows >= cols {
        for_each_col_tile_work(rows, total, |r_start, r_end| {
            for r0 in (r_start..r_end).step_by(PACK_TILE_C) {
                let r1 = (r0 + PACK_TILE_C).min(r_end);
                for c0 in (0..cols).step_by(PACK_TILE_K) {
                    let c1 = (c0 + PACK_TILE_K).min(cols);
                    for r in r0..r1 {
                        // SAFETY: `r < rows` and `rows * cols <= src.len()`, so `r * cols` is in-bounds.
                        let s_row = unsafe { src_p.cast::<S>().add(r * cols) };
                        for c in c0..c1 {
                            // SAFETY: `c < cols` and `r < rows` map to an in-bounds `src` element and a unique `dst` slot.
                            unsafe {
                                dst_p.write_at(c * rows + r, cast(*s_row.add(c)));
                            }
                        }
                    }
                }
            }
        });
    } else {
        for_each_col_tile_work(cols, total, |c_start, c_end| {
            for c0 in (c_start..c_end).step_by(PACK_TILE_C) {
                let c1 = (c0 + PACK_TILE_C).min(c_end);
                for r0 in (0..rows).step_by(PACK_TILE_K) {
                    let r1 = (r0 + PACK_TILE_K).min(rows);
                    for c in c0..c1 {
                        let d_base = c * rows;
                        for r in r0..r1 {
                            // SAFETY: `r < rows` and `c < cols` map to an in-bounds `src` element and a unique `dst` slot.
                            unsafe {
                                let v = *src_p.cast::<S>().add(r * cols + c);
                                dst_p.write_at(d_base + r, cast(v));
                            }
                        }
                    }
                }
            }
        });
    }
}

/// Pack C-contiguous `(n_outer, nlev, n_inner)` -> `LevCol` `(nlev, ncol)` or `ColLev` `(ncol, nlev)`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "total == n_outer * nlev * n_inner > 0 guarantees nlev > 0 and all indices stay within total"
)]
pub fn pack_c_contiguous<S: Copy + Sync, D: Copy + Send>(
    src: &[S],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
    cast: fn(S) -> D,
) -> Vec<D> {
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let ncol = n_outer
        .checked_mul(n_inner)
        .expect("pack_c_contiguous column count overflow");
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let total = nlev
        .checked_mul(ncol)
        .expect("pack_c_contiguous total size overflow");
    assert_eq!(
        src.len(),
        total,
        "pack_c_contiguous expected {total} elements, got {}",
        src.len()
    );
    let mut dst = alloc_uninit_vec::<D>(total);
    if total == 0 {
        // SAFETY: `total == 0`, so `dst` is empty and vacuously initialized.
        return unsafe { assume_init_vec(dst) };
    }
    match layout {
        ColumnLayout::LevCol => {
            if n_inner == 1 {
                transpose_2d_tiled(src, &mut dst, ncol, nlev, cast);
            } else if n_outer == 1 {
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                for_each_col_tile_work(total, total, |s, e| {
                    for i in s..e {
                        // SAFETY: `i < total == src.len() == dst.len()` and each `i` is written by one tile worker.
                        unsafe {
                            dst_p.write_at(i, cast(*src_p.cast::<S>().add(i)));
                        }
                    }
                });
            } else {
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                let pairs = n_outer * nlev;
                for_each_col_tile_work(pairs, total, |p_start, p_end| {
                    for idx in p_start..p_end {
                        let o = idx / nlev;
                        let k = idx % nlev;
                        let s_off = (o * nlev + k) * n_inner;
                        let d_off = (k * n_outer + o) * n_inner;
                        for i in 0..n_inner {
                            // SAFETY: `o < n_outer`, `k < nlev`, `i < n_inner`, so `s_off + i < total` and `d_off + i` is unique and `< total`.
                            unsafe {
                                dst_p.write_at(d_off + i, cast(*src_p.cast::<S>().add(s_off + i)));
                            }
                        }
                    }
                });
            }
        }
        ColumnLayout::ColLev => {
            if n_inner == 1 {
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                for_each_col_tile_work(total, total, |s, e| {
                    for i in s..e {
                        // SAFETY: `i < total == src.len() == dst.len()` and each `i` is written by one tile worker.
                        unsafe {
                            dst_p.write_at(i, cast(*src_p.cast::<S>().add(i)));
                        }
                    }
                });
            } else if n_outer == 1 {
                transpose_2d_tiled(src, &mut dst, nlev, n_inner, cast);
            } else {
                let chunk = nlev * n_inner;
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                for_each_col_tile_work(n_outer, total, |o_start, o_end| {
                    for o in o_start..o_end {
                        let s_o = &src[o * chunk..o * chunk + chunk];
                        // SAFETY: `o < n_outer` guarantees disjoint mutable destination slabs of length `chunk` within `dst`.
                        let d_o =
                            unsafe { std::slice::from_raw_parts_mut(dst_p.add(o * chunk), chunk) };
                        transpose_2d_seq(s_o, d_o, nlev, n_inner, cast);
                    }
                });
            }
        }
    }
    // SAFETY: Every element `0..total` of `dst` was initialized across the disjoint worker ranges above.
    unsafe { assume_init_vec(dst) }
}

#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_wrap,
    reason = "dim >= 1 when total > 0 and caller guarantees array byte offsets fit within isize"
)]
fn spatial_byte_offset(
    mut col: usize,
    spatial_shape: &[usize],
    spatial_strides: &[isize],
) -> isize {
    let mut off: isize = 0;
    for d in (0..spatial_shape.len()).rev() {
        let dim = spatial_shape[d];
        let idx = col % dim;
        col /= dim;
        off += (idx as isize) * spatial_strides[d];
    }
    off
}

/// Pack arbitrary strided (or unaligned) N-D array into `LevCol` `(nlev, ncol)` or `ColLev` `(ncol, nlev)`.
///
/// # Safety
/// `src_p` must be valid for all offsets reachable by `shape` and `strides`.
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_wrap,
    reason = "k < nlev fits in isize and total == nlev * ncol is bounded by caller's valid array allocation"
)]
pub unsafe fn pack_strided<S: Copy + Sync, D: Copy + Send>(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
    cast: fn(S) -> D,
) -> Vec<D> {
    assert_eq!(
        shape.len(),
        strides.len(),
        "pack_strided shape/strides length mismatch"
    );
    assert!(
        v_axis < shape.len(),
        "pack_strided v_axis {v_axis} out of bounds for ndim {}",
        shape.len()
    );
    let nlev = shape[v_axis];
    let spatial_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != v_axis)
        .map(|(_, &s)| s)
        .collect();
    let spatial_strides: Vec<isize> = strides
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != v_axis)
        .map(|(_, &st)| st)
        .collect();
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let ncol: usize = spatial_shape
        .iter()
        .try_fold(1_usize, |a, &b| a.checked_mul(b))
        .expect("pack_strided column count overflow");
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let total = nlev
        .checked_mul(ncol)
        .expect("pack_strided total size overflow");
    let mut dst = alloc_uninit_vec::<D>(total);
    if total == 0 {
        // SAFETY: `total == 0`, so `dst` is empty and vacuously initialized.
        return unsafe { assume_init_vec(dst) };
    }

    let v_stride = strides[v_axis];
    let dst_p = SyncUninitPtr(dst.as_mut_ptr());

    for_each_col_tile_work(ncol, total, |c_start, c_end| {
        let mut col_offsets = Vec::with_capacity(PACK_TILE_C);
        for c0 in (c_start..c_end).step_by(PACK_TILE_C) {
            let c1 = (c0 + PACK_TILE_C).min(c_end);
            col_offsets.clear();
            for c in c0..c1 {
                col_offsets.push(spatial_byte_offset(c, &spatial_shape, &spatial_strides));
            }
            for k0 in (0..nlev).step_by(PACK_TILE_K) {
                let k1 = (k0 + PACK_TILE_K).min(nlev);
                match layout {
                    ColumnLayout::LevCol => {
                        for k in k0..k1 {
                            let d_base = k * ncol;
                            let k_off = (k as isize) * v_stride;
                            for (ci, &c_off) in col_offsets.iter().enumerate() {
                                // SAFETY: Caller guarantees `src_p` is valid for all strided offsets in `shape`, and `d_base + c0 + ci < total` is unique to this tile.
                                unsafe {
                                    let val =
                                        src_p.offset(c_off + k_off).cast::<S>().read_unaligned();
                                    dst_p.write_at(d_base + c0 + ci, cast(val));
                                }
                            }
                        }
                    }
                    ColumnLayout::ColLev => {
                        for (ci, &c_off) in col_offsets.iter().enumerate() {
                            let d_base = (c0 + ci) * nlev;
                            for k in k0..k1 {
                                // SAFETY: Caller guarantees `src_p` is valid for all strided offsets in `shape`, and `d_base + k < total` is unique to this tile.
                                unsafe {
                                    let val = src_p
                                        .offset(c_off + (k as isize) * v_stride)
                                        .cast::<S>()
                                        .read_unaligned();
                                    dst_p.write_at(d_base + k, cast(val));
                                }
                            }
                        }
                    }
                }
            }
        }
    });
    // SAFETY: Every element `0..total` of `dst` was initialized across disjoint column tiles.
    unsafe { assume_init_vec(dst) }
}

/// Unpack C-contiguous 2D array into `(*spatial_before, nlev, *spatial_after)`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "total == n_outer * nlev * n_inner > 0 guarantees nlev > 0 and all indices stay within total"
)]
pub fn unpack_c_contiguous<T: Copy + Send + Sync>(
    src: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<T> {
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let ncol = n_outer
        .checked_mul(n_inner)
        .expect("unpack_c_contiguous column count overflow");
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let total = nlev
        .checked_mul(ncol)
        .expect("unpack_c_contiguous total size overflow");
    assert_eq!(
        src.len(),
        total,
        "unpack_c_contiguous expected {total} elements, got {}",
        src.len()
    );
    let mut dst = alloc_uninit_vec::<T>(total);
    if total == 0 {
        // SAFETY: `total == 0`, so `dst` is empty and vacuously initialized.
        return unsafe { assume_init_vec(dst) };
    }
    let id = |x: T| x;

    match layout {
        ColumnLayout::LevCol => {
            if n_inner == 1 {
                transpose_2d_tiled(src, &mut dst, nlev, ncol, id);
            } else {
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                let pairs = n_outer * nlev;
                for_each_col_tile_work(pairs, total, |p_start, p_end| {
                    for idx in p_start..p_end {
                        let o = idx / nlev;
                        let k = idx % nlev;
                        let s_off = (k * n_outer + o) * n_inner;
                        let d_off = (o * nlev + k) * n_inner;
                        // SAFETY: `o < n_outer` and `k < nlev` give non-overlapping in-bounds ranges of length `n_inner` in `src` and `dst`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_p.cast::<T>().add(s_off),
                                dst_p.add(d_off).cast::<T>(),
                                n_inner,
                            );
                        }
                    }
                });
            }
        }
        ColumnLayout::ColLev => {
            if n_outer == 1 {
                transpose_2d_tiled(src, &mut dst, n_inner, nlev, id);
            } else {
                let chunk = nlev * n_inner;
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                for_each_col_tile_work(n_outer, total, |o_start, o_end| {
                    for o in o_start..o_end {
                        let s_o = &src[o * chunk..o * chunk + chunk];
                        // SAFETY: `o < n_outer` guarantees disjoint mutable destination slabs of length `chunk` within `dst`.
                        let d_o =
                            unsafe { std::slice::from_raw_parts_mut(dst_p.add(o * chunk), chunk) };
                        transpose_2d_seq(s_o, d_o, n_inner, nlev, id);
                    }
                });
            }
        }
    }
    // SAFETY: Every element `0..total` of `dst` was initialized across the disjoint branches above.
    unsafe { assume_init_vec(dst) }
}

/// Unpack strided or unaligned 2D array into `(*spatial_before, nlev, *spatial_after)`.
///
/// # Safety
/// `src_p` must be valid for all offsets in `0..rows` and `0..cols` with strides `s0`, `s1`.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_wrap,
    reason = "r < rows and c < cols fit in isize and r * cols + c < rows * cols by caller's valid-array contract"
)]
pub unsafe fn unpack_strided_2d<T: Copy + Send + Sync>(
    src_p: SyncConstBytePtr,
    rows: usize,
    cols: usize,
    s0: isize,
    s1: isize,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<T> {
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let nelem = rows
        .checked_mul(cols)
        .expect("unpack_strided_2d size overflow");
    let mut tmp = alloc_uninit_vec::<T>(nelem);
    let tmp_p = SyncUninitPtr(tmp.as_mut_ptr());
    for_each_col_tile_work(rows, nelem, |r_start, r_end| {
        for r in r_start..r_end {
            let r_off = (r as isize) * s0;
            for c in 0..cols {
                // SAFETY: Caller guarantees `src_p` is valid at `(r, c)` with strides `(s0, s1)`, and `r * cols + c < nelem` is unique to this tile.
                unsafe {
                    let val = src_p
                        .offset(r_off + (c as isize) * s1)
                        .cast::<T>()
                        .read_unaligned();
                    tmp_p.write_at(r * cols + c, val);
                }
            }
        }
    });
    // SAFETY: Every element `0..nelem` of `tmp` was initialized across disjoint row tiles.
    let tmp_init = unsafe { assume_init_vec(tmp) };
    unpack_c_contiguous(&tmp_init, n_outer, nlev, n_inner, layout)
}

/// Concrete `opt-level = 3` `u8` specialization of [`pack_c_contiguous`].
#[inline(never)]
pub fn pack_c_contiguous_u8(
    src: &[u8],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u8> {
    pack_c_contiguous(src, n_outer, nlev, n_inner, layout, |x| x)
}

/// Concrete `opt-level = 3` `u32` specialization of [`pack_c_contiguous`].
#[inline(never)]
pub fn pack_c_contiguous_u32(
    src: &[u32],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u32> {
    pack_c_contiguous(src, n_outer, nlev, n_inner, layout, |x| x)
}

/// Concrete `opt-level = 3` `u64` specialization of [`pack_c_contiguous`].
#[inline(never)]
pub fn pack_c_contiguous_u64(
    src: &[u64],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u64> {
    pack_c_contiguous(src, n_outer, nlev, n_inner, layout, |x| x)
}

/// Concrete `opt-level = 3` `f64 -> f32` specialization of [`pack_c_contiguous`].
#[inline(never)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "explicit IEEE f64-to-f32 narrowing conversion requested by caller"
)]
pub fn pack_c_contiguous_f64_to_f32(
    src: &[f64],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<f32> {
    pack_c_contiguous(src, n_outer, nlev, n_inner, layout, |x| x as f32)
}

/// Concrete `opt-level = 3` `f32 -> f64` specialization of [`pack_c_contiguous`].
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

/// Concrete `opt-level = 3` `u8` specialization of [`pack_strided`].
///
/// # Safety
/// Same safety contract as [`pack_strided`].
#[inline(never)]
pub unsafe fn pack_strided_u8(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<u8> {
    // SAFETY: Caller upholds `pack_strided` safety contract for `u8` elements.
    unsafe { pack_strided::<u8, u8>(src_p, shape, strides, v_axis, layout, |x| x) }
}

/// Concrete `opt-level = 3` `u32` specialization of [`pack_strided`].
///
/// # Safety
/// Same safety contract as [`pack_strided`].
#[inline(never)]
pub unsafe fn pack_strided_u32(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<u32> {
    // SAFETY: Caller upholds `pack_strided` safety contract for `u32` elements.
    unsafe { pack_strided::<u32, u32>(src_p, shape, strides, v_axis, layout, |x| x) }
}

/// Concrete `opt-level = 3` `u64` specialization of [`pack_strided`].
///
/// # Safety
/// Same safety contract as [`pack_strided`].
#[inline(never)]
pub unsafe fn pack_strided_u64(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<u64> {
    // SAFETY: Caller upholds `pack_strided` safety contract for `u64` elements.
    unsafe { pack_strided::<u64, u64>(src_p, shape, strides, v_axis, layout, |x| x) }
}

/// Concrete `opt-level = 3` `f64 -> f32` specialization of [`pack_strided`].
///
/// # Safety
/// Same safety contract as [`pack_strided`].
#[inline(never)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "explicit IEEE f64-to-f32 narrowing conversion requested by caller"
)]
pub unsafe fn pack_strided_f64_to_f32(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<f32> {
    // SAFETY: Caller upholds `pack_strided` safety contract for `f64` source elements.
    unsafe { pack_strided::<f64, f32>(src_p, shape, strides, v_axis, layout, |x| x as f32) }
}

/// Concrete `opt-level = 3` `f32 -> f64` specialization of [`pack_strided`].
///
/// # Safety
/// Same safety contract as [`pack_strided`].
#[inline(never)]
pub unsafe fn pack_strided_f32_to_f64(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<f64> {
    // SAFETY: Caller upholds `pack_strided` safety contract for `f32` source elements.
    unsafe { pack_strided::<f32, f64>(src_p, shape, strides, v_axis, layout, f64::from) }
}

/// Concrete `opt-level = 3` `u8` specialization of [`unpack_c_contiguous`].
#[inline(never)]
pub fn unpack_c_contiguous_u8(
    src: &[u8],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u8> {
    unpack_c_contiguous(src, n_outer, nlev, n_inner, layout)
}

/// Concrete `opt-level = 3` `u32` specialization of [`unpack_c_contiguous`].
#[inline(never)]
pub fn unpack_c_contiguous_u32(
    src: &[u32],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u32> {
    unpack_c_contiguous(src, n_outer, nlev, n_inner, layout)
}

/// Concrete `opt-level = 3` `u64` specialization of [`unpack_c_contiguous`].
#[inline(never)]
pub fn unpack_c_contiguous_u64(
    src: &[u64],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u64> {
    unpack_c_contiguous(src, n_outer, nlev, n_inner, layout)
}

/// Concrete `opt-level = 3` `u8` specialization of [`unpack_strided_2d`].
///
/// # Safety
/// Same safety contract as [`unpack_strided_2d`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn unpack_strided_2d_u8(
    src_p: SyncConstBytePtr,
    rows: usize,
    cols: usize,
    s0: isize,
    s1: isize,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u8> {
    // SAFETY: Caller upholds `unpack_strided_2d` safety contract for `u8` elements.
    unsafe { unpack_strided_2d::<u8>(src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout) }
}

/// Concrete `opt-level = 3` `u32` specialization of [`unpack_strided_2d`].
///
/// # Safety
/// Same safety contract as [`unpack_strided_2d`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn unpack_strided_2d_u32(
    src_p: SyncConstBytePtr,
    rows: usize,
    cols: usize,
    s0: isize,
    s1: isize,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u32> {
    // SAFETY: Caller upholds `unpack_strided_2d` safety contract for `u32` elements.
    unsafe { unpack_strided_2d::<u32>(src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout) }
}

/// Concrete `opt-level = 3` `u64` specialization of [`unpack_strided_2d`].
///
/// # Safety
/// Same safety contract as [`unpack_strided_2d`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn unpack_strided_2d_u64(
    src_p: SyncConstBytePtr,
    rows: usize,
    cols: usize,
    s0: isize,
    s1: isize,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
) -> Vec<u64> {
    // SAFETY: Caller upholds `unpack_strided_2d` safety contract for `u64` elements.
    unsafe { unpack_strided_2d::<u64>(src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout) }
}

/// Copy a C-contiguous `src` slab into `dst` at `starts` using Rayon parallel byte chunks.
///
/// # Safety
/// `dst_p` and `src_p` must be valid, non-overlapping, and cover the bounds implied by
/// `dst_shape`, `src_shape`, `starts`, and `itemsize`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "byte offsets and strides are bounded by caller-validated dst_shape/src_shape allocations"
)]
pub unsafe fn stitch_bytes_into(
    dst_p: SyncMutBytePtr,
    src_p: SyncConstBytePtr,
    dst_shape: &[usize],
    src_shape: &[usize],
    starts: &[usize],
    itemsize: usize,
) {
    let ndim = dst_shape.len();
    if ndim == 0 {
        // SAFETY: `ndim == 0` scalar copy; caller guarantees `src_p` and `dst_p` are valid and non-overlapping for `itemsize` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src_p.as_ptr(), dst_p.as_ptr(), itemsize);
        }
        return;
    }
    let src_nelem: usize = src_shape.iter().product();
    if src_nelem == 0 {
        return;
    }
    let total_bytes = src_nelem * itemsize;

    let mut split = ndim;
    while split > 0 && starts[split - 1] == 0 && src_shape[split - 1] == dst_shape[split - 1] {
        split -= 1;
    }
    let use_par = total_bytes >= STITCH_CHUNK_BYTES && should_parallelize(total_bytes);

    if split <= 1 {
        let lead_stride_bytes: usize = dst_shape[1..].iter().product::<usize>() * itemsize;
        let base_off = if split == 1 {
            starts[0] * lead_stride_bytes
        } else {
            0
        };
        if use_par {
            let n_chunks = total_bytes.div_ceil(STITCH_CHUNK_BYTES);
            (0..n_chunks).into_par_iter().for_each(|ci| {
                let off = ci * STITCH_CHUNK_BYTES;
                let len = (total_bytes - off).min(STITCH_CHUNK_BYTES);
                // SAFETY: `off + len <= total_bytes` and chunks `[off, off + len)` are disjoint across workers within caller-guaranteed non-overlapping bounds.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_p.add(off), dst_p.add(base_off + off), len);
                }
            });
        } else {
            // SAFETY: `total_bytes` lies within caller-guaranteed non-overlapping `src_p` and `dst_p` bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(src_p.as_ptr(), dst_p.add(base_off), total_bytes);
            }
        }
    } else {
        let row_bytes: usize = src_shape[split..].iter().product::<usize>() * itemsize;
        let outer_count: usize = src_shape[..split].iter().product();
        let mut dst_strides = vec![itemsize; ndim];
        for d in (0..ndim.saturating_sub(1)).rev() {
            dst_strides[d] = dst_strides[d + 1] * dst_shape[d + 1];
        }
        let run_row = |o: usize| {
            let mut rem = o;
            let mut d_off = 0usize;
            for d in (0..split).rev() {
                let dim = src_shape[d];
                let idx = rem % dim;
                rem /= dim;
                d_off += (starts[d] + idx) * dst_strides[d];
            }
            let s_off = o * row_bytes;
            // SAFETY: Each outer slab index `o` maps to a unique, non-overlapping destination row range of `row_bytes` within caller-guaranteed bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(src_p.add(s_off), dst_p.add(d_off), row_bytes);
            }
        };
        if use_par {
            (0..outer_count).into_par_iter().for_each(run_row);
        } else {
            (0..outer_count).for_each(run_row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_mask_none_and_masked_paths() {
        let vals = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(apply_optional_mask_to_nan(&vals, 2, 3, None).is_none());
        let all_ok = vec![true; 3];
        assert!(apply_optional_mask_to_nan(&vals, 2, 3, Some(&all_ok)).is_none());

        let m1d = vec![true, false, true];
        let out_1d = apply_optional_mask_to_nan(&vals, 2, 3, Some(&m1d)).unwrap();
        assert_eq!(out_1d[0], 1.0);
        assert!(out_1d[1].is_nan());
        assert_eq!(out_1d[2], 3.0);
        assert_eq!(out_1d[3], 4.0);
        assert!(out_1d[4].is_nan());
        assert_eq!(out_1d[5], 6.0);

        let mut m2d = vec![true; 6];
        m2d[4] = false;
        let out_2d = apply_optional_mask_to_nan(&vals, 2, 3, Some(&m2d)).unwrap();
        assert_eq!(out_2d[1], 2.0);
        assert!(out_2d[4].is_nan());

        // Exercise parallel branch (>= MASK_PAR_THRESHOLD)
        let nsrc = 20_000_usize;
        let big_vals: Vec<f32> = (0..2 * nsrc).map(|i| i as f32).collect();
        let mut big_mask = vec![true; nsrc];
        big_mask[17_777] = false;
        let out_big = apply_optional_mask_to_nan(&big_vals, 2, nsrc, Some(&big_mask)).unwrap();
        assert!(out_big[17_777].is_nan());
        assert!(out_big[nsrc + 17_777].is_nan());
        assert_eq!(out_big[17_776], 17_776.0);
    }

    #[test]
    fn transpose_2d_and_3d_exact_parity() {
        assert!(transpose_2d_row_to_col::<f64>(&[], 0, 5).is_empty());
        let rows = 37_usize;
        let cols = 53_usize;
        let src2: Vec<u32> = (0..(rows * cols) as u32).collect();
        let dst2 = transpose_2d_row_to_col(&src2, rows, cols);
        for c in 0..cols {
            for r in 0..rows {
                assert_eq!(dst2[c * rows + r], src2[r * cols + c]);
            }
        }

        assert!(transpose_3d_row_to_col::<f32>(&[], 2, 0, 3).is_empty());
        let (d0, d1, d2) = (5_usize, 7_usize, 19_usize);
        let src3: Vec<u32> = (0..(d0 * d1 * d2) as u32).collect();
        let dst3 = transpose_3d_row_to_col(&src3, d0, d1, d2);
        for k in 0..d2 {
            for j in 0..d1 {
                for i in 0..d0 {
                    assert_eq!(dst3[(k * d1 + j) * d0 + i], src3[(i * d1 + j) * d2 + k]);
                }
            }
        }
    }

    #[test]
    fn pack_and_unpack_c_contiguous_roundtrip_and_zero_dims() {
        assert!(pack_c_contiguous(&[] as &[f64], 0, 3, 2, ColumnLayout::LevCol, |x| x).is_empty());
        assert!(unpack_c_contiguous(&[] as &[f64], 2, 0, 3, ColumnLayout::ColLev).is_empty());
        let (n_outer, nlev, n_inner) = (2, 3, 4);
        let src: Vec<u32> = (0..(n_outer * nlev * n_inner) as u32).collect();
        for layout in [ColumnLayout::LevCol, ColumnLayout::ColLev] {
            let packed = pack_c_contiguous(&src, n_outer, nlev, n_inner, layout, |x| x);
            let unpacked = unpack_c_contiguous(&packed, n_outer, nlev, n_inner, layout);
            assert_eq!(unpacked, src);
        }
    }

    #[test]
    #[should_panic(expected = "pack_c_contiguous expected 4 elements, got 1")]
    fn pack_c_contiguous_rejects_short_slice() {
        let _ = pack_c_contiguous(&[1.0_f64], 1, 2, 2, ColumnLayout::LevCol, |x| x);
    }

    #[test]
    #[should_panic(expected = "pack_c_contiguous column count overflow")]
    fn pack_c_contiguous_rejects_ncol_overflow() {
        let _ = pack_c_contiguous(&[1.0_f64], usize::MAX, 1, 2, ColumnLayout::LevCol, |x| x);
    }

    #[test]
    #[should_panic(expected = "pack_c_contiguous total size overflow")]
    fn pack_c_contiguous_rejects_total_overflow() {
        let _ = pack_c_contiguous(&[1.0_f64], usize::MAX, 2, 1, ColumnLayout::ColLev, |x| x);
    }

    #[test]
    #[should_panic(expected = "unpack_c_contiguous expected 4 elements, got 1")]
    fn unpack_c_contiguous_rejects_short_slice() {
        let _ = unpack_c_contiguous(&[1.0_f64], 1, 2, 2, ColumnLayout::LevCol);
    }

    #[test]
    #[should_panic(expected = "unpack_c_contiguous column count overflow")]
    fn unpack_c_contiguous_rejects_ncol_overflow() {
        let _ = unpack_c_contiguous(&[1.0_f64], usize::MAX, 1, 2, ColumnLayout::ColLev);
    }

    #[test]
    #[should_panic(expected = "unpack_c_contiguous total size overflow")]
    fn unpack_c_contiguous_rejects_total_overflow() {
        let _ = unpack_c_contiguous(&[1.0_f64], usize::MAX, 2, 1, ColumnLayout::LevCol);
    }
}

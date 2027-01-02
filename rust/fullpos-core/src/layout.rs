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

use crate::precision::{FullposFloat, PAR_WORK_THRESHOLD};
use crate::streaming::{
    for_each_col_tile_work, par_all_range, par_chunks_mut, par_for_each_range, should_parallelize,
    STREAM_TILE_COLS,
};

const MASK_PAR_THRESHOLD: usize = 16_384;
const TRANSPOSE_BLOCK_2D: usize = 32;
const TRANSPOSE_BLOCK_3D: usize = 16;
const PACK_TILE_C: usize = 64;
const PACK_TILE_K: usize = 16;
const STITCH_CHUNK_BYTES: usize = 262_144;

/// Apply an optional validity mask (`true` = valid, `false` = invalid/NaN) across `nfields`
/// fields of length `nsrc`, returning `None` when no mask is supplied or all entries are valid.
pub fn apply_optional_mask_to_nan<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nsrc: usize,
    mask: Option<&[bool]>,
) -> Option<Vec<T>> {
    let m = mask?;
    let all_valid = par_all_range(
        m.len(),
        MASK_PAR_THRESHOLD,
        m.len() >= MASK_PAR_THRESHOLD && should_parallelize(m.len()),
        |start, end| m[start..end].iter().all(|&ok| ok),
    );
    if all_valid {
        return None;
    }
    let nan = T::from_f64(f64::NAN);
    if values.len() >= MASK_PAR_THRESHOLD && nsrc > 0 && should_parallelize(values.len()) {
        let mut masked = vec![T::ZERO; values.len()];
        if m.len() == values.len() {
            par_chunks_mut(&mut masked, MASK_PAR_THRESHOLD, true, |start, dst_c| {
                let end = start.saturating_add(dst_c.len());
                let src_c = &values[start..end];
                let m_c = &m[start..end];
                for ((dst, &v), &ok) in dst_c.iter_mut().zip(src_c.iter()).zip(m_c.iter()) {
                    *dst = if ok { v } else { nan };
                }
            });
        } else {
            par_chunks_mut(&mut masked, nsrc, true, |start, dst_row| {
                let end = start.saturating_add(dst_row.len());
                let src_row = &values[start..end];
                for ((dst, &v), &ok) in dst_row.iter_mut().zip(src_row.iter()).zip(m.iter()) {
                    *dst = if ok { v } else { nan };
                }
            });
        }
        return Some(masked);
    }
    let mut masked = Vec::with_capacity(values.len());
    if m.len() == nsrc {
        if nsrc > 0 {
            for row in values.chunks_exact(nsrc).take(nfields) {
                for (&v, &ok) in row.iter().zip(m.iter()) {
                    masked.push(if ok { v } else { nan });
                }
            }
        }
    } else {
        for (&v, &ok) in values.iter().zip(m.iter()) {
            masked.push(if ok { v } else { nan });
        }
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

#[inline(always)]
fn identity<T>(x: T) -> T {
    x
}

#[inline(always)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "r1 <= rows, c1 <= cols, and rows * cols bounded by valid src/dst slices"
)]
unsafe fn transpose_2d_block<S: Copy, D: Copy, F: Fn(S) -> D + Copy>(
    src_p: SyncConstBytePtr,
    dst_p: SyncUninitPtr<D>,
    rows: usize,
    cols: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    cast: F,
) {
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

#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "r_end <= rows and c < cols bounded by valid src/dst slices"
)]
unsafe fn transpose_2d_row_range<S: Copy, D: Copy, F: Fn(S) -> D + Copy>(
    src_p: SyncConstBytePtr,
    dst_p: SyncUninitPtr<D>,
    rows: usize,
    cols: usize,
    r_start: usize,
    r_end: usize,
    cast: F,
) {
    for r0 in (r_start..r_end).step_by(PACK_TILE_C) {
        let r1 = (r0 + PACK_TILE_C).min(r_end);
        for c0 in (0..cols).step_by(PACK_TILE_K) {
            let c1 = (c0 + PACK_TILE_K).min(cols);
            // SAFETY: `r0..r1` and `c0..c1` are within `0..rows` x `0..cols` and disjoint across workers.
            unsafe {
                transpose_2d_block(src_p, dst_p, rows, cols, r0, r1, c0, c1, cast);
            }
        }
    }
}

#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "c_end <= cols and r < rows bounded by valid src/dst slices"
)]
unsafe fn transpose_2d_col_range<S: Copy, D: Copy, F: Fn(S) -> D + Copy>(
    src_p: SyncConstBytePtr,
    dst_p: SyncUninitPtr<D>,
    rows: usize,
    cols: usize,
    c_start: usize,
    c_end: usize,
    cast: F,
) {
    for c0 in (c_start..c_end).step_by(PACK_TILE_C) {
        let c1 = (c0 + PACK_TILE_C).min(c_end);
        for r0 in (0..rows).step_by(PACK_TILE_K) {
            let r1 = (r0 + PACK_TILE_K).min(rows);
            // SAFETY: `r0..r1` and `c0..c1` are within `0..rows` x `0..cols` and disjoint across workers.
            unsafe {
                transpose_2d_block(src_p, dst_p, rows, cols, r0, r1, c0, c1, cast);
            }
        }
    }
}

/// Sequential L1/L2-tiled transpose `(rows, cols) -> (cols, rows)` into `MaybeUninit`,
/// choosing contiguous-write loop ordering when `rows < cols`.
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "bounded by src/dst slice dimensions rows * cols <= isize::MAX"
)]
fn transpose_2d_seq<S: Copy, D: Copy, F: Fn(S) -> D + Copy>(
    src: &[S],
    dst: &mut [MaybeUninit<D>],
    rows: usize,
    cols: usize,
    cast: F,
) {
    let total = rows * cols;
    if total == 0 {
        return;
    }
    assert!(
        src.len() >= total && dst.len() >= total,
        "transpose_2d_seq slice too small for {rows}x{cols}"
    );
    let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
    let dst_p = SyncUninitPtr(dst.as_mut_ptr());
    // SAFETY: `src` and `dst` cover `0..rows` x `0..cols` with length at least `total`.
    unsafe {
        if rows >= cols {
            transpose_2d_row_range(src_p, dst_p, rows, cols, 0, rows, cast);
        } else {
            transpose_2d_col_range(src_p, dst_p, rows, cols, 0, cols, cast);
        }
    }
}

#[inline]
fn batched_tile_step(total_tasks: usize, elems_per_task: usize, n_threads: usize) -> usize {
    let target_tasks = n_threads.saturating_mul(4).max(1);
    let by_elems = 4_096_usize.checked_div(elems_per_task.max(1)).unwrap_or(1);
    let by_threads = total_tasks.checked_div(target_tasks).unwrap_or(1);
    by_elems.min(by_threads).max(1)
}

/// Parallel L1/L2-tiled batched transpose `(n_outer, rows, cols) -> (n_outer, cols, rows)`
/// into `MaybeUninit`, parallelizing across `(outer_slab, major_tile)` so small `n_outer`
/// arrays utilize all active Rayon workers.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "total == n_outer * rows * cols is bounded by validated src/dst slice lengths"
)]
fn transpose_2d_batched<S: Copy + Sync, D: Copy + Send, F: Fn(S) -> D + Copy + Sync>(
    src: &[S],
    dst: &mut [MaybeUninit<D>],
    n_outer: usize,
    rows: usize,
    cols: usize,
    cast: F,
) {
    let chunk = rows * cols;
    let total = n_outer * chunk;
    if total == 0 {
        return;
    }
    assert!(
        src.len() >= total && dst.len() >= total,
        "transpose_2d_batched slice too small for {n_outer}x{rows}x{cols}"
    );
    if total < PAR_WORK_THRESHOLD || !should_parallelize(total) {
        for o in 0..n_outer {
            let off = o * chunk;
            transpose_2d_seq(
                &src[off..off + chunk],
                &mut dst[off..off + chunk],
                rows,
                cols,
                cast,
            );
        }
        return;
    }
    let src_base = SyncConstBytePtr(src.as_ptr().cast::<u8>());
    let dst_base = SyncUninitPtr(dst.as_mut_ptr());
    let row_major_split = rows >= cols;
    let (major_dim, minor_dim) = if row_major_split {
        (rows, cols)
    } else {
        (cols, rows)
    };
    let n_threads = crate::thread_pool::active_rayon_threads().max(1);
    let total_major = n_outer * major_dim;
    let tile_len = if total_major >= STREAM_TILE_COLS.saturating_mul(n_threads.saturating_mul(2)) {
        STREAM_TILE_COLS
    } else {
        total_major
            .checked_div(n_threads.saturating_mul(4))
            .unwrap_or(STREAM_TILE_COLS)
            .clamp(32, STREAM_TILE_COLS)
    };
    let tiles_per_slab = major_dim.div_ceil(tile_len);
    let total_tiles = n_outer * tiles_per_slab;
    let elems_per_tile = tile_len.min(major_dim).saturating_mul(minor_dim).max(1);
    let tile_step = batched_tile_step(total_tiles, elems_per_tile, n_threads);

    par_for_each_range(total_tiles, tile_step, true, |t_start, t_end| {
        for t in t_start..t_end {
            let o = t / tiles_per_slab;
            let m_idx = t % tiles_per_slab;
            let m_start = m_idx * tile_len;
            let m_end = (m_start + tile_len).min(major_dim);
            let slab_off = o * chunk;
            // SAFETY: `o < n_outer`, `[m_start, m_end)` is disjoint across tiles `t`, and `slab_off + chunk <= total`.
            unsafe {
                let s_p = SyncConstBytePtr(src_base.cast::<S>().add(slab_off).cast::<u8>());
                let d_p = SyncUninitPtr(dst_base.add(slab_off));
                if row_major_split {
                    transpose_2d_row_range(s_p, d_p, rows, cols, m_start, m_end, cast);
                } else {
                    transpose_2d_col_range(s_p, d_p, rows, cols, m_start, m_end, cast);
                }
            }
        }
    });
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "total == n_outer * nlev * n_inner is bounded by validated src/dst slices"
)]
fn for_each_levcol_slab_chunk<F: Fn(usize, usize, usize) + Sync>(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    total: usize,
    f: F,
) {
    let pairs = n_outer * nlev;
    let n_threads = crate::thread_pool::active_rayon_threads().max(1);
    let target_tasks = n_threads.saturating_mul(4);
    let chunks_per_row = if pairs >= target_tasks || n_inner < 1_024 {
        1
    } else {
        target_tasks
            .div_ceil(pairs)
            .min((n_inner / 512).max(1))
            .max(1)
    };
    let inner_step = n_inner.div_ceil(chunks_per_row);
    let total_tasks = pairs * chunks_per_row;
    let elems_per_task = inner_step.min(n_inner).max(1);
    let task_step = batched_tile_step(total_tasks, elems_per_task, n_threads);
    let parallel = total >= PAR_WORK_THRESHOLD && should_parallelize(total);

    par_for_each_range(total_tasks, task_step, parallel, |t_start, t_end| {
        for t in t_start..t_end {
            let idx = t / chunks_per_row;
            let ic = t % chunks_per_row;
            let o = idx / nlev;
            let k = idx % nlev;
            let i0 = ic * inner_step;
            let len = n_inner.saturating_sub(i0).min(inner_step);
            if len == 0 {
                continue;
            }
            let lev_outer_off = (o * nlev + k) * n_inner + i0;
            let lev_first_off = (k * n_outer + o) * n_inner + i0;
            f(lev_outer_off, lev_first_off, len);
        }
    });
}

fn copy_cast_parallel<S: Copy + Sync, D: Copy + Send, F: Fn(S) -> D + Copy + Sync>(
    src: &[S],
    dst: &mut [MaybeUninit<D>],
    cast: F,
) {
    let total = src.len();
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
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "s <= e <= total == src.len() == dst.len()"
)]
fn copy_bytes_parallel<T: Copy + Send + Sync>(src: &[T], dst: &mut [MaybeUninit<T>]) {
    let total = src.len();
    let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
    let dst_p = SyncUninitPtr(dst.as_mut_ptr());
    for_each_col_tile_work(total, total, |s, e| {
        // SAFETY: `[s, e)` is disjoint and within `0..total` for both `src` and `dst`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_p.cast::<T>().add(s),
                dst_p.add(s).cast::<T>(),
                e - s,
            );
        }
    });
}

/// Pack C-contiguous `(n_outer, nlev, n_inner)` -> `LevCol` `(nlev, ncol)` or `ColLev` `(ncol, nlev)`
/// for identical source and destination element types using `copy_nonoverlapping` on contiguous planes.
pub fn pack_c_contiguous_copy<T: Copy + Send + Sync>(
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
        .expect("pack_c_contiguous_copy column count overflow");
    #[expect(
        clippy::expect_used,
        reason = "public infallible-return API; size overflow cannot return Result without breaking semver"
    )]
    let total = nlev
        .checked_mul(ncol)
        .expect("pack_c_contiguous_copy total size overflow");
    assert_eq!(
        src.len(),
        total,
        "pack_c_contiguous_copy expected {total} elements, got {}",
        src.len()
    );
    let mut dst = alloc_uninit_vec::<T>(total);
    if total == 0 {
        // SAFETY: `total == 0`, so `dst` is empty and vacuously initialized.
        return unsafe { assume_init_vec(dst) };
    }
    match layout {
        ColumnLayout::LevCol => {
            if n_inner == 1 {
                transpose_2d_batched(src, &mut dst, 1, ncol, nlev, identity);
            } else if n_outer == 1 || nlev == 1 {
                copy_bytes_parallel(src, &mut dst);
            } else {
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                for_each_levcol_slab_chunk(n_outer, nlev, n_inner, total, |s_off, d_off, len| {
                    // SAFETY: `s_off..s_off + len` and `d_off..d_off + len` are disjoint in-bounds ranges.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_p.cast::<T>().add(s_off),
                            dst_p.add(d_off).cast::<T>(),
                            len,
                        );
                    }
                });
            }
        }
        ColumnLayout::ColLev => {
            if n_inner == 1 || nlev == 1 {
                copy_bytes_parallel(src, &mut dst);
            } else {
                transpose_2d_batched(src, &mut dst, n_outer, nlev, n_inner, identity);
            }
        }
    }
    // SAFETY: Every element `0..total` of `dst` was initialized across the disjoint worker ranges above.
    unsafe { assume_init_vec(dst) }
}

/// Pack C-contiguous `(n_outer, nlev, n_inner)` -> `LevCol` `(nlev, ncol)` or `ColLev` `(ncol, nlev)`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "total == n_outer * nlev * n_inner > 0 guarantees nlev > 0 and all indices stay within total"
)]
pub fn pack_c_contiguous<S: Copy + Sync, D: Copy + Send, F: Fn(S) -> D + Copy + Sync>(
    src: &[S],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
    cast: F,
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
                transpose_2d_batched(src, &mut dst, 1, ncol, nlev, cast);
            } else if n_outer == 1 || nlev == 1 {
                copy_cast_parallel(src, &mut dst, cast);
            } else {
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                for_each_levcol_slab_chunk(n_outer, nlev, n_inner, total, |s_off, d_off, len| {
                    for i in 0..len {
                        // SAFETY: `s_off + i < total` and `d_off + i < total` is unique across disjoint slab chunks.
                        unsafe {
                            dst_p.write_at(d_off + i, cast(*src_p.cast::<S>().add(s_off + i)));
                        }
                    }
                });
            }
        }
        ColumnLayout::ColLev => {
            if n_inner == 1 || nlev == 1 {
                copy_cast_parallel(src, &mut dst, cast);
            } else {
                transpose_2d_batched(src, &mut dst, n_outer, nlev, n_inner, cast);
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

#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "axis dims are > 1 and core element index stays within core_total <= dst.len()"
)]
fn core_elem_index(mut idx: usize, axes: &[(usize, isize)], core_strides: &[usize]) -> usize {
    let mut core_off = 0usize;
    for d in (0..axes.len()).rev() {
        let dim = axes[d].0;
        let coord = idx % dim;
        idx /= dim;
        core_off += coord * core_strides[d];
    }
    core_off
}

#[inline]
fn is_c_contiguous_aligned<S>(src_p: SyncConstBytePtr, dims: &[usize], strides: &[isize]) -> bool {
    if !(src_p.as_ptr() as usize).is_multiple_of(std::mem::align_of::<S>()) {
        return false;
    }
    let Ok(mut expected) = isize::try_from(std::mem::size_of::<S>()) else {
        return false;
    };
    for (&dim, &st) in dims.iter().zip(strides.iter()).rev() {
        if st != expected {
            return false;
        }
        let Ok(dim_i) = isize::try_from(dim) else {
            return false;
        };
        let Some(next) = expected.checked_mul(dim_i) else {
            return false;
        };
        expected = next;
    }
    true
}

fn fill_parallel<D: Copy + Send + Sync>(dst: &mut [MaybeUninit<D>], val: D) {
    let total = dst.len();
    let dst_p = SyncUninitPtr(dst.as_mut_ptr());
    for_each_col_tile_work(total, total, |s, e| {
        for i in s..e {
            // SAFETY: `i < total == dst.len()` and each index is written by one disjoint tile worker.
            unsafe {
                dst_p.write_at(i, val);
            }
        }
    });
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "rep >= 2 and unit_len * rep == dst.len(), so all slice indices are in bounds"
)]
fn replicate_leading_chunks<D: Copy + Send + Sync>(
    dst: &mut [MaybeUninit<D>],
    unit_len: usize,
    rep: usize,
) {
    if rep <= 1 || unit_len == 0 {
        return;
    }
    let total = unit_len * rep;
    let copies = rep - 1;
    let n_threads = crate::thread_pool::active_rayon_threads().max(1);
    let target_tasks = n_threads.saturating_mul(4);
    let chunks_per_copy = if copies >= target_tasks || unit_len < 1_024 {
        1
    } else {
        target_tasks
            .div_ceil(copies)
            .min((unit_len / 512).max(1))
            .max(1)
    };
    let chunk_step = unit_len.div_ceil(chunks_per_copy);
    let total_tasks = copies * chunks_per_copy;
    let elems_per_task = chunk_step.min(unit_len).max(1);
    let task_step = batched_tile_step(total_tasks, elems_per_task, n_threads);
    let parallel = total >= PAR_WORK_THRESHOLD && should_parallelize(total);

    let (first, rest) = dst.split_at_mut(unit_len);
    let src_p = SyncConstBytePtr(first.as_ptr().cast::<u8>());
    let dst_p = SyncUninitPtr(rest.as_mut_ptr());
    par_for_each_range(total_tasks, task_step, parallel, |t_start, t_end| {
        for t in t_start..t_end {
            let r = t / chunks_per_copy;
            let ic = t % chunks_per_copy;
            let c0 = ic * chunk_step;
            let len = unit_len.saturating_sub(c0).min(chunk_step);
            if len == 0 {
                continue;
            }
            let d_off = r * unit_len + c0;
            // SAFETY: `first` (`dst[0..unit_len]`) is initialized and read-only during replication,
            // and `rest` (`dst[unit_len..]`) is a disjoint mutable slice; distinct tasks write to
            // non-overlapping `d_off..d_off + len` sub-ranges within `rest`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_p.cast::<D>().add(c0),
                    dst_p.add(d_off).cast::<D>(),
                    len,
                );
            }
        }
    });
}

#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_wrap,
    reason = "core_dims has non-empty dimensions with product == dst.len(), bounded by caller's valid array"
)]
unsafe fn pack_core_into<S: Copy + Sync, D: Copy + Send + Sync, F: Fn(S) -> D + Copy + Sync>(
    src_p: SyncConstBytePtr,
    core_dims: &[usize],
    core_strides: &[isize],
    dst: &mut [MaybeUninit<D>],
    cast: F,
    same_type: bool,
) {
    let core_total = dst.len();
    if core_total == 0 {
        return;
    }
    if is_c_contiguous_aligned::<S>(src_p, core_dims, core_strides) {
        if same_type && std::mem::size_of::<S>() == std::mem::size_of::<D>() {
            let dst_p = SyncUninitPtr(dst.as_mut_ptr());
            for_each_col_tile_work(core_total, core_total, |s, e| {
                // SAFETY: `src_p` is C-contiguous and aligned for `S` (same layout as `D` when `same_type` is true), and `[s, e)` is disjoint across workers.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_p.cast::<D>().add(s),
                        dst_p.add(s).cast::<D>(),
                        e - s,
                    );
                }
            });
        } else {
            // SAFETY: `src_p` is non-empty, C-contiguous, and aligned for `S` over `core_total` elements.
            let src_slice = unsafe { std::slice::from_raw_parts(src_p.cast::<S>(), core_total) };
            copy_cast_parallel(src_slice, dst, cast);
        }
        return;
    }

    let last = core_dims.len() - 1;
    let last_dim = core_dims[last];
    let last_stride = core_strides[last];
    let n_rows = core_total / last_dim;
    let dst_p = SyncUninitPtr(dst.as_mut_ptr());
    if n_rows == 1 {
        for_each_col_tile_work(last_dim, core_total, |s, e| {
            for i in s..e {
                // SAFETY: Caller guarantees `src_p` is valid for all strided offsets in `core_dims`; `i` is unique to this tile.
                unsafe {
                    let val = src_p
                        .offset((i as isize) * last_stride)
                        .cast::<S>()
                        .read_unaligned();
                    dst_p.write_at(i, cast(val));
                }
            }
        });
    } else {
        let outer_dims = &core_dims[..last];
        let outer_strides = &core_strides[..last];
        for_each_col_tile_work(n_rows, core_total, |r_start, r_end| {
            for r in r_start..r_end {
                let row_off = spatial_byte_offset(r, outer_dims, outer_strides);
                let d_base = r * last_dim;
                for i in 0..last_dim {
                    // SAFETY: Caller guarantees `src_p` is valid for all strided offsets in `core_dims`; `d_base + i` is unique to row `r`.
                    unsafe {
                        let val = src_p
                            .offset(row_off + (i as isize) * last_stride)
                            .cast::<S>()
                            .read_unaligned();
                        dst_p.write_at(d_base + i, cast(val));
                    }
                }
            }
        });
    }
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "all products and chunk indices are bounded by validated dst.len() == total"
)]
unsafe fn pack_strided_broadcast<
    S: Copy + Sync,
    D: Copy + Send + Sync,
    F: Fn(S) -> D + Copy + Sync,
>(
    src_p: SyncConstBytePtr,
    out_dims: &[usize],
    out_strides: &[isize],
    dst: &mut [MaybeUninit<D>],
    cast: F,
    same_type: bool,
) {
    let total = dst.len();
    let mut axes: Vec<(usize, isize)> = Vec::with_capacity(out_dims.len());
    for (&dim, &st) in out_dims.iter().zip(out_strides.iter()) {
        if dim == 1 {
            continue;
        }
        if st == 0 {
            if let Some(last) = axes.last_mut() {
                if last.1 == 0 {
                    last.0 *= dim;
                    continue;
                }
            }
        }
        axes.push((dim, st));
    }

    let leading_rep = if axes.first().is_some_and(|&(_, st)| st == 0) {
        axes.remove(0).0
    } else {
        1
    };

    if axes.is_empty() {
        // SAFETY: `total > 0`, so `src_p` points to at least one valid `S` element.
        let val = unsafe { cast(src_p.cast::<S>().read_unaligned()) };
        fill_parallel(dst, val);
        return;
    }

    let unit_total = total / leading_rep;
    let has_inner_bcast = axes.iter().any(|&(_, st)| st == 0);
    if !has_inner_bcast {
        let core_dims: Vec<usize> = axes.iter().map(|&(d, _)| d).collect();
        let core_strides: Vec<isize> = axes.iter().map(|&(_, s)| s).collect();
        // SAFETY: `src_p` is valid for all strided offsets in `core_dims`, and `dst[..unit_total]` is in bounds.
        unsafe {
            pack_core_into(
                src_p,
                &core_dims,
                &core_strides,
                &mut dst[..unit_total],
                cast,
                same_type,
            );
        }
        replicate_leading_chunks(dst, unit_total, leading_rep);
        return;
    }

    let core_dims: Vec<usize> = axes
        .iter()
        .filter(|&&(_, st)| st != 0)
        .map(|&(d, _)| d)
        .collect();
    let core_strides: Vec<isize> = axes
        .iter()
        .filter(|&&(_, st)| st != 0)
        .map(|&(_, s)| s)
        .collect();
    let core_total: usize = core_dims.iter().product();
    let mut core_uninit = alloc_uninit_vec::<D>(core_total);
    // SAFETY: `src_p` is valid for all strided offsets in `core_dims`, and `core_uninit` has length `core_total`.
    unsafe {
        pack_core_into(
            src_p,
            &core_dims,
            &core_strides,
            &mut core_uninit,
            cast,
            same_type,
        );
    }
    // SAFETY: `pack_core_into` initialized all `core_total` elements of `core_uninit`.
    let core = unsafe { assume_init_vec(core_uninit) };

    let dst_p = SyncUninitPtr(dst.as_mut_ptr());
    let last_idx = axes.len() - 1;
    if axes[last_idx].1 == 0 {
        let rep_inner = axes[last_idx].0;
        let outer_axes = &axes[..last_idx];
        let mut core_elem_strides = vec![0usize; outer_axes.len()];
        let mut stride = 1usize;
        for d in (0..outer_axes.len()).rev() {
            if outer_axes[d].1 != 0 {
                core_elem_strides[d] = stride;
                stride *= outer_axes[d].0;
            }
        }
        let n_runs = unit_total / rep_inner;
        for_each_col_tile_work(n_runs, unit_total, |r_start, r_end| {
            for r in r_start..r_end {
                let c_idx = core_elem_index(r, outer_axes, &core_elem_strides);
                let val = core[c_idx];
                let d_base = r * rep_inner;
                for i in 0..rep_inner {
                    // SAFETY: `d_base + i < unit_total <= dst.len()` is unique to run `r`.
                    unsafe {
                        dst_p.write_at(d_base + i, val);
                    }
                }
            }
        });
    } else {
        let last_bcast = axes.iter().rposition(|&(_, st)| st == 0).unwrap_or(0);
        let split = last_bcast + 1;
        let inner_run: usize = axes[split..].iter().map(|&(d, _)| d).product();
        let outer_axes = &axes[..split];
        let mut core_chunk_strides = vec![0usize; outer_axes.len()];
        let mut stride = 1usize;
        for d in (0..outer_axes.len()).rev() {
            if outer_axes[d].1 != 0 {
                core_chunk_strides[d] = stride;
                stride *= outer_axes[d].0;
            }
        }
        let n_chunks = unit_total / inner_run;
        let n_threads = crate::thread_pool::active_rayon_threads().max(1);
        let target_tasks = n_threads.saturating_mul(4);
        let subchunks = if n_chunks >= target_tasks || inner_run < 1_024 {
            1
        } else {
            target_tasks
                .div_ceil(n_chunks)
                .min((inner_run / 512).max(1))
                .max(1)
        };
        let inner_step = inner_run.div_ceil(subchunks);
        let total_tasks = n_chunks * subchunks;
        let elems_per_task = inner_step.min(inner_run).max(1);
        let task_step = batched_tile_step(total_tasks, elems_per_task, n_threads);
        let parallel = unit_total >= PAR_WORK_THRESHOLD && should_parallelize(unit_total);
        let core_p = SyncConstBytePtr(core.as_ptr().cast::<u8>());

        par_for_each_range(total_tasks, task_step, parallel, |t_start, t_end| {
            for t in t_start..t_end {
                let c = t / subchunks;
                let ic = t % subchunks;
                let i0 = ic * inner_step;
                let len = inner_run.saturating_sub(i0).min(inner_step);
                if len == 0 {
                    continue;
                }
                let core_chunk = core_elem_index(c, outer_axes, &core_chunk_strides);
                let s_off = core_chunk * inner_run + i0;
                let d_off = c * inner_run + i0;
                // SAFETY: `s_off + len <= core.len()` and `d_off + len <= unit_total <= dst.len()` is disjoint across tasks.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        core_p.cast::<D>().add(s_off),
                        dst_p.add(d_off).cast::<D>(),
                        len,
                    );
                }
            }
        });
    }

    replicate_leading_chunks(dst, unit_total, leading_rep);
}

#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_wrap,
    reason = "k < nlev fits in isize and total == nlev * ncol is bounded by caller's valid array allocation"
)]
unsafe fn pack_strided_impl<S: Copy + Sync, D: Copy + Send + Sync, F: Fn(S) -> D + Copy + Sync>(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
    cast: F,
    same_type: bool,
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
    let has_bcast = (nlev > 1 && v_stride == 0)
        || spatial_shape
            .iter()
            .zip(spatial_strides.iter())
            .any(|(&s, &st)| s > 1 && st == 0);
    if has_bcast {
        let mut out_dims = Vec::with_capacity(shape.len());
        let mut out_strides = Vec::with_capacity(strides.len());
        match layout {
            ColumnLayout::LevCol => {
                out_dims.push(nlev);
                out_strides.push(v_stride);
                out_dims.extend_from_slice(&spatial_shape);
                out_strides.extend_from_slice(&spatial_strides);
            }
            ColumnLayout::ColLev => {
                out_dims.extend_from_slice(&spatial_shape);
                out_strides.extend_from_slice(&spatial_strides);
                out_dims.push(nlev);
                out_strides.push(v_stride);
            }
        }
        // SAFETY: Caller guarantees `src_p` is valid for all offsets reachable by `shape` and `strides`, which equals all offsets in `out_dims`/`out_strides`.
        unsafe {
            pack_strided_broadcast(src_p, &out_dims, &out_strides, &mut dst, cast, same_type);
        }
        // SAFETY: `pack_strided_broadcast` initialized all `0..total` elements of `dst`.
        return unsafe { assume_init_vec(dst) };
    }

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

/// Pack arbitrary strided (or unaligned) N-D array into `LevCol` `(nlev, ncol)` or `ColLev` `(ncol, nlev)`
/// for identical source and destination element types.
///
/// # Safety
/// `src_p` must be valid for all offsets reachable by `shape` and `strides`.
pub unsafe fn pack_strided_copy<T: Copy + Send + Sync>(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
) -> Vec<T> {
    // SAFETY: Caller guarantees `src_p` is valid for all offsets reachable by `shape` and `strides`.
    unsafe { pack_strided_impl(src_p, shape, strides, v_axis, layout, identity, true) }
}

/// Pack arbitrary strided (or unaligned) N-D array into `LevCol` `(nlev, ncol)` or `ColLev` `(ncol, nlev)`.
///
/// # Safety
/// `src_p` must be valid for all offsets reachable by `shape` and `strides`.
pub unsafe fn pack_strided<S: Copy + Sync, D: Copy + Send + Sync, F: Fn(S) -> D + Copy + Sync>(
    src_p: SyncConstBytePtr,
    shape: &[usize],
    strides: &[isize],
    v_axis: usize,
    layout: ColumnLayout,
    cast: F,
) -> Vec<D> {
    // SAFETY: Caller guarantees `src_p` is valid for all offsets reachable by `shape` and `strides`.
    unsafe { pack_strided_impl(src_p, shape, strides, v_axis, layout, cast, false) }
}

/// Unpack C-contiguous 2D array into `(*spatial_before, nlev, *spatial_after)`.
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

    match layout {
        ColumnLayout::LevCol => {
            if n_inner == 1 {
                transpose_2d_batched(src, &mut dst, 1, nlev, ncol, identity);
            } else if n_outer == 1 || nlev == 1 {
                copy_bytes_parallel(src, &mut dst);
            } else {
                let dst_p = SyncUninitPtr(dst.as_mut_ptr());
                let src_p = SyncConstBytePtr(src.as_ptr().cast::<u8>());
                for_each_levcol_slab_chunk(n_outer, nlev, n_inner, total, |d_off, s_off, len| {
                    // SAFETY: `s_off..s_off + len` and `d_off..d_off + len` are disjoint in-bounds ranges.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_p.cast::<T>().add(s_off),
                            dst_p.add(d_off).cast::<T>(),
                            len,
                        );
                    }
                });
            }
        }
        ColumnLayout::ColLev => {
            if n_inner == 1 || nlev == 1 {
                copy_bytes_parallel(src, &mut dst);
            } else {
                transpose_2d_batched(src, &mut dst, n_outer, n_inner, nlev, identity);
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
            par_for_each_range(total_bytes, STITCH_CHUNK_BYTES, true, |off, end| {
                let len = end - off;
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
        par_for_each_range(outer_count, 1, use_par, |s, e| {
            for o in s..e {
                run_row(o);
            }
        });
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
        for &(n_outer, nlev, n_inner) in &[
            (1, 3, 4),
            (2, 3, 4),
            (2, 1, 5),
            (2, 5, 1),
            (2, 37, 520), // >= PAR_WORK_THRESHOLD with rows < cols on pack, rows > cols on unpack
            (4, 16, 1024), // LevCol inner chunk splitting across pairs < 4 * threads
            (32, 23, 29), // many outer slabs >= PAR_WORK_THRESHOLD
        ] {
            let src: Vec<u32> = (0..(n_outer * nlev * n_inner) as u32).collect();
            for layout in [ColumnLayout::LevCol, ColumnLayout::ColLev] {
                let packed = pack_c_contiguous(&src, n_outer, nlev, n_inner, layout, |x| x);
                for o in 0..n_outer {
                    for k in 0..nlev {
                        for i in 0..n_inner {
                            let expected = src[(o * nlev + k) * n_inner + i];
                            let got = match layout {
                                ColumnLayout::LevCol => packed[(k * n_outer + o) * n_inner + i],
                                ColumnLayout::ColLev => packed[(o * n_inner + i) * nlev + k],
                            };
                            assert_eq!(got, expected);
                        }
                    }
                }
                let unpacked = unpack_c_contiguous(&packed, n_outer, nlev, n_inner, layout);
                assert_eq!(unpacked, src);
            }
            // Mixed-precision f32 -> f64 cast verification
            let src_f32: Vec<f32> = src.iter().map(|&v| v as f32 * 0.25).collect();
            for layout in [ColumnLayout::LevCol, ColumnLayout::ColLev] {
                let packed_f64 =
                    pack_c_contiguous(&src_f32, n_outer, nlev, n_inner, layout, |x| f64::from(x));
                let unpacked_f64 = unpack_c_contiguous(&packed_f64, n_outer, nlev, n_inner, layout);
                let expected_f64: Vec<f64> = src_f32.iter().map(|&x| f64::from(x)).collect();
                assert_eq!(unpacked_f64, expected_f64);
            }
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

    #[test]
    fn pack_c_contiguous_copy_matches_generic_and_roundtrips() {
        assert!(pack_c_contiguous_copy(&[] as &[f64], 0, 3, 2, ColumnLayout::LevCol).is_empty());
        for &(n_outer, nlev, n_inner) in &[
            (1, 3, 4),
            (2, 3, 4),
            (2, 1, 5),
            (2, 5, 1),
            (4, 16, 1024),
            (8, 37, 128),
        ] {
            let src: Vec<u64> = (0..(n_outer * nlev * n_inner) as u64).collect();
            for layout in [ColumnLayout::LevCol, ColumnLayout::ColLev] {
                let fast = pack_c_contiguous_copy(&src, n_outer, nlev, n_inner, layout);
                let generic = pack_c_contiguous(&src, n_outer, nlev, n_inner, layout, |x| x);
                assert_eq!(fast, generic);
                let rt = unpack_c_contiguous(&fast, n_outer, nlev, n_inner, layout);
                assert_eq!(rt, src);
            }
        }
    }

    #[test]
    fn pack_strided_broadcast_views_and_casts_exact_parity() {
        fn reference_pack<S: Copy, D: Copy>(
            src_p: SyncConstBytePtr,
            shape: &[usize],
            strides: &[isize],
            v_axis: usize,
            layout: ColumnLayout,
            cast: impl Fn(S) -> D,
        ) -> Vec<D> {
            let nlev = shape[v_axis];
            let sp_shape: Vec<usize> = shape
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != v_axis)
                .map(|(_, &s)| s)
                .collect();
            let sp_strides: Vec<isize> = strides
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != v_axis)
                .map(|(_, &st)| st)
                .collect();
            let ncol: usize = sp_shape.iter().product();
            let v_st = strides[v_axis];
            let mut out = Vec::with_capacity(nlev * ncol);
            match layout {
                ColumnLayout::LevCol => {
                    for k in 0..nlev {
                        for c in 0..ncol {
                            let off = spatial_byte_offset(c, &sp_shape, &sp_strides)
                                + (k as isize) * v_st;
                            // SAFETY: Test buffer covers all offsets for `shape`/`strides`.
                            let v = unsafe { src_p.offset(off).cast::<S>().read_unaligned() };
                            out.push(cast(v));
                        }
                    }
                }
                ColumnLayout::ColLev => {
                    for c in 0..ncol {
                        let c_off = spatial_byte_offset(c, &sp_shape, &sp_strides);
                        for k in 0..nlev {
                            let off = c_off + (k as isize) * v_st;
                            // SAFETY: Test buffer covers all offsets for `shape`/`strides`.
                            let v = unsafe { src_p.offset(off).cast::<S>().read_unaligned() };
                            out.push(cast(v));
                        }
                    }
                }
            }
            out
        }

        let elem = std::mem::size_of::<f32>() as isize;
        let base: Vec<f32> = (0..4096)
            .map(|i| match i {
                3 => f32::NAN,
                7 => f32::INFINITY,
                11 => f32::NEG_INFINITY,
                13 => -0.0_f32,
                _ => (i as f32) * 0.125 - 10.0,
            })
            .collect();
        let base_p = SyncConstBytePtr(base.as_ptr().cast::<u8>());

        // Cases covering leading, middle, trailing, interleaved, vertical-axis, scalar, and large parallel broadcasts.
        let cases: &[(&[usize], &[isize], usize)] = &[
            // Leading broadcast above PAR_WORK_THRESHOLD
            (&[6, 32, 128], &[0, 128 * elem, elem], 2),
            // Middle broadcast (nlat, nlon_bcast, nlev)
            (&[16, 64, 32], &[32 * elem, 0, elem], 2),
            // Trailing broadcast (nlev, nlat, nlon_bcast)
            (&[32, 16, 64], &[16 * elem, elem, 0], 0),
            // Interleaved leading + middle + trailing broadcast
            (&[4, 8, 5, 12, 3], &[0, 12 * elem, 0, elem, 0], 1),
            // Vertical-axis broadcast (v_stride == 0)
            (&[16, 32, 48], &[48 * elem, 0, elem], 1),
            // Scalar broadcast (all strides 0)
            (&[8, 64, 64], &[0, 0, 0], 1),
            // Transposed core + leading broadcast
            (&[4, 32, 16], &[0, elem, 32 * elem], 1),
        ];

        for &(shape, strides, v_axis) in cases {
            for layout in [ColumnLayout::LevCol, ColumnLayout::ColLev] {
                // SAFETY: `base` has 4096 f32 elements, sufficient for all test case strides.
                let got_copy =
                    unsafe { pack_strided_copy::<f32>(base_p, shape, strides, v_axis, layout) };
                let ref_copy =
                    reference_pack::<f32, f32>(base_p, shape, strides, v_axis, layout, |x| x);
                assert_eq!(got_copy.len(), ref_copy.len());
                for (a, b) in got_copy.iter().zip(ref_copy.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                // SAFETY: `base` has 4096 f32 elements, sufficient for all test case strides.
                let got_f64 = unsafe {
                    pack_strided::<f32, f64, _>(base_p, shape, strides, v_axis, layout, f64::from)
                };
                let ref_f64 =
                    reference_pack::<f32, f64>(base_p, shape, strides, v_axis, layout, f64::from);
                assert_eq!(got_f64.len(), ref_f64.len());
                for (a, b) in got_f64.iter().zip(ref_f64.iter()) {
                    if a.is_nan() {
                        assert!(b.is_nan());
                    } else {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }

        // Negative stride + broadcast view
        // SAFETY: Start pointer at last element of a 16-element slice; negative stride steps backward in bounds.
        let neg_start = SyncConstBytePtr(unsafe { base.as_ptr().add(15).cast::<u8>() });
        let neg_shape = [4, 16, 8];
        let neg_strides = [0, -elem, 0];
        for layout in [ColumnLayout::LevCol, ColumnLayout::ColLev] {
            // SAFETY: Offsets span `0..=15` backward from `neg_start`.
            let got = unsafe {
                pack_strided::<f32, f64, _>(
                    neg_start,
                    &neg_shape,
                    &neg_strides,
                    1,
                    layout,
                    f64::from,
                )
            };
            let expected = reference_pack::<f32, f64>(
                neg_start,
                &neg_shape,
                &neg_strides,
                1,
                layout,
                f64::from,
            );
            for (a, b) in got.iter().zip(expected.iter()) {
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        // Unaligned pointer + broadcast view (1-byte offset)
        let mut raw = vec![0u8; 1 + 32 * std::mem::size_of::<f32>()];
        for (i, &v) in base[..32].iter().enumerate() {
            let off = 1 + i * std::mem::size_of::<f32>();
            raw[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        // SAFETY: `raw` has 1 + 128 bytes; offset 1 holds 32 unaligned f32 values.
        let unaligned_p = SyncConstBytePtr(unsafe { raw.as_ptr().add(1) });
        let u_shape = [3, 4, 8];
        let u_strides = [0, 8 * elem, elem];
        // SAFETY: Unaligned reads span 32 f32 values starting at `unaligned_p`.
        let got_u = unsafe {
            pack_strided_copy::<f32>(unaligned_p, &u_shape, &u_strides, 2, ColumnLayout::ColLev)
        };
        let ref_u = reference_pack::<f32, f32>(
            unaligned_p,
            &u_shape,
            &u_strides,
            2,
            ColumnLayout::ColLev,
            |x| x,
        );
        for (a, b) in got_u.iter().zip(ref_u.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

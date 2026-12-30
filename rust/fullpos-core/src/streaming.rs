//! Shared generic streaming, tiling, and parallel-dispatch primitives for FULLPOS crates.

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]

use rayon::prelude::*;

use crate::constants::RHYDR0;
use crate::fast_math::fast_ln_f64;
use crate::{FullposError, Result, PAR_WORK_THRESHOLD};

/// Maximum columns per Rayon tile (cache-resident, strictly `<= 4096`).
pub const STREAM_TILE_COLS: usize = 256;

/// Return `true` when `work_items` exceeds [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    if work_items < PAR_WORK_THRESHOLD || crate::thread_pool::current_scoped_threads() == Some(1) {
        return false;
    }
    crate::thread_pool::active_rayon_threads() > 1
}

/// Call-scoped scratch pool for reusing per-worker scratch buffers across Rayon splits.
///
/// Rayon's `for_each_init` / `try_for_each_init` invokes its initializer once per work-stealing
/// split rather than strictly once per worker thread. Pairing `for_each_init` / `try_for_each_init`
/// with a stack-local [`ScratchPool`] bounds total scratch allocations to `O(num_threads)` while
/// dropping all buffers immediately when the kernel call returns (zero global or thread-local
/// heap retention).
pub struct ScratchPool<S> {
    slots: std::sync::Mutex<Vec<S>>,
}

/// RAII guard borrowing a scratch buffer from a [`ScratchPool`] and returning it on drop.
pub struct ScratchGuard<'a, S> {
    pool: &'a ScratchPool<S>,
    value: std::mem::ManuallyDrop<S>,
}

impl<S> ScratchPool<S> {
    /// Create an empty call-scoped pool pre-sized for the active Rayon worker count.
    #[inline]
    pub fn for_active_threads() -> Self {
        Self::with_capacity(crate::thread_pool::active_rayon_threads().max(1))
    }

    /// Create an empty call-scoped pool pre-sized for `capacity` worker slots.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: std::sync::Mutex::new(Vec::with_capacity(capacity)),
        }
    }

    /// Borrow a pooled scratch buffer, or construct a fresh one via `init` if none is available.
    #[inline]
    pub fn checkout<F: FnOnce() -> S>(&self, init: F) -> ScratchGuard<'_, S> {
        let existing = match self.slots.lock() {
            Ok(mut guard) => guard.pop(),
            Err(_) => None,
        };
        ScratchGuard {
            pool: self,
            value: std::mem::ManuallyDrop::new(existing.unwrap_or_else(init)),
        }
    }
}

impl<S> std::ops::Deref for ScratchGuard<'_, S> {
    type Target = S;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<S> std::ops::DerefMut for ScratchGuard<'_, S> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl<S> Drop for ScratchGuard<'_, S> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self.value` is initialized in `ScratchPool::checkout` and only taken here once in `Drop`.
        let val = unsafe { std::mem::ManuallyDrop::take(&mut self.value) };
        if let Ok(mut guard) = self.pool.slots.lock() {
            guard.push(val);
        }
    }
}

/// Raw-pointer handle to a mutable slice `&'a mut [T]` that allows parallel workers
/// operating on strictly disjoint index ranges `[start, end)` to borrow `&mut [T]`.
///
/// When paired with [`par_for_each_range_dyn`] or [`try_par_for_each_range_dyn`],
/// the dispatcher guarantees strictly disjoint `[start, end)` intervals.
pub struct DisjointMutSlice<'a, T> {
    ptr: *mut T,
    len: usize,
    _marker: core::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: `DisjointMutSlice` is only used to hand out non-overlapping mutable sub-slices
// across threads when `T: Send`; callers uphold disjointness via `unsafe fn range_mut`.
unsafe impl<T: Send> Send for DisjointMutSlice<'_, T> {}
// SAFETY: Concurrent shared access to `DisjointMutSlice` is safe because obtaining `&mut [T]`
// requires `unsafe` and strictly disjoint `[start, end)` intervals across threads.
unsafe impl<T: Send> Sync for DisjointMutSlice<'_, T> {}

impl<'a, T> DisjointMutSlice<'a, T> {
    /// Wrap a mutable slice for disjoint range-indexed access.
    #[inline]
    pub fn new(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _marker: core::marker::PhantomData,
        }
    }

    /// Total number of elements in the backing slice.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if the backing slice is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow `&mut [T]` for `[start, end)`.
    ///
    /// # Safety
    /// The caller must guarantee `start <= end <= self.len()` and that no two concurrent
    /// calls borrow overlapping ranges of the same [`DisjointMutSlice`].
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn range_mut(&self, start: usize, end: usize) -> &mut [T] {
        debug_assert!(start <= end && end <= self.len);
        let count = end.saturating_sub(start);
        // SAFETY: Caller guarantees `start <= end <= self.len` and exclusive access to `[start, end)`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(start), count) }
    }
}

/// Execute `f(tile_start, tile_end)` across `0..total` in chunks of `tile_size`,
/// dispatching via a single non-generic Rayon range bridge when `parallel` is `true`
/// and sequentially otherwise.
///
/// Using a `#[inline(never)]` dynamic dispatch boundary ensures only one Rayon
/// `bridge_producer_consumer` instantiation exists for infallible range loops
/// while keeping inner per-tile loops monomorphized and auto-vectorized.
#[inline(never)]
pub fn par_for_each_range_dyn(
    total: usize,
    tile_size: usize,
    parallel: bool,
    f: &(dyn Fn(usize, usize) + Sync),
) {
    if total == 0 {
        return;
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        (0..n_tiles).into_par_iter().for_each(|tile_idx| {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end);
        });
    } else {
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end);
        }
    }
}

/// Fallible variant of [`par_for_each_range_dyn`]: aborts on the first `Err` returned by `f`.
#[inline(never)]
pub fn try_par_for_each_range_dyn(
    total: usize,
    tile_size: usize,
    parallel: bool,
    f: &(dyn Fn(usize, usize) -> Result<()> + Sync),
) -> Result<()> {
    if total == 0 {
        return Ok(());
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        (0..n_tiles).into_par_iter().try_for_each(|tile_idx| {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end)
        })
    } else {
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end)?;
        }
        Ok(())
    }
}

/// Execute `f(start, end)` across `0..total` in tiles of `tile_size`, routing parallel
/// execution through [`par_for_each_range_dyn`].
#[inline]
pub fn par_for_each_range<F: Fn(usize, usize) + Sync>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    f: F,
) {
    par_for_each_range_dyn(total, tile_size, parallel, &f);
}

/// Fallible variant of [`par_for_each_range`], routing parallel execution through
/// [`try_par_for_each_range_dyn`].
#[inline]
pub fn try_par_for_each_range<F: Fn(usize, usize) -> Result<()> + Sync>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    f: F,
) -> Result<()> {
    try_par_for_each_range_dyn(total, tile_size, parallel, &f)
}

/// Execute `f(start, end, &mut scratch)` across `0..total` in tiles of `tile_size`,
/// reusing per-worker scratch buffers via [`ScratchPool::for_active_threads`] when parallel
/// and a single local buffer when sequential.
#[inline]
pub fn par_for_each_range_with_scratch<S, I, F>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    init: I,
    f: F,
) where
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, usize, &mut S) + Sync,
{
    if total == 0 {
        return;
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let pool = ScratchPool::for_active_threads();
        par_for_each_range_dyn(total, step, true, &|start, end| {
            let mut scratch = pool.checkout(&init);
            f(start, end, &mut scratch);
        });
    } else {
        let mut scratch = init();
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end, &mut scratch);
        }
    }
}

/// Fallible variant of [`par_for_each_range_with_scratch`].
#[inline]
pub fn try_par_for_each_range_with_scratch<S, I, F>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    init: I,
    f: F,
) -> Result<()>
where
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, usize, &mut S) -> Result<()> + Sync,
{
    if total == 0 {
        return Ok(());
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let pool = ScratchPool::for_active_threads();
        try_par_for_each_range_dyn(total, step, true, &|start, end| {
            let mut scratch = pool.checkout(&init);
            f(start, end, &mut scratch)
        })
    } else {
        let mut scratch = init();
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end, &mut scratch)?;
        }
        Ok(())
    }
}

/// Apply `f(chunk_start, chunk)` across disjoint chunks of `slice` of size `chunk_size`,
/// routing parallel execution through [`par_for_each_range_dyn`].
#[inline]
pub fn par_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    slice: &mut [T],
    chunk_size: usize,
    parallel: bool,
    f: F,
) {
    let total = slice.len();
    if total == 0 {
        return;
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let buf = DisjointMutSlice::new(slice);
        par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let chunk = unsafe { buf.range_mut(start, end) };
            f(start, chunk);
        });
    } else {
        for (tile_idx, chunk) in slice.chunks_mut(step).enumerate() {
            f(tile_idx.saturating_mul(step), chunk);
        }
    }
}

/// Fallible variant of [`par_chunks_mut`].
#[inline]
pub fn try_par_chunks_mut<T: Send, F: Fn(usize, &mut [T]) -> Result<()> + Sync>(
    slice: &mut [T],
    chunk_size: usize,
    parallel: bool,
    f: F,
) -> Result<()> {
    let total = slice.len();
    if total == 0 {
        return Ok(());
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let buf = DisjointMutSlice::new(slice);
        try_par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let chunk = unsafe { buf.range_mut(start, end) };
            f(start, chunk)
        })
    } else {
        for (tile_idx, chunk) in slice.chunks_mut(step).enumerate() {
            f(tile_idx.saturating_mul(step), chunk)?;
        }
        Ok(())
    }
}

/// Apply `f(chunk_start, c0, c1)` across paired disjoint chunks of `s0` and `s1`.
#[inline]
pub fn par_chunks_mut_2<T0: Send, T1: Send, F: Fn(usize, &mut [T0], &mut [T1]) + Sync>(
    s0: &mut [T0],
    s1: &mut [T1],
    chunk_size: usize,
    parallel: bool,
    f: F,
) {
    let total = s0.len().min(s1.len());
    if total == 0 {
        return;
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let b0 = DisjointMutSlice::new(&mut s0[..total]);
        let b1 = DisjointMutSlice::new(&mut s1[..total]);
        par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c0 = unsafe { b0.range_mut(start, end) };
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c1 = unsafe { b1.range_mut(start, end) };
            f(start, c0, c1);
        });
    } else {
        for (tile_idx, (c0, c1)) in s0[..total]
            .chunks_mut(step)
            .zip(s1[..total].chunks_mut(step))
            .enumerate()
        {
            f(tile_idx.saturating_mul(step), c0, c1);
        }
    }
}

/// Fallible variant of [`par_chunks_mut_2`].
#[inline]
pub fn try_par_chunks_mut_2<
    T0: Send,
    T1: Send,
    F: Fn(usize, &mut [T0], &mut [T1]) -> Result<()> + Sync,
>(
    s0: &mut [T0],
    s1: &mut [T1],
    chunk_size: usize,
    parallel: bool,
    f: F,
) -> Result<()> {
    let total = s0.len().min(s1.len());
    if total == 0 {
        return Ok(());
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let b0 = DisjointMutSlice::new(&mut s0[..total]);
        let b1 = DisjointMutSlice::new(&mut s1[..total]);
        try_par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c0 = unsafe { b0.range_mut(start, end) };
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c1 = unsafe { b1.range_mut(start, end) };
            f(start, c0, c1)
        })
    } else {
        for (tile_idx, (c0, c1)) in s0[..total]
            .chunks_mut(step)
            .zip(s1[..total].chunks_mut(step))
            .enumerate()
        {
            f(tile_idx.saturating_mul(step), c0, c1)?;
        }
        Ok(())
    }
}

/// Apply `f(chunk_start, c0, c1, c2)` across three paired disjoint slices.
#[inline]
pub fn par_chunks_mut_3<
    T0: Send,
    T1: Send,
    T2: Send,
    F: Fn(usize, &mut [T0], &mut [T1], &mut [T2]) + Sync,
>(
    s0: &mut [T0],
    s1: &mut [T1],
    s2: &mut [T2],
    chunk_size: usize,
    parallel: bool,
    f: F,
) {
    let total = s0.len().min(s1.len()).min(s2.len());
    if total == 0 {
        return;
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let b0 = DisjointMutSlice::new(&mut s0[..total]);
        let b1 = DisjointMutSlice::new(&mut s1[..total]);
        let b2 = DisjointMutSlice::new(&mut s2[..total]);
        par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c0 = unsafe { b0.range_mut(start, end) };
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c1 = unsafe { b1.range_mut(start, end) };
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c2 = unsafe { b2.range_mut(start, end) };
            f(start, c0, c1, c2);
        });
    } else {
        for (tile_idx, ((c0, c1), c2)) in s0[..total]
            .chunks_mut(step)
            .zip(s1[..total].chunks_mut(step))
            .zip(s2[..total].chunks_mut(step))
            .enumerate()
        {
            f(tile_idx.saturating_mul(step), c0, c1, c2);
        }
    }
}

/// Fallible variant of [`par_chunks_mut_3`].
#[inline]
pub fn try_par_chunks_mut_3<
    T0: Send,
    T1: Send,
    T2: Send,
    F: Fn(usize, &mut [T0], &mut [T1], &mut [T2]) -> Result<()> + Sync,
>(
    s0: &mut [T0],
    s1: &mut [T1],
    s2: &mut [T2],
    chunk_size: usize,
    parallel: bool,
    f: F,
) -> Result<()> {
    let total = s0.len().min(s1.len()).min(s2.len());
    if total == 0 {
        return Ok(());
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let b0 = DisjointMutSlice::new(&mut s0[..total]);
        let b1 = DisjointMutSlice::new(&mut s1[..total]);
        let b2 = DisjointMutSlice::new(&mut s2[..total]);
        try_par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c0 = unsafe { b0.range_mut(start, end) };
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c1 = unsafe { b1.range_mut(start, end) };
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let c2 = unsafe { b2.range_mut(start, end) };
            f(start, c0, c1, c2)
        })
    } else {
        for (tile_idx, ((c0, c1), c2)) in s0[..total]
            .chunks_mut(step)
            .zip(s1[..total].chunks_mut(step))
            .zip(s2[..total].chunks_mut(step))
            .enumerate()
        {
            f(tile_idx.saturating_mul(step), c0, c1, c2)?;
        }
        Ok(())
    }
}

/// Apply `f(chunk_start, chunk, &mut scratch)` across disjoint chunks of `slice`,
/// reusing per-worker scratch buffers via [`ScratchPool::for_active_threads`].
#[inline]
pub fn par_chunks_mut_with_scratch<T, S, I, F>(
    slice: &mut [T],
    chunk_size: usize,
    parallel: bool,
    init: I,
    f: F,
) where
    T: Send,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, &mut [T], &mut S) + Sync,
{
    let total = slice.len();
    if total == 0 {
        return;
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let buf = DisjointMutSlice::new(slice);
        let pool = ScratchPool::for_active_threads();
        par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let chunk = unsafe { buf.range_mut(start, end) };
            let mut scratch = pool.checkout(&init);
            f(start, chunk, &mut scratch);
        });
    } else {
        let mut scratch = init();
        for (tile_idx, chunk) in slice.chunks_mut(step).enumerate() {
            f(tile_idx.saturating_mul(step), chunk, &mut scratch);
        }
    }
}

/// Fallible variant of [`par_chunks_mut_with_scratch`].
#[inline]
pub fn try_par_chunks_mut_with_scratch<T, S, I, F>(
    slice: &mut [T],
    chunk_size: usize,
    parallel: bool,
    init: I,
    f: F,
) -> Result<()>
where
    T: Send,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, &mut [T], &mut S) -> Result<()> + Sync,
{
    let total = slice.len();
    if total == 0 {
        return Ok(());
    }
    let step = chunk_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let buf = DisjointMutSlice::new(slice);
        let pool = ScratchPool::for_active_threads();
        try_par_for_each_range_dyn(total, step, true, &|start, end| {
            // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
            let chunk = unsafe { buf.range_mut(start, end) };
            let mut scratch = pool.checkout(&init);
            f(start, chunk, &mut scratch)
        })
    } else {
        let mut scratch = init();
        for (tile_idx, chunk) in slice.chunks_mut(step).enumerate() {
            f(tile_idx.saturating_mul(step), chunk, &mut scratch)?;
        }
        Ok(())
    }
}

/// Return `true` iff `pred(start, end)` returns `true` for every tile covering `0..total`,
/// short-circuiting across threads via an atomic flag when `parallel` is `true`.
#[inline]
pub fn par_all_range<F: Fn(usize, usize) -> bool + Sync>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    pred: F,
) -> bool {
    if total == 0 {
        return true;
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    if parallel && n_tiles > 1 {
        let ok = core::sync::atomic::AtomicBool::new(true);
        par_for_each_range_dyn(total, step, true, &|start, end| {
            if !ok.load(core::sync::atomic::Ordering::Relaxed) {
                return;
            }
            if !pred(start, end) {
                ok.store(false, core::sync::atomic::Ordering::Relaxed);
            }
        });
        ok.load(core::sync::atomic::Ordering::Relaxed)
    } else {
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            if !pred(start, end) {
                return false;
            }
        }
        true
    }
}

/// Return `true` iff `pred(start, end)` returns `true` for at least one tile covering `0..total`.
#[inline]
pub fn par_any_range<F: Fn(usize, usize) -> bool + Sync>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    pred: F,
) -> bool {
    !par_all_range(total, tile_size, parallel, |s, e| !pred(s, e))
}

/// Map `0..total` via `f(idx)` into a `Vec<R>` in chunks of `tile_size`, routing parallel
/// execution through [`par_for_each_range_dyn`].
#[inline]
pub fn par_map_collect<R: Send, F: Fn(usize) -> R + Sync>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    f: F,
) -> Vec<R> {
    if total == 0 {
        return Vec::new();
    }
    let step = tile_size.max(1);
    if parallel && total.div_ceil(step) > 1 {
        let mut slots: Vec<Option<R>> = (0..total).map(|_| None).collect();
        par_chunks_mut(&mut slots, step, true, |start, chunk| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = Some(f(start.saturating_add(offset)));
            }
        });
        slots.into_iter().flatten().collect()
    } else {
        (0..total).map(f).collect()
    }
}

/// Fallible variant of [`par_map_collect`].
#[inline]
pub fn try_par_map_collect<R: Send, F: Fn(usize) -> Result<R> + Sync>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    f: F,
) -> Result<Vec<R>> {
    if total == 0 {
        return Ok(Vec::new());
    }
    let step = tile_size.max(1);
    if parallel && total.div_ceil(step) > 1 {
        let mut slots: Vec<Option<R>> = (0..total).map(|_| None).collect();
        try_par_chunks_mut(&mut slots, step, true, |start, chunk| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = Some(f(start.saturating_add(offset))?);
            }
            Ok(())
        })?;
        Ok(slots.into_iter().flatten().collect())
    } else {
        (0..total).map(f).collect()
    }
}

/// Map `0..total` via `f(idx, &mut scratch)` into a `Vec<R>` using [`ScratchPool::for_active_threads`]
/// when parallel and a single local buffer when sequential.
#[inline]
pub fn par_map_collect_with_scratch<R, S, I, F>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    init: I,
    f: F,
) -> Vec<R>
where
    R: Send,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, &mut S) -> R + Sync,
{
    if total == 0 {
        return Vec::new();
    }
    let step = tile_size.max(1);
    if parallel && total.div_ceil(step) > 1 {
        let mut slots: Vec<Option<R>> = (0..total).map(|_| None).collect();
        par_chunks_mut_with_scratch(&mut slots, step, true, init, |start, chunk, scratch| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = Some(f(start.saturating_add(offset), scratch));
            }
        });
        slots.into_iter().flatten().collect()
    } else {
        let mut scratch = init();
        (0..total).map(|i| f(i, &mut scratch)).collect()
    }
}

/// Fallible variant of [`par_map_collect_with_scratch`].
#[inline]
pub fn try_par_map_collect_with_scratch<R, S, I, F>(
    total: usize,
    tile_size: usize,
    parallel: bool,
    init: I,
    f: F,
) -> Result<Vec<R>>
where
    R: Send,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, &mut S) -> Result<R> + Sync,
{
    if total == 0 {
        return Ok(Vec::new());
    }
    let step = tile_size.max(1);
    if parallel && total.div_ceil(step) > 1 {
        let mut slots: Vec<Option<R>> = (0..total).map(|_| None).collect();
        try_par_chunks_mut_with_scratch(&mut slots, step, true, init, |start, chunk, scratch| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = Some(f(start.saturating_add(offset), scratch)?);
            }
            Ok(())
        })?;
        Ok(slots.into_iter().flatten().collect())
    } else {
        let mut scratch = init();
        (0..total).map(|i| f(i, &mut scratch)).collect()
    }
}

/// Consume `tiles` and apply `f(tile)` to each element, routing parallel dispatch through
/// [`par_for_each_range_dyn`] so callers do not monomorphize Rayon iterators.
#[inline]
pub fn par_for_each_vec<T: Send, F: Fn(T) + Sync>(tiles: Vec<T>, parallel: bool, f: F) {
    let n = tiles.len();
    if n == 0 {
        return;
    }
    if parallel && n > 1 {
        let mut slots: Vec<Option<T>> = tiles.into_iter().map(Some).collect();
        par_chunks_mut(&mut slots, 1, true, |_, chunk| {
            if let Some(slot) = chunk.first_mut() {
                if let Some(tile) = slot.take() {
                    f(tile);
                }
            }
        });
    } else {
        for tile in tiles {
            f(tile);
        }
    }
}

/// Fallible variant of [`par_for_each_vec`].
#[inline]
pub fn try_par_for_each_vec<T: Send, F: Fn(T) -> Result<()> + Sync>(
    tiles: Vec<T>,
    parallel: bool,
    f: F,
) -> Result<()> {
    let n = tiles.len();
    if n == 0 {
        return Ok(());
    }
    if parallel && n > 1 {
        let mut slots: Vec<Option<T>> = tiles.into_iter().map(Some).collect();
        try_par_chunks_mut(&mut slots, 1, true, |_, chunk| {
            if let Some(slot) = chunk.first_mut() {
                if let Some(tile) = slot.take() {
                    f(tile)?;
                }
            }
            Ok(())
        })
    } else {
        for tile in tiles {
            f(tile)?;
        }
        Ok(())
    }
}

/// Consume `tiles` and apply `f(tile, &mut scratch)` with [`ScratchPool::for_active_threads`]
/// scratch reuse when parallel and a single local buffer when sequential.
#[inline]
pub fn par_for_each_vec_with_scratch<T, S, I, F>(tiles: Vec<T>, parallel: bool, init: I, f: F)
where
    T: Send,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(T, &mut S) + Sync,
{
    let n = tiles.len();
    if n == 0 {
        return;
    }
    if parallel && n > 1 {
        let mut slots: Vec<Option<T>> = tiles.into_iter().map(Some).collect();
        par_chunks_mut_with_scratch(&mut slots, 1, true, init, |_, chunk, scratch| {
            if let Some(slot) = chunk.first_mut() {
                if let Some(tile) = slot.take() {
                    f(tile, scratch);
                }
            }
        });
    } else {
        let mut scratch = init();
        for tile in tiles {
            f(tile, &mut scratch);
        }
    }
}

/// Fallible variant of [`par_for_each_vec_with_scratch`].
#[inline]
pub fn try_par_for_each_vec_with_scratch<T, S, I, F>(
    tiles: Vec<T>,
    parallel: bool,
    init: I,
    f: F,
) -> Result<()>
where
    T: Send,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(T, &mut S) -> Result<()> + Sync,
{
    let n = tiles.len();
    if n == 0 {
        return Ok(());
    }
    if parallel && n > 1 {
        let mut slots: Vec<Option<T>> = tiles.into_iter().map(Some).collect();
        try_par_chunks_mut_with_scratch(&mut slots, 1, true, init, |_, chunk, scratch| {
            if let Some(slot) = chunk.first_mut() {
                if let Some(tile) = slot.take() {
                    f(tile, scratch)?;
                }
            }
            Ok(())
        })
    } else {
        let mut scratch = init();
        for tile in tiles {
            f(tile, &mut scratch)?;
        }
        Ok(())
    }
}

/// Apply `f(idx, &mut item)` across elements of `slice`, routing parallel dispatch through
/// [`par_for_each_range_dyn`].
#[inline]
pub fn par_for_each_mut<T: Send, F: Fn(usize, &mut T) + Sync>(
    slice: &mut [T],
    parallel: bool,
    f: F,
) {
    par_chunks_mut(slice, 1, parallel, |idx, chunk| {
        if let Some(item) = chunk.first_mut() {
            f(idx, item);
        }
    });
}

/// Non-generic adaptive column-tile dispatcher backing [`for_each_col_tile_work`].
#[inline(never)]
pub fn for_each_col_tile_work_dyn(
    ncol: usize,
    work_items: usize,
    f: &(dyn Fn(usize, usize) + Sync),
) {
    if ncol == 0 {
        return;
    }
    if should_parallelize(work_items) {
        let n_threads = crate::thread_pool::active_rayon_threads().max(1);
        let tile_cols = if ncol >= STREAM_TILE_COLS.saturating_mul(n_threads.saturating_mul(2)) {
            STREAM_TILE_COLS
        } else {
            ncol.checked_div(n_threads.saturating_mul(4))
                .unwrap_or(STREAM_TILE_COLS)
                .clamp(32, STREAM_TILE_COLS)
        };
        if ncol.div_ceil(tile_cols) > 1 {
            par_for_each_range_dyn(ncol, tile_cols, true, f);
            return;
        }
    }
    par_for_each_range_dyn(ncol, STREAM_TILE_COLS, false, f);
}

/// Fallible non-generic adaptive column-tile dispatcher backing [`try_for_each_col_tile_work`].
#[inline(never)]
pub fn try_for_each_col_tile_work_dyn(
    ncol: usize,
    work_items: usize,
    f: &(dyn Fn(usize, usize) -> Result<()> + Sync),
) -> Result<()> {
    if ncol == 0 {
        return Ok(());
    }
    if should_parallelize(work_items) {
        let n_threads = crate::thread_pool::active_rayon_threads().max(1);
        let tile_cols = if ncol >= STREAM_TILE_COLS.saturating_mul(n_threads.saturating_mul(2)) {
            STREAM_TILE_COLS
        } else {
            ncol.checked_div(n_threads.saturating_mul(4))
                .unwrap_or(STREAM_TILE_COLS)
                .clamp(32, STREAM_TILE_COLS)
        };
        if ncol.div_ceil(tile_cols) > 1 {
            return try_par_for_each_range_dyn(ncol, tile_cols, true, f);
        }
    }
    try_par_for_each_range_dyn(ncol, STREAM_TILE_COLS, false, f)
}

/// Execute `f(col_start, col_end)` across `0..ncol` in cache-resident tiles,
/// dispatching via Rayon when [`should_parallelize`] is `true` for `work_items`
/// and sequentially otherwise.
#[inline]
pub fn for_each_col_tile_work<F: Fn(usize, usize) + Sync>(ncol: usize, work_items: usize, f: F) {
    for_each_col_tile_work_dyn(ncol, work_items, &f);
}

/// Fallible variant of [`for_each_col_tile_work`].
#[inline]
pub fn try_for_each_col_tile_work<F: Fn(usize, usize) -> Result<()> + Sync>(
    ncol: usize,
    work_items: usize,
    f: F,
) -> Result<()> {
    try_for_each_col_tile_work_dyn(ncol, work_items, &f)
}

/// Execute `f(col_start, col_end)` across `0..ncol` in [`STREAM_TILE_COLS`] tiles,
/// dispatching via Rayon when [`should_parallelize`] is `true` and sequentially otherwise.
#[inline]
pub fn for_each_col_tile<F: Fn(usize, usize) + Sync>(ncol: usize, f: F) {
    for_each_col_tile_work(ncol, ncol, f);
}

/// Direction of vertical chunk ingestion across `[k_start, k_stop)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDirection {
    /// Model top (`k = 0`) toward surface / bottom (`k = nlev`).
    TopDown,
    /// Surface / bottom (`k = nlev`) toward model top (`k = 0`).
    BottomUp,
}

/// Pre-flight memory footprint breakdown for a streaming vertical accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingMemoryEstimate {
    /// Persistent `O(ncol)` accumulator state bytes.
    pub state_bytes: u64,
    /// Input chunk bytes per single vertical level across active input arrays.
    pub per_level_input_bytes: u64,
    /// Input bytes for `chunk_levels` vertical levels (`per_level_input_bytes * chunk_levels`).
    pub per_chunk_input_bytes: u64,
    /// Transient per-thread / Rayon-pool tile scratch bytes (`< 1 MiB / thread`).
    pub tile_scratch_bytes: u64,
    /// Conservative total working-set peak bytes (`state_bytes + per_chunk_input_bytes + tile_scratch_bytes`).
    pub peak_bytes: u64,
    /// Total number of horizontal columns (`ncol`).
    pub ncol: usize,
    /// Total number of vertical levels (`nlev`).
    pub nlev: usize,
    /// Vertical chunk size used for `per_chunk_input_bytes` and `peak_bytes`.
    pub chunk_levels: usize,
}

impl StreamingMemoryEstimate {
    /// Construct a validated [`StreamingMemoryEstimate`] (`chunk_levels >= 1`).
    pub fn new(
        ncol: usize,
        nlev: usize,
        chunk_levels: usize,
        state_bytes: u64,
        per_level_input_bytes: u64,
        tile_scratch_bytes: u64,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive for StreamingMemoryEstimate".to_string(),
            ));
        }
        if chunk_levels == 0 {
            return Err(FullposError::InvalidArgument(
                "chunk_levels must be >= 1 for StreamingMemoryEstimate".to_string(),
            ));
        }
        let per_chunk_input_bytes =
            per_level_input_bytes.saturating_mul(u64::try_from(chunk_levels).unwrap_or(u64::MAX));
        let peak_bytes = state_bytes
            .saturating_add(per_chunk_input_bytes)
            .saturating_add(tile_scratch_bytes);
        Ok(Self {
            state_bytes,
            per_level_input_bytes,
            per_chunk_input_bytes,
            tile_scratch_bytes,
            peak_bytes,
            ncol,
            nlev,
            chunk_levels,
        })
    }

    /// Return `(state_bytes, per_chunk_input_bytes, tile_scratch_bytes, peak_bytes)`.
    #[inline]
    pub const fn as_tuple(&self) -> (u64, u64, u64, u64) {
        (
            self.state_bytes,
            self.per_chunk_input_bytes,
            self.tile_scratch_bytes,
            self.peak_bytes,
        )
    }

    /// Return `(state_bytes, per_level_input_bytes, tile_scratch_bytes, peak_bytes)`.
    #[inline]
    pub const fn as_per_level_tuple(&self) -> (u64, u64, u64, u64) {
        (
            self.state_bytes,
            self.per_level_input_bytes,
            self.tile_scratch_bytes,
            self.peak_bytes,
        )
    }
}

/// Shared lifecycle protocol for all crate-wide cross-chunk vertical streaming accumulators.
pub trait StreamingAccumulator {
    /// Output emitted by [`Self::finalize`].
    type Output;

    /// Estimate `(state_bytes, per_chunk_input_bytes, tile_scratch_bytes, peak_bytes)` before
    /// allocating large buffers.
    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate>;

    /// Zero internal accumulator state in-place so buffers can be reused across timesteps.
    fn reset(&mut self);

    /// Finalize accumulated state into final outputs without retaining input chunks.
    fn finalize(&self) -> Result<Self::Output>;

    /// Finalize accumulated state, optionally consuming internal buffers (`consume = true`)
    /// for zero-copy ownership transfer.
    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let _ = consume;
        self.finalize()
    }
}

/// Shared post-consume lifecycle guard across all `Streaming*Accumulator` structs.
#[inline]
pub fn ensure_not_consumed(consumed: bool) -> Result<()> {
    if consumed {
        Err(FullposError::NumericalError(
            "accumulator buffers were consumed; call reset() before reuse".to_string(),
        ))
    } else {
        Ok(())
    }
}

/// Take ownership of `buf` via `std::mem::take` (`O(1)`, zero alloc, zero copy) when
/// `consume == true`, or clone it when `consume == false`.
#[inline]
pub fn take_or_clone_vec<T: Clone>(buf: &mut Vec<T>, consume: bool) -> Vec<T> {
    if consume {
        std::mem::take(buf)
    } else {
        buf.clone()
    }
}

/// Reset `buf` to `len` elements of `val` in-place when length matches, or reallocate
/// after a consuming `finalize(consume=True)`.
#[inline]
pub fn reset_vec_with<T: Clone>(buf: &mut Vec<T>, len: usize, val: T) {
    if buf.len() == len {
        buf.fill(val);
    } else {
        *buf = vec![val; len];
    }
}

/// Associative state merge across disjoint spatial or vertical shards.
pub trait MergeableAccumulator: StreamingAccumulator {
    /// Combine `other`'s accumulated state into `self`.
    fn merge(&mut self, other: &Self) -> Result<()>;
}

/// Cancellation-free `alph / eps = (1 - ln(1 + eps) / eps) / eps` for `eps <= 1e-2` (`< 0.5 ulp`).
#[inline]
pub fn eval_thin_alph_over_eps(eps: f64) -> f64 {
    0.5 - eps
        * (1.0 / 3.0
            - eps * (0.25 - eps * (0.2 - eps * (1.0 / 6.0 - eps * (1.0 / 7.0 - eps * 0.125)))))
}

/// Compute `(lnpr, alph)` for a single hydrostatic layer `(p_top < p_bot)`.
#[inline(always)]
pub fn eval_gphpre_layer_fast(
    p_top: f64,
    p_bot: f64,
    is_top_layer: bool,
    has_zero_top: bool,
    top_pressure: f64,
) -> (f64, f64) {
    if is_top_layer && has_zero_top && p_top <= top_pressure {
        let lnpr = fast_ln_f64(p_bot / top_pressure);
        (lnpr, RHYDR0)
    } else {
        let dp = p_bot - p_top;
        if dp > 0.0 && p_top > 0.0 && dp <= 1.0e-2 * p_top {
            let eps = dp / p_top;
            let lnpr = eps.ln_1p();
            let alph = eps * eval_thin_alph_over_eps(eps);
            (lnpr, alph)
        } else {
            let lnpr = fast_ln_f64(p_bot / p_top);
            let alph = 1.0 - (p_top / dp) * lnpr;
            (lnpr, alph)
        }
    }
}

/// Compute `(lnpr, alph, rtgr)` for a `NDLNPR = 0` layer with cancellation-free thin-layer stability.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_gphpre_ndlnpr0_layer_fast(
    p_top: f64,
    p_bot: f64,
    bk_top: f64,
    vdelb: f64,
    vc: f64,
    is_top_layer: bool,
    has_zero_top: bool,
    top_pressure: f64,
) -> (f64, f64, f64) {
    let dp = p_bot - p_top;
    if is_top_layer && has_zero_top && p_top <= top_pressure {
        let lnpr = fast_ln_f64(p_bot / top_pressure);
        (lnpr, RHYDR0, vdelb / dp)
    } else if dp > 0.0 && p_top > 0.0 && dp <= 1.0e-2 * p_top {
        let eps = dp / p_top;
        let lnpr = eps.ln_1p();
        let alph_over_eps = eval_thin_alph_over_eps(eps);
        let alph = eps * alph_over_eps;
        let rtgr = (bk_top * (1.0 - alph) + vdelb * alph_over_eps) / p_top;
        (lnpr, alph, rtgr)
    } else {
        let rdp = 1.0 / dp;
        let lnpr = fast_ln_f64(p_bot / p_top);
        let alph = 1.0 - p_top * rdp * lnpr;
        let rtgr = rdp * (vdelb + vc * lnpr * rdp);
        (lnpr, alph, rtgr)
    }
}

/// Fast `f64` minimum for pressure-bound geometry.
#[inline(always)]
pub fn fmin_fast(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// Fast `f64` maximum for pressure-bound geometry.
#[inline(always)]
pub fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// Overlap thickness `[eff_top, eff_bot] ∩ [p_lo, p_hi]` clamped at `0.0`.
#[inline(always)]
pub fn layer_overlap(p_lo: f64, p_hi: f64, eff_top: f64, eff_bot: f64) -> f64 {
    let a = fmax_fast(p_lo, eff_top);
    let b = fmin_fast(p_hi, eff_bot);
    fmax_fast(b - a, 0.0)
}

/// Finalize accumulated integral scalar, dividing by `rg` when `divide_by_g` is set.
#[inline(always)]
pub fn finalize_scalar(acc: f64, divide_by_g: bool, rg: f64) -> f64 {
    if divide_by_g {
        acc / rg
    } else {
        acc
    }
}

/// Stack-backed `f64` row scratch buffer with heap fallback when `len > N`.
pub struct StackScratchBuf<const N: usize> {
    stack: [f64; N],
    heap: Vec<f64>,
}

impl<const N: usize> Default for StackScratchBuf<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackScratchBuf<N> {
    #[inline]
    pub fn new() -> Self {
        Self {
            stack: [0.0; N],
            heap: Vec::new(),
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [f64] {
        if len <= N {
            &mut self.stack[..len]
        } else {
            if self.heap.len() < len {
                self.heap.resize(len, 0.0);
            }
            &mut self.heap[..len]
        }
    }
}

pub type RowBuf = StackScratchBuf<256>;
pub type Row4Buf = StackScratchBuf<1024>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn col_tile_covers_entire_range_exactly_once() {
        let n = STREAM_TILE_COLS * 3 + 17;
        let total = AtomicUsize::new(0);
        for_each_col_tile(n, |start, end| {
            assert!(start < end);
            assert!(end <= n);
            assert!(end - start <= STREAM_TILE_COLS);
            total.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), n);

        for_each_col_tile(0, |_, _| {
            panic!("zero-length range must not invoke callback")
        });
    }

    #[test]
    fn col_tile_work_covers_all_sizes_exactly_once() {
        for_each_col_tile_work(0, 0, |_, _| {
            panic!("zero-length range must not invoke callback")
        });

        for &ncol in &[1_usize, 64, 2048, 4096] {
            let visited = (0..ncol)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<AtomicUsize>>();
            let total = AtomicUsize::new(0);
            for_each_col_tile_work(ncol, ncol * 60, |start, end| {
                assert!(start < end);
                assert!(end <= ncol);
                assert!(end - start <= STREAM_TILE_COLS);
                for slot in &visited[start..end] {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
                total.fetch_add(end - start, Ordering::Relaxed);
            });
            assert_eq!(total.load(Ordering::Relaxed), ncol);
            for (idx, slot) in visited.iter().enumerate() {
                assert_eq!(
                    slot.load(Ordering::Relaxed),
                    1,
                    "column {idx} of {ncol} visited unexpected number of times"
                );
            }
        }
    }

    #[test]
    fn par_range_dispatch_handles_edge_cases_errors_and_scratch() {
        par_for_each_range(0, 16, true, |_, _| panic!("empty range"));
        try_par_for_each_range(0, 0, true, |_, _| -> Result<()> { panic!("empty range") }).unwrap();

        let mut buf = vec![0_usize; 1003];
        par_chunks_mut(&mut buf, 64, true, |start, chunk| {
            for (k, dst) in chunk.iter_mut().enumerate() {
                *dst = start + k + 1;
            }
        });
        assert!(buf.iter().enumerate().all(|(i, &v)| v == i + 1));

        let err = try_par_chunks_mut(&mut buf, 64, true, |start, chunk| {
            if start <= 500 && 500 < start + chunk.len() {
                return Err(FullposError::InvalidArgument("boom".to_string()));
            }
            Ok(())
        });
        assert!(err.is_err());

        let mut a = vec![0_usize; 515];
        let mut b = vec![0_usize; 515];
        let mut c = vec![0_usize; 515];
        par_chunks_mut_3(&mut a, &mut b, &mut c, 32, true, |start, ca, cb, cc| {
            for k in 0..ca.len() {
                ca[k] = start + k;
                cb[k] = (start + k) * 2;
                cc[k] = (start + k) * 3;
            }
        });
        for i in 0..515 {
            assert_eq!((a[i], b[i], c[i]), (i, i * 2, i * 3));
        }

        let inits = AtomicUsize::new(0);
        let mut out = vec![0_usize; 1024];
        par_chunks_mut_with_scratch(
            &mut out,
            32,
            true,
            || {
                inits.fetch_add(1, Ordering::Relaxed);
                vec![0_usize; 32]
            },
            |start, chunk, scratch| {
                for (k, dst) in chunk.iter_mut().enumerate() {
                    scratch[k] = start + k;
                    *dst = scratch[k];
                }
            },
        );
        assert!(out.iter().enumerate().all(|(i, &v)| v == i));
        assert!(inits.load(Ordering::Relaxed) >= 1);

        assert!(par_all_range(500, 32, true, |s, e| s < e && e <= 500));
        assert!(!par_all_range(500, 32, true, |s, e| !(s <= 250 && 250 < e)));
        assert!(par_any_range(500, 32, true, |s, e| s <= 250 && 250 < e));

        let mapped = par_map_collect(300, 32, true, |i| i * 3);
        assert_eq!(mapped.len(), 300);
        assert!(mapped.iter().enumerate().all(|(i, &v)| v == i * 3));
    }
}

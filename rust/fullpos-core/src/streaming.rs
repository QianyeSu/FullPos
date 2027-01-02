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

/// Choose an adaptive chunk size (~4 tiles per active Rayon worker thread) clamped to `[min_chunk, max_chunk]`.
#[inline]
pub fn balanced_chunk_size(total: usize, min_chunk: usize, max_chunk: usize) -> usize {
    let lo = min_chunk.min(max_chunk).max(1);
    let hi = min_chunk.max(max_chunk).max(1);
    let denom = crate::thread_pool::active_rayon_threads()
        .saturating_mul(4)
        .max(1);
    total.checked_div(denom).unwrap_or(hi).clamp(lo, hi)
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

/// Opaque type-erased boxed scratch allocation used by non-generic Rayon `for_each_init`
/// dispatchers so scratch is checked out and returned once per Rayon split (`O(num_threads)`)
/// instead of once per tile.
struct ErasedScratch {
    ptr: *mut (),
    drop_fn: unsafe fn(*mut ()),
}

// SAFETY: `ErasedScratch` wraps a `Box<S>` produced from a closure requiring `S: Send`,
// owns the heap allocation uniquely, and is only accessed mutably by one worker at a time.
unsafe impl Send for ErasedScratch {}

impl ErasedScratch {
    #[inline]
    fn from_boxed<S: Send>(val: S) -> Self {
        unsafe fn drop_erased<T>(ptr: *mut ()) {
            // SAFETY: `ptr` was created via `Box::into_raw(Box::new(val))` for `T` in `from_boxed::<T>`,
            // and `drop_erased` runs at most once after ownership transfers into `ErasedScratch`.
            unsafe {
                drop(Box::from_raw(ptr.cast::<T>()));
            }
        }
        let raw = Box::into_raw(Box::new(val)).cast::<()>();
        Self {
            ptr: raw,
            drop_fn: drop_erased::<S>,
        }
    }

    #[inline]
    unsafe fn as_mut<S>(&mut self) -> &mut S {
        // SAFETY: Caller guarantees `S` is the exact type passed to `from_boxed::<S>`.
        unsafe { &mut *self.ptr.cast::<S>() }
    }
}

impl Drop for ErasedScratch {
    #[inline]
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let ptr = self.ptr;
            self.ptr = core::ptr::null_mut();
            // SAFETY: `self.ptr` came from `Box::into_raw` with matching `drop_erased::<S>` and is non-null once.
            unsafe {
                (self.drop_fn)(ptr);
            }
        }
    }
}

/// Raw-pointer handle to a mutable slice `&'a mut [T]` that allows parallel workers
/// operating on strictly disjoint index ranges `[start, end)` to borrow `&mut [T]`.
///
/// When paired with [`par_for_each_range_dyn`] or [`try_par_for_each_range_dyn`],
/// the dispatcher guarantees strictly disjoint `[start, end)` intervals.
pub(crate) struct DisjointMutSlice<'a, T> {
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
    pub(crate) fn new(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _marker: core::marker::PhantomData,
        }
    }

    /// Borrow `&mut [T]` for `[start, end)`.
    ///
    /// # Safety
    /// The caller must guarantee `start <= end <= self.len()` and that no two concurrent
    /// calls borrow overlapping ranges of the same [`DisjointMutSlice`].
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn range_mut(&self, start: usize, end: usize) -> &mut [T] {
        debug_assert!(start <= end && end <= self.len);
        let count = end.saturating_sub(start);
        // SAFETY: Caller guarantees `start <= end <= self.len` and exclusive access to `[start, end)`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(start), count) }
    }

    /// Borrow `&mut T` for element `index`.
    ///
    /// # Safety
    /// The caller must guarantee `index < self.len()` and that no two concurrent calls
    /// borrow the same `index` of the same [`DisjointMutSlice`].
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn get_mut(&self, index: usize) -> &mut T {
        debug_assert!(index < self.len);
        // SAFETY: Caller guarantees `index < self.len` and exclusive access to slot `index`.
        unsafe { &mut *self.ptr.add(index) }
    }
}

/// Write-once uninitialized output buffer allowing disjoint `[start, end)` initialization
/// without pre-allocating `Option<T>` tags or zeroed values.
///
/// Uses `UnsafeCell<MaybeUninit<T>>` per slot so concurrent writes to disjoint indices
/// through `&self` satisfy Stacked/Tree Borrows aliasing rules. Tracks per-slot initialization
/// via `init_mask: Vec<AtomicU8>` when `core::mem::needs_drop::<T>()` so early `Err` returns or
/// worker panics drop initialized slots cleanly, while callers invoke `unsafe { out.into_vec() }`
/// only after every index in `0..len` has been written.
struct UninitVecGuard<T> {
    buf: Vec<core::cell::UnsafeCell<core::mem::MaybeUninit<T>>>,
    init_mask: Vec<core::sync::atomic::AtomicU8>,
}

// SAFETY: `UninitVecGuard<T>` grants exclusive per-slot write access only to strictly disjoint
// worker indices `idx` when `T: Send`, backed by `UnsafeCell<MaybeUninit<T>>`, and synchronizes
// slot visibility before `into_vec` across the Rayon fork-join barrier.
unsafe impl<T: Send> Sync for UninitVecGuard<T> {}

impl<T: Send> UninitVecGuard<T> {
    #[inline]
    fn with_len(len: usize) -> Self {
        let mut buf: Vec<core::cell::UnsafeCell<core::mem::MaybeUninit<T>>> =
            Vec::with_capacity(len);
        // SAFETY: `UnsafeCell<MaybeUninit<T>>` requires no initialization; capacity is `len`.
        unsafe {
            buf.set_len(len);
        }
        let init_mask = if core::mem::needs_drop::<T>() {
            let mut m = Vec::with_capacity(len);
            m.resize_with(len, || core::sync::atomic::AtomicU8::new(0));
            m
        } else {
            Vec::new()
        };
        Self { buf, init_mask }
    }

    #[inline]
    unsafe fn write_slot(&self, idx: usize, val: T) {
        debug_assert!(idx < self.buf.len());
        // SAFETY: Caller guarantees exclusive access to `idx < self.buf.len()`; writing via
        // `UnsafeCell::get()` preserves interior-mutability provenance under Stacked/Tree Borrows.
        unsafe {
            (*self.buf.get_unchecked(idx).get()).write(val);
        }
        if let Some(flag) = self.init_mask.get(idx) {
            flag.store(1, core::sync::atomic::Ordering::Release);
        }
    }

    /// Reinterpret the fully initialized buffer as `Vec<T>`.
    ///
    /// # Safety
    /// Every index in `0..self.buf.len()` must have been initialized exactly once via `write_slot`
    /// and all concurrent worker borrows must have finished.
    #[inline]
    unsafe fn into_vec(mut self) -> Vec<T> {
        let mut raw = core::mem::take(&mut self.buf);
        self.init_mask.clear();
        let len = raw.len();
        let cap = raw.capacity();
        let ptr = raw.as_mut_ptr().cast::<T>();
        core::mem::forget(raw);
        // SAFETY: Caller guarantees all `0..len` slots are initialized; `UnsafeCell<MaybeUninit<T>>`
        // is `#[repr(transparent)]` with identical size and alignment to `T`.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }
}

impl<T> Drop for UninitVecGuard<T> {
    #[inline]
    fn drop(&mut self) {
        if !self.init_mask.is_empty() {
            for (slot, flag) in self.buf.iter_mut().zip(self.init_mask.iter_mut()) {
                if *flag.get_mut() != 0 {
                    // SAFETY: `flag` is only set to `1` after `slot` was written.
                    unsafe {
                        slot.get_mut().assume_init_drop();
                    }
                }
            }
        }
    }
}

/// Panic- and early-error-safe move-out buffer for consuming `Vec<T>` tiles in parallel without
/// wrapping every element in `Option<T>`.
///
/// Wraps each element in `UnsafeCell<MaybeUninit<T>>` so moved-out slots retain no validity
/// invariant or aliasing claim across concurrent `take` calls on disjoint indices.
struct TakeVecGuard<T> {
    buf: Vec<core::cell::UnsafeCell<core::mem::MaybeUninit<T>>>,
    taken_mask: Vec<core::sync::atomic::AtomicU8>,
}

// SAFETY: `TakeVecGuard<T>` transfers unique ownership of disjoint indices `idx` across worker
// threads via `UnsafeCell::get()` when `T: Send`, synchronized across workers by the Rayon
// fork-join barrier.
unsafe impl<T: Send> Sync for TakeVecGuard<T> {}

impl<T: Send> TakeVecGuard<T> {
    #[inline]
    fn from_vec(tiles: Vec<T>) -> Self {
        let mut raw = core::mem::ManuallyDrop::new(tiles);
        let len = raw.len();
        let cap = raw.capacity();
        let ptr = raw
            .as_mut_ptr()
            .cast::<core::cell::UnsafeCell<core::mem::MaybeUninit<T>>>();
        // SAFETY: `UnsafeCell<MaybeUninit<T>>` is `#[repr(transparent)]` with identical size,
        // alignment, and ABI to `T`; original `tiles` ownership transfers into `buf` via `ManuallyDrop`.
        let buf = unsafe { Vec::from_raw_parts(ptr, len, cap) };
        let taken_mask = if core::mem::needs_drop::<T>() {
            let mut m = Vec::with_capacity(len);
            m.resize_with(len, || core::sync::atomic::AtomicU8::new(0));
            m
        } else {
            Vec::new()
        };
        Self { buf, taken_mask }
    }

    #[inline]
    unsafe fn take(&self, idx: usize) -> T {
        debug_assert!(idx < self.buf.len());
        if let Some(flag) = self.taken_mask.get(idx) {
            // Mark taken before reading so any subsequent drop on unwind skips this slot.
            flag.store(1, core::sync::atomic::Ordering::Release);
        }
        // SAFETY: Caller guarantees each `idx` is read at most once across threads; `UnsafeCell`
        // permits shared access while `MaybeUninit<T>` leaves moved-out slots valid as uninit.
        unsafe { (*self.buf.get_unchecked(idx).get()).assume_init_read() }
    }
}

impl<T> Drop for TakeVecGuard<T> {
    #[inline]
    fn drop(&mut self) {
        if !self.taken_mask.is_empty() {
            for (slot, flag) in self.buf.iter_mut().zip(self.taken_mask.iter_mut()) {
                if *flag.get_mut() == 0 {
                    // SAFETY: `flag == 0` guarantees `slot` was never moved out by `take`.
                    unsafe {
                        slot.get_mut().assume_init_drop();
                    }
                }
            }
        }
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

/// Non-generic Rayon range dispatcher allocating one scratch buffer per active worker (`O(num_threads)`)
/// and dropping each buffer on the worker thread that created it.
#[inline(never)]
fn par_for_each_range_with_scratch_dyn(
    total: usize,
    tile_size: usize,
    parallel: bool,
    init_erased: &(dyn Fn() -> ErasedScratch + Sync),
    f: &(dyn Fn(usize, usize, &mut ErasedScratch) + Sync),
) {
    if total == 0 {
        return;
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    let n_workers = crate::thread_pool::active_rayon_threads()
        .max(1)
        .min(n_tiles);
    if parallel && n_workers > 1 {
        let next_tile = core::sync::atomic::AtomicUsize::new(0);
        (0..n_workers).into_par_iter().for_each(|_| {
            let mut scratch = init_erased();
            loop {
                let tile_idx = next_tile.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if tile_idx >= n_tiles {
                    break;
                }
                let start = tile_idx.saturating_mul(step);
                let end = start.saturating_add(step).min(total);
                f(start, end, &mut scratch);
            }
        });
    } else {
        let mut scratch = init_erased();
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end, &mut scratch);
        }
    }
}

/// Fallible variant of [`par_for_each_range_with_scratch_dyn`].
#[inline(never)]
fn try_par_for_each_range_with_scratch_dyn(
    total: usize,
    tile_size: usize,
    parallel: bool,
    init_erased: &(dyn Fn() -> ErasedScratch + Sync),
    f: &(dyn Fn(usize, usize, &mut ErasedScratch) -> Result<()> + Sync),
) -> Result<()> {
    if total == 0 {
        return Ok(());
    }
    let step = tile_size.max(1);
    let n_tiles = total.div_ceil(step);
    let n_workers = crate::thread_pool::active_rayon_threads()
        .max(1)
        .min(n_tiles);
    if parallel && n_workers > 1 {
        let next_tile = core::sync::atomic::AtomicUsize::new(0);
        let aborted = core::sync::atomic::AtomicBool::new(false);
        let first_err: std::sync::Mutex<Option<FullposError>> = std::sync::Mutex::new(None);
        (0..n_workers).into_par_iter().for_each(|_| {
            let mut scratch = init_erased();
            loop {
                if aborted.load(core::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let tile_idx = next_tile.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if tile_idx >= n_tiles {
                    break;
                }
                let start = tile_idx.saturating_mul(step);
                let end = start.saturating_add(step).min(total);
                if let Err(err) = f(start, end, &mut scratch) {
                    aborted.store(true, core::sync::atomic::Ordering::Relaxed);
                    if let Ok(mut guard) = first_err.lock() {
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                    }
                    break;
                }
            }
        });
        match first_err.into_inner() {
            Ok(Some(err)) => Err(err),
            Ok(None) => Ok(()),
            Err(poisoned) => match poisoned.into_inner() {
                Some(err) => Err(err),
                None => Ok(()),
            },
        }
    } else {
        let mut scratch = init_erased();
        for tile_idx in 0..n_tiles {
            let start = tile_idx.saturating_mul(step);
            let end = start.saturating_add(step).min(total);
            f(start, end, &mut scratch)?;
        }
        Ok(())
    }
}

/// Execute `f(start, end, &mut scratch)` across `0..total` in tiles of `tile_size`,
/// checking out one scratch buffer per Rayon split (`O(num_threads)`) when parallel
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
    par_for_each_range_with_scratch_dyn(
        total,
        step,
        parallel,
        &|| ErasedScratch::from_boxed(init()),
        &|start, end, erased| {
            // SAFETY: `erased` was constructed by `ErasedScratch::from_boxed::<S>` above.
            let scratch = unsafe { erased.as_mut::<S>() };
            f(start, end, scratch);
        },
    );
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
    try_par_for_each_range_with_scratch_dyn(
        total,
        step,
        parallel,
        &|| ErasedScratch::from_boxed(init()),
        &|start, end, erased| {
            // SAFETY: `erased` was constructed by `ErasedScratch::from_boxed::<S>` above.
            let scratch = unsafe { erased.as_mut::<S>() };
            f(start, end, scratch)
        },
    )
}

/// Apply `f(chunk_start, chunk)` across disjoint chunks of `slice` of size `chunk_size`,
/// routing execution through [`par_for_each_range_dyn`].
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
    if !parallel {
        for (idx, chunk) in slice.chunks_mut(step).enumerate() {
            f(idx.saturating_mul(step), chunk);
        }
        return;
    }
    let buf = DisjointMutSlice::new(slice);
    par_for_each_range_dyn(total, step, true, &|start, end| {
        // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let chunk = unsafe { buf.range_mut(start, end) };
        f(start, chunk);
    });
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
    let buf = DisjointMutSlice::new(slice);
    try_par_for_each_range_dyn(total, step, parallel, &|start, end| {
        // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let chunk = unsafe { buf.range_mut(start, end) };
        f(start, chunk)
    })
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
    let b0 = DisjointMutSlice::new(&mut s0[..total]);
    let b1 = DisjointMutSlice::new(&mut s1[..total]);
    par_for_each_range_dyn(total, step, parallel, &|start, end| {
        // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c0 = unsafe { b0.range_mut(start, end) };
        // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c1 = unsafe { b1.range_mut(start, end) };
        f(start, c0, c1);
    });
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
    let b0 = DisjointMutSlice::new(&mut s0[..total]);
    let b1 = DisjointMutSlice::new(&mut s1[..total]);
    try_par_for_each_range_dyn(total, step, parallel, &|start, end| {
        // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c0 = unsafe { b0.range_mut(start, end) };
        // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c1 = unsafe { b1.range_mut(start, end) };
        f(start, c0, c1)
    })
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
    let b0 = DisjointMutSlice::new(&mut s0[..total]);
    let b1 = DisjointMutSlice::new(&mut s1[..total]);
    let b2 = DisjointMutSlice::new(&mut s2[..total]);
    par_for_each_range_dyn(total, step, parallel, &|start, end| {
        // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c0 = unsafe { b0.range_mut(start, end) };
        // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c1 = unsafe { b1.range_mut(start, end) };
        // SAFETY: `par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c2 = unsafe { b2.range_mut(start, end) };
        f(start, c0, c1, c2);
    });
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
    let b0 = DisjointMutSlice::new(&mut s0[..total]);
    let b1 = DisjointMutSlice::new(&mut s1[..total]);
    let b2 = DisjointMutSlice::new(&mut s2[..total]);
    try_par_for_each_range_dyn(total, step, parallel, &|start, end| {
        // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c0 = unsafe { b0.range_mut(start, end) };
        // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c1 = unsafe { b1.range_mut(start, end) };
        // SAFETY: `try_par_for_each_range_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let c2 = unsafe { b2.range_mut(start, end) };
        f(start, c0, c1, c2)
    })
}

/// Apply `f(chunk_start, chunk, &mut scratch)` across disjoint chunks of `slice`,
/// checking out one scratch buffer per Rayon split (`O(num_threads)`).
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
    let buf = DisjointMutSlice::new(slice);
    par_for_each_range_with_scratch(total, step, parallel, init, |start, end, scratch| {
        // SAFETY: `par_for_each_range_with_scratch_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let chunk = unsafe { buf.range_mut(start, end) };
        f(start, chunk, scratch);
    });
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
    let buf = DisjointMutSlice::new(slice);
    try_par_for_each_range_with_scratch(total, step, parallel, init, |start, end, scratch| {
        // SAFETY: `try_par_for_each_range_with_scratch_dyn` dispatches strictly disjoint `[start, end)` ranges within `0..total`.
        let chunk = unsafe { buf.range_mut(start, end) };
        f(start, chunk, scratch)
    })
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
    let ok = core::sync::atomic::AtomicBool::new(true);
    par_for_each_range_dyn(total, step, parallel, &|start, end| {
        if !ok.load(core::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if !pred(start, end) {
            ok.store(false, core::sync::atomic::Ordering::Relaxed);
        }
    });
    ok.load(core::sync::atomic::Ordering::Relaxed)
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

/// Map `0..total` via `f(idx)` into a `Vec<R>` in chunks of `tile_size`, routing execution
/// through [`par_for_each_range_dyn`].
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
    let out = UninitVecGuard::with_len(total);
    par_for_each_range(total, step, parallel, |start, end| {
        for idx in start..end {
            // SAFETY: `[start, end)` is exclusively assigned to this tile (`0..total`).
            unsafe {
                out.write_slot(idx, f(idx));
            }
        }
    });
    // SAFETY: Every slot `0..total` was written exactly once above before returning.
    unsafe { out.into_vec() }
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
    let out = UninitVecGuard::with_len(total);
    try_par_for_each_range(total, step, parallel, |start, end| {
        for idx in start..end {
            let val = f(idx)?;
            // SAFETY: `[start, end)` is exclusively assigned to this tile (`0..total`).
            unsafe {
                out.write_slot(idx, val);
            }
        }
        Ok(())
    })?;
    // SAFETY: `try_par_for_each_range` succeeded, so every slot `0..total` was written once.
    Ok(unsafe { out.into_vec() })
}

/// Map `0..total` via `f(idx, &mut scratch)` into a `Vec<R>` checking out one scratch
/// buffer per Rayon split (`O(num_threads)`) when parallel and a single local buffer when sequential.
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
    let out = UninitVecGuard::with_len(total);
    par_for_each_range_with_scratch(total, step, parallel, init, |start, end, scratch| {
        for idx in start..end {
            // SAFETY: `[start, end)` is exclusively assigned to this tile (`0..total`).
            unsafe {
                out.write_slot(idx, f(idx, scratch));
            }
        }
    });
    // SAFETY: Every slot `0..total` was written exactly once above before returning.
    unsafe { out.into_vec() }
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
    let out = UninitVecGuard::with_len(total);
    try_par_for_each_range_with_scratch(total, step, parallel, init, |start, end, scratch| {
        for idx in start..end {
            let val = f(idx, scratch)?;
            // SAFETY: `[start, end)` is exclusively assigned to this tile (`0..total`).
            unsafe {
                out.write_slot(idx, val);
            }
        }
        Ok(())
    })?;
    // SAFETY: `try_par_for_each_range_with_scratch` succeeded, so every slot `0..total` was written once.
    Ok(unsafe { out.into_vec() })
}

/// Consume `tiles` and apply `f(tile)` to each element, routing dispatch through
/// [`par_for_each_range_dyn`] so callers do not monomorphize Rayon iterators.
#[inline]
pub fn par_for_each_vec<T: Send, F: Fn(T) + Sync>(tiles: Vec<T>, parallel: bool, f: F) {
    let n = tiles.len();
    if n == 0 {
        return;
    }
    let guard = TakeVecGuard::from_vec(tiles);
    par_for_each_range(n, 1, parallel, |start, end| {
        for idx in start..end {
            // SAFETY: `[start, end)` is visited exclusively once across workers.
            f(unsafe { guard.take(idx) });
        }
    });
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
    let guard = TakeVecGuard::from_vec(tiles);
    try_par_for_each_range(n, 1, parallel, |start, end| {
        for idx in start..end {
            // SAFETY: `[start, end)` is visited exclusively once across workers.
            f(unsafe { guard.take(idx) })?;
        }
        Ok(())
    })
}

/// Consume `tiles` and apply `f(tile, &mut scratch)` checking out one scratch buffer per
/// Rayon split (`O(num_threads)`) when parallel and a single local buffer when sequential.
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
    let guard = TakeVecGuard::from_vec(tiles);
    par_for_each_range_with_scratch(n, 1, parallel, init, |start, end, scratch| {
        for idx in start..end {
            // SAFETY: `[start, end)` is visited exclusively once across workers.
            f(unsafe { guard.take(idx) }, scratch);
        }
    });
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
    let guard = TakeVecGuard::from_vec(tiles);
    try_par_for_each_range_with_scratch(n, 1, parallel, init, |start, end, scratch| {
        for idx in start..end {
            // SAFETY: `[start, end)` is visited exclusively once across workers.
            f(unsafe { guard.take(idx) }, scratch)?;
        }
        Ok(())
    })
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

/// Non-generic lock-free work-stealing dispatcher over `0..n_items` using `n_workers`
/// persistent worker slots (`worker_id` in `0..n_workers`).
#[inline(never)]
pub fn par_for_each_worker_stealing_dyn(
    n_items: usize,
    n_workers: usize,
    f: &(dyn Fn(usize, usize) + Sync),
) {
    if n_items == 0 {
        return;
    }
    let workers = n_workers.max(1).min(n_items);
    if workers <= 1 {
        for item_idx in 0..n_items {
            f(item_idx, 0);
        }
        return;
    }
    let next_item = core::sync::atomic::AtomicUsize::new(0);
    (0..workers).into_par_iter().for_each(|worker_id| loop {
        let item_idx = next_item.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        if item_idx >= n_items {
            break;
        }
        f(item_idx, worker_id);
    });
}

/// Fallible variant of [`par_for_each_worker_stealing_dyn`]: aborts remaining work on the
/// first `Err` returned by `f` and returns that error.
#[inline(never)]
pub fn try_par_for_each_worker_stealing_dyn(
    n_items: usize,
    n_workers: usize,
    f: &(dyn Fn(usize, usize) -> Result<()> + Sync),
) -> Result<()> {
    if n_items == 0 {
        return Ok(());
    }
    let workers = n_workers.max(1).min(n_items);
    if workers <= 1 {
        for item_idx in 0..n_items {
            f(item_idx, 0)?;
        }
        return Ok(());
    }
    let next_item = core::sync::atomic::AtomicUsize::new(0);
    let aborted = core::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<FullposError>> = std::sync::Mutex::new(None);
    (0..workers).into_par_iter().for_each(|worker_id| loop {
        if aborted.load(core::sync::atomic::Ordering::Relaxed) {
            break;
        }
        let item_idx = next_item.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        if item_idx >= n_items {
            break;
        }
        if let Err(err) = f(item_idx, worker_id) {
            aborted.store(true, core::sync::atomic::Ordering::Relaxed);
            if let Ok(mut guard) = first_err.lock() {
                if guard.is_none() {
                    *guard = Some(err);
                }
            }
            break;
        }
    });
    match first_err.into_inner() {
        Ok(Some(err)) => Err(err),
        Ok(None) => Ok(()),
        Err(poisoned) => match poisoned.into_inner() {
            Some(err) => Err(err),
            None => Ok(()),
        },
    }
}

/// Process `items` dynamically across a pre-allocated worker-slot `pool` using lock-free
/// `AtomicUsize::fetch_add(1)` work-stealing (chunk size = 1 item).
///
/// Guarantees `n_workers = active_rayon_threads().max(1).min(pool.len()).min(items.len())`
/// with exclusive `&mut S` slot access per worker and zero heap allocation.
#[inline]
pub fn par_for_each_item_with_pool<T, S, F>(items: &mut [T], pool: &mut [S], parallel: bool, f: F)
where
    T: Send,
    S: Send,
    F: Fn(usize, &mut T, &mut S) + Sync,
{
    let n_items = items.len();
    if n_items == 0 {
        return;
    }
    assert!(
        !pool.is_empty(),
        "worker pool must be non-empty when items are non-empty"
    );
    let n_workers = crate::thread_pool::active_rayon_threads()
        .max(1)
        .min(pool.len())
        .min(n_items);
    let effective_workers = if parallel { n_workers } else { 1 };
    let items_view = DisjointMutSlice::new(items);
    let pool_view = DisjointMutSlice::new(&mut pool[..effective_workers]);
    par_for_each_worker_stealing_dyn(n_items, effective_workers, &|item_idx, worker_id| {
        // SAFETY: `par_for_each_worker_stealing_dyn` yields each `item_idx` in `0..n_items`
        // at most once and hands a unique `worker_id` in `0..effective_workers` to each worker task.
        unsafe {
            let item = items_view.get_mut(item_idx);
            let scratch = pool_view.get_mut(worker_id);
            f(item_idx, item, scratch);
        }
    });
}

/// Fallible variant of [`par_for_each_item_with_pool`].
#[inline]
pub fn try_par_for_each_item_with_pool<T, S, F>(
    items: &mut [T],
    pool: &mut [S],
    parallel: bool,
    f: F,
) -> Result<()>
where
    T: Send,
    S: Send,
    F: Fn(usize, &mut T, &mut S) -> Result<()> + Sync,
{
    let n_items = items.len();
    if n_items == 0 {
        return Ok(());
    }
    if pool.is_empty() {
        return Err(FullposError::InvalidArgument(
            "worker pool must be non-empty when items are non-empty".to_string(),
        ));
    }
    let n_workers = crate::thread_pool::active_rayon_threads()
        .max(1)
        .min(pool.len())
        .min(n_items);
    let effective_workers = if parallel { n_workers } else { 1 };
    let items_view = DisjointMutSlice::new(items);
    let pool_view = DisjointMutSlice::new(&mut pool[..effective_workers]);
    try_par_for_each_worker_stealing_dyn(n_items, effective_workers, &|item_idx, worker_id| {
        // SAFETY: `try_par_for_each_worker_stealing_dyn` yields each `item_idx` in `0..n_items`
        // at most once and hands a unique `worker_id` in `0..effective_workers` to each worker task.
        unsafe {
            let item = items_view.get_mut(item_idx);
            let scratch = pool_view.get_mut(worker_id);
            f(item_idx, item, scratch)
        }
    })
}

#[inline]
fn col_tile_plan(ncol: usize, work_items: usize) -> (usize, bool) {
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
            return (tile_cols, true);
        }
    }
    (STREAM_TILE_COLS, false)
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
    let (tile_cols, parallel) = col_tile_plan(ncol, work_items);
    par_for_each_range_dyn(ncol, tile_cols, parallel, f);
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
    let (tile_cols, parallel) = col_tile_plan(ncol, work_items);
    try_par_for_each_range_dyn(ncol, tile_cols, parallel, f)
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

/// Shared completeness guard for `StreamingAccumulator::finalize` / `finalize_with_consume`.
///
/// Rejects zero-chunk finalization unconditionally (even when `all_done` is `true` due to
/// `ncol == 0` or pre-marked invalid columns) and rejects partial ingestion unless
/// `allow_early_exit && all_done`.
#[inline]
pub fn ensure_stream_complete(
    caller: &str,
    direction: StreamDirection,
    next_k: usize,
    nlev: usize,
    allow_early_exit: bool,
    all_done: bool,
) -> Result<()> {
    let (ingested, remaining) = match direction {
        StreamDirection::TopDown => (next_k, nlev.saturating_sub(next_k)),
        StreamDirection::BottomUp => (nlev.saturating_sub(next_k), next_k),
    };
    if ingested == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} called before full column ingestion (no chunks ingested; {remaining} level(s) remaining)"
        )));
    }
    if remaining == 0 || (allow_early_exit && all_done) {
        return Ok(());
    }
    if allow_early_exit {
        Err(FullposError::InvalidArgument(format!(
            "{caller} called before full column ingestion ({remaining} level(s) remaining and not all columns completed)"
        )))
    } else {
        Err(FullposError::InvalidArgument(format!(
            "{caller} called before full column ingestion ({remaining} level(s) remaining)"
        )))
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

    #[test]
    fn scratch_split_dispatch_bounds_checkouts_and_unwinds_cleanly() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        struct DropTracker(usize, std::sync::Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Per-split scratch init stays O(num_threads), far below total tile count (1024),
        // and every initialized scratch buffer drops once across normal, early-Err, and panic runs.
        let inits = AtomicUsize::new(0);
        let scratch_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let out = par_map_collect_with_scratch(
            1024,
            1,
            true,
            || {
                let idx = inits.fetch_add(1, Ordering::Relaxed);
                DropTracker(idx, scratch_drops.clone())
            },
            |i, s| {
                let _ = s.0;
                i * 2
            },
        );
        assert_eq!(out.len(), 1024);
        assert!(out.iter().enumerate().all(|(i, &v)| v == i * 2));
        let init_count = inits.load(Ordering::Relaxed);
        assert!(init_count >= 1);
        assert!(init_count < 1024);
        assert_eq!(scratch_drops.load(Ordering::Relaxed), init_count);

        // Fallible range-with-scratch handles clean completion & early error with exact scratch drops.
        let err_s_inits = AtomicUsize::new(0);
        let err_s_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let err_range = try_par_for_each_range_with_scratch(
            256,
            4,
            true,
            || {
                let idx = err_s_inits.fetch_add(1, Ordering::Relaxed);
                DropTracker(idx, err_s_drops.clone())
            },
            |start, _end, _s| {
                if start >= 128 {
                    return Err(FullposError::InvalidArgument("range stop".to_string()));
                }
                Ok(())
            },
        );
        assert!(err_range.is_err());
        assert_eq!(
            err_s_drops.load(Ordering::Relaxed),
            err_s_inits.load(Ordering::Relaxed)
        );

        let panic_s_inits = std::sync::Arc::new(AtomicUsize::new(0));
        let panic_s_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let ps_inits = panic_s_inits.clone();
        let ps_drops = panic_s_drops.clone();
        let panic_range = catch_unwind(AssertUnwindSafe(|| {
            par_for_each_range_with_scratch(
                256,
                4,
                true,
                || {
                    let idx = ps_inits.fetch_add(1, Ordering::Relaxed);
                    DropTracker(idx, ps_drops.clone())
                },
                |start, _end, _s| {
                    if start >= 128 {
                        panic!("intentional scratch panic");
                    }
                },
            );
        }));
        assert!(panic_range.is_err());
        assert_eq!(
            panic_s_drops.load(Ordering::Relaxed),
            panic_s_inits.load(Ordering::Relaxed)
        );

        let pool: ScratchPool<usize> = ScratchPool::for_active_threads();
        {
            let mut g = pool.checkout(|| 42usize);
            assert_eq!(*g, 42);
            *g = 99;
        }
        assert_eq!(*pool.checkout(|| 0usize), 99);

        let hits = AtomicUsize::new(0);
        try_par_for_each_range_with_scratch(
            128,
            4,
            true,
            || 7usize,
            |start, end, s| {
                assert_eq!(*s, 7);
                hits.fetch_add(end - start, Ordering::Relaxed);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(hits.load(Ordering::Relaxed), 128);

        let dropped_err = std::sync::Arc::new(AtomicUsize::new(0));
        let err_items: Vec<DropTracker> = (0..64)
            .map(|i| DropTracker(i, dropped_err.clone()))
            .collect();
        let res = try_par_for_each_vec_with_scratch(
            err_items,
            true,
            || 1usize,
            |item, _s| {
                if item.0 == 25 {
                    return Err(FullposError::InvalidArgument("early stop".to_string()));
                }
                Ok(())
            },
        );
        assert!(res.is_err());
        assert_eq!(dropped_err.load(Ordering::Relaxed), 64);

        // Worker panic inside map-collect and vec-with-scratch drops every live/unconsumed DropTracker once.
        let dropped_map_panic = std::sync::Arc::new(AtomicUsize::new(0));
        let d_map_clone = dropped_map_panic.clone();
        let panic_map = catch_unwind(AssertUnwindSafe(|| {
            let _ = par_map_collect_with_scratch(
                64,
                1,
                true,
                || 0usize,
                |i, _s| {
                    if i == 19 {
                        panic!("intentional map worker panic");
                    }
                    DropTracker(i, d_map_clone.clone())
                },
            );
        }));
        assert!(panic_map.is_err());
        let dropped_after_panic = dropped_map_panic.load(Ordering::Relaxed);
        assert!(dropped_after_panic > 0 && dropped_after_panic <= 64);

        let dropped_vec_panic = std::sync::Arc::new(AtomicUsize::new(0));
        let vec_items: Vec<DropTracker> = (0..64)
            .map(|i| DropTracker(i, dropped_vec_panic.clone()))
            .collect();
        let panic_vec = catch_unwind(AssertUnwindSafe(|| {
            par_for_each_vec_with_scratch(
                vec_items,
                true,
                || 0usize,
                |item, _s| {
                    if item.0 == 31 {
                        panic!("intentional vec worker panic");
                    }
                },
            );
        }));
        assert!(panic_vec.is_err());
        assert_eq!(dropped_vec_panic.load(Ordering::Relaxed), 64);

        // Nested Option<usize> preserved across par_map_collect without flattening None.
        let opt_res = par_map_collect(32, 4, true, |i| if i % 2 == 0 { Some(i) } else { None });
        assert_eq!(opt_res.len(), 32);
        assert_eq!(opt_res[0], Some(0));
        assert_eq!(opt_res[1], None);
        assert_eq!(opt_res[30], Some(30));
        assert_eq!(opt_res[31], None);

        // ZST (`()` without Drop and `PureZstDrop` with `needs_drop == true`) across map_collect and for_each_vec + Send+!Sync scratch + &mut [usize] tiles.
        assert_eq!(core::mem::size_of::<()>(), 0);
        let unit_hits = AtomicUsize::new(0);
        let unit_mapped: Vec<()> = par_map_collect(32, 4, true, |_| {
            unit_hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(unit_mapped.len(), 32);
        assert_eq!(unit_hits.load(Ordering::Relaxed), 32);
        par_for_each_vec(unit_mapped, true, |()| {
            unit_hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(unit_hits.load(Ordering::Relaxed), 64);

        static ZST_DROPS: AtomicUsize = AtomicUsize::new(0);
        struct PureZstDrop;
        impl Drop for PureZstDrop {
            fn drop(&mut self) {
                ZST_DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        assert_eq!(core::mem::size_of::<PureZstDrop>(), 0);
        ZST_DROPS.store(0, Ordering::Relaxed);
        let zst_seen = AtomicUsize::new(0);
        let zst_vec: Vec<PureZstDrop> = (0..64).map(|_| PureZstDrop).collect();
        let err_zst = try_par_for_each_vec_with_scratch(
            zst_vec,
            true,
            || core::cell::Cell::new(0usize),
            |_item, cell| {
                cell.set(cell.get() + 1);
                if zst_seen.fetch_add(1, Ordering::Relaxed) == 25 {
                    return Err(FullposError::InvalidArgument("zst stop".to_string()));
                }
                Ok(())
            },
        );
        assert!(err_zst.is_err());
        assert_eq!(ZST_DROPS.load(Ordering::Relaxed), 64);

        let mapped_zst: Vec<PureZstDrop> = par_map_collect(32, 4, true, |_| PureZstDrop);
        assert_eq!(mapped_zst.len(), 32);
        drop(mapped_zst);
        assert_eq!(ZST_DROPS.load(Ordering::Relaxed), 96);

        // Concurrent `Vec<&mut [usize]>` writes mixed with early error.
        let mut backing: Vec<usize> = vec![0; 128];
        let slices: Vec<&mut [usize]> = backing.chunks_mut(2).collect();
        par_for_each_vec_with_scratch(
            slices,
            true,
            || vec![1usize; 2],
            |dst, s| {
                dst[0] = s[0];
                dst[1] = 2;
            },
        );
        assert!(backing.chunks_exact(2).all(|c| c == [1, 2]));
        assert_eq!(balanced_chunk_size(0, 512, 4_096), 512);
        assert!(balanced_chunk_size(18_432, 512, 4_096) <= 4_096);
        assert_eq!(balanced_chunk_size(10, 0, 0), 1);
        assert_eq!(balanced_chunk_size(10_000_000, 4_096, 512), 4_096);
    }

    #[test]
    fn item_with_pool_covers_all_items_and_aborts_on_error() {
        let mut items = vec![0usize; 67];
        let mut pool = vec![0usize; 3];
        par_for_each_item_with_pool(&mut items, &mut pool, true, |idx, item, slot| {
            *slot += 1;
            *item = idx + 1;
        });
        assert_eq!(items, (1..=67).collect::<Vec<_>>());
        assert_eq!(pool.iter().sum::<usize>(), 67);

        let mut empty_items: Vec<usize> = Vec::new();
        let mut empty_pool: Vec<usize> = Vec::new();
        par_for_each_item_with_pool(&mut empty_items, &mut empty_pool, true, |_, _, _| {
            panic!("empty items must not invoke callback");
        });
        assert!(try_par_for_each_item_with_pool(
            &mut empty_items,
            &mut empty_pool,
            true,
            |_, _, _| Ok(())
        )
        .is_ok());
        let mut one = vec![0usize; 1];
        assert!(
            try_par_for_each_item_with_pool(&mut one, &mut empty_pool, true, |_, _, _| Ok(()))
                .is_err()
        );

        let mut fail_items = vec![0usize; 40];
        let mut fail_pool = vec![0usize; 4];
        let res =
            try_par_for_each_item_with_pool(&mut fail_items, &mut fail_pool, true, |idx, _, _| {
                if idx == 13 {
                    return Err(FullposError::InvalidArgument("pool abort".to_string()));
                }
                Ok(())
            });
        assert!(res.is_err());

        // Sequential single-path dispatch through *_worker_stealing_dyn uses slot 0 exclusively.
        let mut seq_items = vec![0usize; 33];
        let mut seq_pool = vec![0usize; 4];
        par_for_each_item_with_pool(&mut seq_items, &mut seq_pool, false, |idx, item, slot| {
            *slot += 1;
            *item = idx + 10;
        });
        assert_eq!(seq_items, (10..43).collect::<Vec<_>>());
        assert_eq!(seq_pool, vec![33, 0, 0, 0]);

        let mut seq_fail_items = vec![0usize; 20];
        let mut seq_fail_pool = vec![0usize; 4];
        let seq_res = try_par_for_each_item_with_pool(
            &mut seq_fail_items,
            &mut seq_fail_pool,
            false,
            |idx, item, slot| {
                if idx == 7 {
                    return Err(FullposError::InvalidArgument("seq pool abort".to_string()));
                }
                *slot += 1;
                *item = idx + 1;
                Ok(())
            },
        );
        assert!(seq_res.is_err());
        assert_eq!(seq_fail_pool, vec![7, 0, 0, 0]);
        assert_eq!(&seq_fail_items[..7], &[1, 2, 3, 4, 5, 6, 7]);
        assert!(seq_fail_items[7..].iter().all(|&v| v == 0));
    }

    #[test]
    fn sequential_single_path_dispatch_matches_parallel_and_preserves_drop_safety() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        struct DropTracker(usize, std::sync::Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Chunks (1, 2, 3, with_scratch) in sequential mode.
        let mut c1 = vec![0usize; 105];
        par_chunks_mut(&mut c1, 16, false, |start, chunk| {
            for (k, dst) in chunk.iter_mut().enumerate() {
                *dst = start + k + 1;
            }
        });
        assert_eq!(c1, (1..=105).collect::<Vec<_>>());
        assert!(try_par_chunks_mut(&mut c1, 16, false, |start, _| {
            if start == 32 {
                return Err(FullposError::InvalidArgument("seq chunk err".to_string()));
            }
            Ok(())
        })
        .is_err());

        let mut a2 = vec![0usize; 50];
        let mut b2 = vec![0usize; 50];
        par_chunks_mut_2(&mut a2, &mut b2, 12, false, |start, ca, cb| {
            for k in 0..ca.len() {
                ca[k] = start + k;
                cb[k] = (start + k) * 2;
            }
        });
        assert!(a2.iter().enumerate().all(|(i, &v)| v == i));
        assert!(b2.iter().enumerate().all(|(i, &v)| v == i * 2));
        assert!(
            try_par_chunks_mut_2(&mut a2, &mut b2, 12, false, |start, _, _| {
                if start == 24 {
                    return Err(FullposError::InvalidArgument("seq c2 err".to_string()));
                }
                Ok(())
            })
            .is_err()
        );

        let mut a3 = vec![0usize; 45];
        let mut b3 = vec![0usize; 45];
        let mut c3 = vec![0usize; 45];
        par_chunks_mut_3(&mut a3, &mut b3, &mut c3, 10, false, |start, ca, cb, cc| {
            for k in 0..ca.len() {
                ca[k] = start + k;
                cb[k] = (start + k) * 2;
                cc[k] = (start + k) * 3;
            }
        });
        for i in 0..45 {
            assert_eq!((a3[i], b3[i], c3[i]), (i, i * 2, i * 3));
        }
        assert!(
            try_par_chunks_mut_3(&mut a3, &mut b3, &mut c3, 10, false, |start, _, _, _| {
                if start == 20 {
                    return Err(FullposError::InvalidArgument("seq c3 err".to_string()));
                }
                Ok(())
            })
            .is_err()
        );

        let seq_inits = AtomicUsize::new(0);
        let mut cs = vec![0usize; 70];
        par_chunks_mut_with_scratch(
            &mut cs,
            16,
            false,
            || {
                seq_inits.fetch_add(1, Ordering::Relaxed);
                10usize
            },
            |start, chunk, scratch| {
                for (k, dst) in chunk.iter_mut().enumerate() {
                    *dst = start + k + *scratch;
                }
            },
        );
        assert_eq!(seq_inits.load(Ordering::Relaxed), 1);
        assert_eq!(cs, (10..80).collect::<Vec<_>>());
        assert!(try_par_chunks_mut_with_scratch(
            &mut cs,
            16,
            false,
            || 0usize,
            |start, _, _| {
                if start == 32 {
                    return Err(FullposError::InvalidArgument("seq cs err".to_string()));
                }
                Ok(())
            }
        )
        .is_err());

        // par_all_range / par_any_range short-circuit in sequential mode.
        let visited = AtomicUsize::new(0);
        assert!(!par_all_range(100, 10, false, |start, _| {
            visited.fetch_add(1, Ordering::Relaxed);
            start < 20
        }));
        assert_eq!(visited.load(Ordering::Relaxed), 3);
        assert!(par_any_range(100, 10, false, |start, _| start == 40));

        // par_map_collect / try_par_map_collect / *_with_scratch in sequential mode with drop checks.
        assert_eq!(
            par_map_collect(32, 8, false, |i| i * 5),
            (0..32).map(|i| i * 5).collect::<Vec<_>>()
        );
        let map_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let map_err = try_par_map_collect(32, 8, false, |i| {
            if i == 15 {
                return Err(FullposError::InvalidArgument("seq map err".to_string()));
            }
            Ok(DropTracker(i, map_drops.clone()))
        });
        assert!(map_err.is_err());
        assert_eq!(map_drops.load(Ordering::Relaxed), 15);

        let ms_inits = AtomicUsize::new(0);
        let ms_out = par_map_collect_with_scratch(
            32,
            8,
            false,
            || {
                ms_inits.fetch_add(1, Ordering::Relaxed);
                3usize
            },
            |i, s| i + *s,
        );
        assert_eq!(ms_inits.load(Ordering::Relaxed), 1);
        assert_eq!(ms_out, (3..35).collect::<Vec<_>>());

        let ms_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let ms_err = try_par_map_collect_with_scratch(
            32,
            8,
            false,
            || 0usize,
            |i, _| {
                if i == 11 {
                    return Err(FullposError::InvalidArgument("seq ms err".to_string()));
                }
                Ok(DropTracker(i, ms_drops.clone()))
            },
        );
        assert!(ms_err.is_err());
        assert_eq!(ms_drops.load(Ordering::Relaxed), 11);

        // par_for_each_vec* sequential early-error and panic drop safety.
        let vec_err_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let vec_err_items: Vec<DropTracker> = (0..24)
            .map(|i| DropTracker(i, vec_err_drops.clone()))
            .collect();
        let vec_err = try_par_for_each_vec(vec_err_items, false, |item| {
            if item.0 == 9 {
                return Err(FullposError::InvalidArgument("seq vec err".to_string()));
            }
            Ok(())
        });
        assert!(vec_err.is_err());
        assert_eq!(vec_err_drops.load(Ordering::Relaxed), 24);

        let vec_panic_drops = std::sync::Arc::new(AtomicUsize::new(0));
        let vec_panic_items: Vec<DropTracker> = (0..24)
            .map(|i| DropTracker(i, vec_panic_drops.clone()))
            .collect();
        let vec_panic = catch_unwind(AssertUnwindSafe(|| {
            par_for_each_vec_with_scratch(
                vec_panic_items,
                false,
                || 0usize,
                |item, _| {
                    if item.0 == 12 {
                        panic!("seq vec panic");
                    }
                },
            );
        }));
        assert!(vec_panic.is_err());
        assert_eq!(vec_panic_drops.load(Ordering::Relaxed), 24);
    }

    #[test]
    fn ensure_stream_complete_enforces_ingestion_and_early_exit() {
        // Zero-chunk ingestion is always rejected, even when allow_early_exit && all_done.
        for dir in [StreamDirection::TopDown, StreamDirection::BottomUp] {
            let start_k = match dir {
                StreamDirection::TopDown => 0,
                StreamDirection::BottomUp => 6,
            };
            for allow_early_exit in [false, true] {
                for all_done in [false, true] {
                    let err = ensure_stream_complete(
                        "TestAcc::finalize",
                        dir,
                        start_k,
                        6,
                        allow_early_exit,
                        all_done,
                    )
                    .unwrap_err();
                    assert!(matches!(err, FullposError::InvalidArgument(_)));
                    let msg = err.to_string();
                    assert!(msg.contains("TestAcc::finalize"), "unexpected msg: {msg}");
                    assert!(
                        msg.contains("before full column ingestion"),
                        "unexpected msg: {msg}"
                    );
                    assert!(msg.contains("no chunks ingested"), "unexpected msg: {msg}");
                    assert!(
                        msg.contains("6 level(s) remaining"),
                        "unexpected msg: {msg}"
                    );
                }
            }
        }

        // Partial TopDown: next_k = 2 of 6 (4 remaining).
        let err_no_early = ensure_stream_complete(
            "TestAcc::finalize",
            StreamDirection::TopDown,
            2,
            6,
            false,
            true,
        )
        .unwrap_err();
        assert!(matches!(err_no_early, FullposError::InvalidArgument(_)));
        assert!(err_no_early.to_string().contains("4 level(s) remaining"));

        let err_early_not_done = ensure_stream_complete(
            "TestAcc::finalize",
            StreamDirection::TopDown,
            2,
            6,
            true,
            false,
        )
        .unwrap_err();
        assert!(matches!(
            err_early_not_done,
            FullposError::InvalidArgument(_)
        ));
        assert!(err_early_not_done
            .to_string()
            .contains("4 level(s) remaining"));

        assert!(ensure_stream_complete(
            "TestAcc::finalize",
            StreamDirection::TopDown,
            2,
            6,
            true,
            true,
        )
        .is_ok());

        // Partial BottomUp: next_k = 3 of 6 (3 remaining).
        assert!(matches!(
            ensure_stream_complete(
                "TestAcc::finalize",
                StreamDirection::BottomUp,
                3,
                6,
                false,
                true,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            ensure_stream_complete(
                "TestAcc::finalize",
                StreamDirection::BottomUp,
                3,
                6,
                true,
                false,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(ensure_stream_complete(
            "TestAcc::finalize",
            StreamDirection::BottomUp,
            3,
            6,
            true,
            true,
        )
        .is_ok());

        // Full ingestion always succeeds regardless of allow_early_exit / all_done.
        assert!(ensure_stream_complete(
            "TestAcc::finalize",
            StreamDirection::TopDown,
            6,
            6,
            false,
            false,
        )
        .is_ok());
        assert!(ensure_stream_complete(
            "TestAcc::finalize",
            StreamDirection::BottomUp,
            0,
            6,
            false,
            false,
        )
        .is_ok());
    }
}

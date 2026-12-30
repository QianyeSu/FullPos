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

/// Execute `f(col_start, col_end)` across `0..ncol` in cache-resident tiles,
/// dispatching via Rayon when [`should_parallelize`] is `true` for `work_items`
/// and sequentially otherwise.
#[inline(always)]
pub fn for_each_col_tile_work<F: Fn(usize, usize) + Sync>(ncol: usize, work_items: usize, f: F) {
    for_each_col_tile_work_dyn(ncol, work_items, &f);
}

#[inline(never)]
fn for_each_col_tile_work_dyn(ncol: usize, work_items: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    if ncol == 0 {
        return;
    }
    let par = should_parallelize(work_items);
    if par {
        let n_threads = crate::thread_pool::active_rayon_threads().max(1);
        let tile_cols = if ncol >= STREAM_TILE_COLS.saturating_mul(n_threads.saturating_mul(2)) {
            STREAM_TILE_COLS
        } else {
            ncol.checked_div(n_threads.saturating_mul(4))
                .unwrap_or(STREAM_TILE_COLS)
                .clamp(32, STREAM_TILE_COLS)
        };
        let n_tiles = ncol.div_ceil(tile_cols);
        if n_tiles > 1 {
            (0..n_tiles).into_par_iter().for_each(|tile_idx| {
                let start = tile_idx.saturating_mul(tile_cols);
                let end = start.saturating_add(tile_cols).min(ncol);
                f(start, end);
            });
            return;
        }
    }
    let n_tiles = ncol.div_ceil(STREAM_TILE_COLS);
    for tile_idx in 0..n_tiles {
        let start = tile_idx.saturating_mul(STREAM_TILE_COLS);
        let end = start.saturating_add(STREAM_TILE_COLS).min(ncol);
        f(start, end);
    }
}

/// Execute `f(col_start, col_end)` across `0..ncol` in [`STREAM_TILE_COLS`] tiles,
/// dispatching via Rayon when [`should_parallelize`] is `true` and sequentially otherwise.
#[inline]
pub fn for_each_col_tile<F: Fn(usize, usize) + Sync>(ncol: usize, f: F) {
    for_each_col_tile_work(ncol, ncol, f);
}

/// Execute `f(idx)` across `0..n`, dispatching via Rayon when `parallel && n > 1`.
///
/// Non-generic `dyn Fn` entry point so callers do not monomorphize Rayon's parallel
/// plumbing for every closure or floating-point type.
#[inline(never)]
pub fn par_for_each_index(n: usize, parallel: bool, f: &(dyn Fn(usize) + Sync)) {
    if n == 0 {
        return;
    }
    if parallel && n > 1 {
        (0..n).into_par_iter().for_each(f);
    } else {
        for idx in 0..n {
            f(idx);
        }
    }
}

/// Fallible counterpart to [`par_for_each_index`].
#[inline(never)]
pub fn par_try_for_each_index(
    n: usize,
    parallel: bool,
    f: &(dyn Fn(usize) -> Result<()> + Sync),
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if parallel && n > 1 {
        (0..n).into_par_iter().try_for_each(f)
    } else {
        for idx in 0..n {
            f(idx)?;
        }
        Ok(())
    }
}

/// Execute `f(chunk_idx, chunk_mut)` over `chunk_len`-sized chunks of a [`crate::FloatSliceMut`],
/// dispatching via Rayon when `parallel` is `true` and there is more than one chunk.
#[inline(never)]
pub fn par_for_each_float_chunks_mut(
    out: crate::FloatSliceMut<'_>,
    chunk_len: usize,
    parallel: bool,
    f: &(dyn Fn(usize, crate::FloatSliceMut<'_>) + Sync),
) {
    if out.is_empty() || chunk_len == 0 {
        return;
    }
    let chunks = out.split_chunks_mut(chunk_len);
    if parallel && chunks.len() > 1 {
        chunks
            .into_par_iter()
            .enumerate()
            .for_each(|(idx, chunk)| f(idx, chunk));
    } else {
        for (idx, chunk) in chunks.into_iter().enumerate() {
            f(idx, chunk);
        }
    }
}

/// Fallible counterpart to [`par_for_each_float_chunks_mut`].
#[inline(never)]
pub fn par_try_for_each_float_chunks_mut(
    out: crate::FloatSliceMut<'_>,
    chunk_len: usize,
    parallel: bool,
    f: &(dyn Fn(usize, crate::FloatSliceMut<'_>) -> Result<()> + Sync),
) -> Result<()> {
    if out.is_empty() || chunk_len == 0 {
        return Ok(());
    }
    let chunks = out.split_chunks_mut(chunk_len);
    if parallel && chunks.len() > 1 {
        chunks
            .into_par_iter()
            .enumerate()
            .try_for_each(|(idx, chunk)| f(idx, chunk))
    } else {
        for (idx, chunk) in chunks.into_iter().enumerate() {
            f(idx, chunk)?;
        }
        Ok(())
    }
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
}

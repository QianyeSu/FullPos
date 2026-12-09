//! Bounded, cached scoped Rayon thread-pool control.
//!
//! Allows callers to execute Rayon-parallel FullPos kernels with a temporary
//! thread count `N` (either explicitly via [`run_with_threads`] or scoped on
//! the calling OS thread via [`set_scoped_threads`]) without mutating the
//! process-wide global Rayon thread pool or spawning new threads per call.

use std::cell::Cell;
use std::collections::VecDeque;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::{Arc, Mutex, OnceLock};

use crate::runtime_config::thread_pool_cache_size;

thread_local! {
    static SCOPED_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
}

static POOL_CACHE: OnceLock<Mutex<VecDeque<(usize, Arc<rayon::ThreadPool>)>>> = OnceLock::new();

fn pool_cache() -> &'static Mutex<VecDeque<(usize, Arc<rayon::ThreadPool>)>> {
    POOL_CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(thread_pool_cache_size())))
}

/// Evict oldest cached thread pools down to the current configured limit.
pub fn sync_pool_cache_limit() {
    if let Some(cache) = POOL_CACHE.get() {
        let cap = thread_pool_cache_size().max(1);
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        while guard.len() > cap {
            guard.pop_front();
        }
    }
}

/// Clear all cached scoped Rayon thread pools.
pub fn clear_pool_cache() {
    if let Some(cache) = POOL_CACHE.get() {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }
}

fn get_or_build_pool(
    num_threads: usize,
) -> std::result::Result<Arc<rayon::ThreadPool>, rayon::ThreadPoolBuildError> {
    let cache = pool_cache();
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(n, _)| *n == num_threads) {
            if let Some(entry) = guard.remove(pos) {
                let pool = Arc::clone(&entry.1);
                guard.push_back(entry);
                return Ok(pool);
            }
        }
    }

    // Construct outside the cache mutex so concurrent callers for distinct sizes do not stall.
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?,
    );

    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = guard.iter().position(|(n, _)| *n == num_threads) {
        if let Some(entry) = guard.remove(pos) {
            let existing = Arc::clone(&entry.1);
            guard.push_back(entry);
            return Ok(existing);
        }
    }
    let cap = thread_pool_cache_size().max(1);
    while guard.len() >= cap {
        guard.pop_front();
    }
    guard.push_back((num_threads, Arc::clone(&pool)));
    Ok(pool)
}

/// Set or clear the calling OS thread's scoped Rayon thread count override.
///
/// Returns the previous override value. Non-zero positive counts are preserved;
/// `Some(0)` is clamped to `Some(1)`.
#[inline]
pub fn set_scoped_threads(n: Option<usize>) -> Option<usize> {
    let clamped = n.map(|v| v.max(1));
    SCOPED_THREADS.with(|cell| cell.replace(clamped))
}

/// Return the calling OS thread's active scoped Rayon thread override, if any.
#[inline]
pub fn current_scoped_threads() -> Option<usize> {
    SCOPED_THREADS.with(Cell::get)
}

/// Return the effective Rayon thread count on the calling thread.
///
/// When a scoped override of `N` is active (or called inside a scoped pool of
/// `N` threads), returns `N`; otherwise returns the global Rayon pool size.
#[inline]
pub fn active_rayon_threads() -> usize {
    run_with_threads(None, rayon::current_num_threads)
}

/// Execute a type-erased closure once inside `target` scoped Rayon threads
/// (or directly on the current pool when `None` or `eff == rayon::current_num_threads()`).
///
/// Thread pools of distinct sizes are retained in a bounded LRU cache
/// (`thread_pool_cache_size`, default `8`) and constructed outside the cache mutex so concurrent
/// callers requesting different sizes do not serialize.
#[inline(never)]
pub fn run_with_resolved_dyn(target: Option<usize>, f: &mut (dyn FnMut() + Send)) {
    let Some(n) = target else {
        f();
        return;
    };
    let eff = n.max(1);
    if eff == rayon::current_num_threads() {
        f();
        return;
    }
    match get_or_build_pool(eff) {
        Ok(pool) => pool.install(|| f()),
        Err(_) => f(),
    }
}

/// Execute `f` with an already-resolved optional scoped thread count `target`,
/// avoiding redundant thread-local lookups when the caller already captured it.
///
/// Uses [`ManuallyDrop`] + [`MaybeUninit`] so `FnOnce() -> R` moves across the
/// dynamic [`run_with_resolved_dyn`] boundary without heap boxing; panics propagate
/// cleanly without leaving uninitialized state or mutating the caller's thread-local
/// override.
#[inline]
pub fn run_with_resolved<R: Send>(target: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    let mut func = ManuallyDrop::new(f);
    let mut out = MaybeUninit::<R>::uninit();
    let mut wrapper = || {
        // SAFETY: `wrapper` is invoked once by `run_with_resolved_dyn`.
        let cb = unsafe { ManuallyDrop::take(&mut func) };
        out.write(cb());
    };
    run_with_resolved_dyn(target, &mut wrapper);
    // SAFETY: `wrapper` always initializes `out` before returning normally.
    unsafe { out.assume_init() }
}

/// Execute `f` with `n` threads (falling back to [`current_scoped_threads`]),
/// or run `f()` directly with zero overhead when no scoped override is active.
#[inline]
pub fn run_with_threads<R: Send>(n: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    run_with_resolved(n.or_else(current_scoped_threads), f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    struct ScopedGuard(Option<usize>);

    impl ScopedGuard {
        fn enter(n: Option<usize>) -> Self {
            Self(set_scoped_threads(n))
        }
    }

    impl Drop for ScopedGuard {
        fn drop(&mut self) {
            set_scoped_threads(self.0);
        }
    }

    #[test]
    fn scoped_thread_override_roundtrips_and_clamps_zero() {
        assert_eq!(current_scoped_threads(), None);
        {
            let _g1 = ScopedGuard::enter(Some(0));
            assert_eq!(current_scoped_threads(), Some(1));
            assert_eq!(active_rayon_threads(), 1);
            {
                let _g2 = ScopedGuard::enter(Some(3));
                assert_eq!(current_scoped_threads(), Some(3));
                assert_eq!(active_rayon_threads(), 3);
            }
            assert_eq!(current_scoped_threads(), Some(1));
            assert_eq!(active_rayon_threads(), 1);
        }
        assert_eq!(current_scoped_threads(), None);
    }

    #[test]
    fn run_with_threads_switches_active_pool_and_computes_correctly() {
        let sum_with = |n: Option<usize>| {
            run_with_threads(n, || {
                let active = rayon::current_num_threads();
                let total: usize = (1..=256).into_par_iter().sum();
                (active, total)
            })
        };

        let (n1, s1) = sum_with(Some(1));
        assert_eq!(n1, 1);
        assert_eq!(s1, 256 * 257 / 2);

        let (n2, s2) = sum_with(Some(2));
        assert_eq!(n2, 2);
        assert_eq!(s2, 256 * 257 / 2);

        let (n4, s4) = sum_with(Some(4));
        assert_eq!(n4, 4);
        assert_eq!(s4, 256 * 257 / 2);

        // Explicit argument overrides thread-local scope without mutating it.
        let _g = ScopedGuard::enter(Some(2));
        assert_eq!(active_rayon_threads(), 2);
        let (n3, s3) = sum_with(Some(3));
        assert_eq!(n3, 3);
        assert_eq!(s3, 256 * 257 / 2);
        assert_eq!(active_rayon_threads(), 2);
    }

    #[test]
    fn bounded_pool_cache_evicts_cleanly_without_unbounded_growth() {
        let cap = thread_pool_cache_size();
        for k in 1..=(cap + 3) {
            let observed = run_with_threads(Some(k), rayon::current_num_threads);
            assert_eq!(observed, k);
        }
        let guard = pool_cache().lock().unwrap_or_else(|e| e.into_inner());
        assert!(guard.len() <= cap);
    }

    #[test]
    fn panic_propagates_and_preserves_scoped_state() {
        let _g = ScopedGuard::enter(Some(2));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_with_threads(Some(3), || {
                panic!("boom inside scoped pool");
            });
        }));
        assert!(res.is_err());
        assert_eq!(current_scoped_threads(), Some(2));
        assert_eq!(active_rayon_threads(), 2);
    }
}

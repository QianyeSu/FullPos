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

static INITIAL_PID: OnceLock<u32> = OnceLock::new();

type PoolCacheEntry = (usize, Arc<rayon::ThreadPool>);
type PidPoolCache = (u32, VecDeque<PoolCacheEntry>);

static POOL_CACHE: OnceLock<Mutex<PidPoolCache>> = OnceLock::new();

thread_local! {
    static SCOPED_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
    /// `(pid, threads)` when executing inside a cached `get_or_build_pool(threads).install(...)`
    /// created in the current OS process.
    static LIVE_POOL: Cell<Option<(u32, usize)>> = const { Cell::new(None) };
}

#[inline]
fn initial_pid() -> u32 {
    *INITIAL_PID.get_or_init(std::process::id)
}

#[inline]
fn default_post_fork_threads() -> usize {
    if let Ok(raw) = std::env::var("RAYON_NUM_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n;
            }
        }
    }
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1)
}

#[inline]
fn live_pool_for_pid(pid: u32) -> Option<usize> {
    LIVE_POOL.with(|cell| match cell.get() {
        Some((live_pid, n)) if live_pid == pid => Some(n),
        _ => None,
    })
}

struct ScopedThreadsGuard {
    prev: Option<usize>,
}

impl ScopedThreadsGuard {
    #[inline]
    fn enter(n: Option<usize>) -> Self {
        Self {
            prev: set_scoped_threads(n),
        }
    }
}

impl Drop for ScopedThreadsGuard {
    #[inline]
    fn drop(&mut self) {
        set_scoped_threads(self.prev);
    }
}

struct LivePoolGuard {
    prev: Option<(u32, usize)>,
}

impl LivePoolGuard {
    #[inline]
    fn enter(pid: u32, threads: usize) -> Self {
        let prev = LIVE_POOL.with(|cell| cell.replace(Some((pid, threads))));
        Self { prev }
    }
}

impl Drop for LivePoolGuard {
    #[inline]
    fn drop(&mut self) {
        LIVE_POOL.with(|cell| cell.set(self.prev));
    }
}

#[inline]
fn evict_stale_pid_pools(guard: &mut PidPoolCache, pid: u32) {
    if guard.0 != pid {
        // Pre-fork Rayon pools own threads that no longer exist in a forked child;
        // dropping them would deadlock trying to join vanished OS threads.
        let stale = std::mem::take(&mut guard.1);
        std::mem::forget(stale);
        guard.0 = pid;
    }
}

fn pool_cache() -> &'static Mutex<PidPoolCache> {
    let _ = initial_pid();
    POOL_CACHE.get_or_init(|| {
        Mutex::new((
            std::process::id(),
            VecDeque::with_capacity(thread_pool_cache_size()),
        ))
    })
}

/// Evict oldest cached thread pools down to the current configured limit.
pub fn sync_pool_cache_limit() {
    if let Some(cache) = POOL_CACHE.get() {
        let pid = std::process::id();
        let cap = thread_pool_cache_size().max(1);
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        while guard.1.len() > cap {
            guard.1.pop_front();
        }
    }
}

/// Clear all cached scoped Rayon thread pools.
pub fn clear_pool_cache() {
    if let Some(cache) = POOL_CACHE.get() {
        let pid = std::process::id();
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        guard.1.clear();
    }
}

fn get_or_build_pool(
    num_threads: usize,
) -> std::result::Result<Arc<rayon::ThreadPool>, rayon::ThreadPoolBuildError> {
    let pid = std::process::id();
    let cache = pool_cache();
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        if let Some(pos) = guard.1.iter().position(|(n, _)| *n == num_threads) {
            if let Some(entry) = guard.1.remove(pos) {
                let pool = Arc::clone(&entry.1);
                guard.1.push_back(entry);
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
    evict_stale_pid_pools(&mut guard, pid);
    if let Some(pos) = guard.1.iter().position(|(n, _)| *n == num_threads) {
        if let Some(entry) = guard.1.remove(pos) {
            let existing = Arc::clone(&entry.1);
            guard.1.push_back(entry);
            return Ok(existing);
        }
    }
    let cap = thread_pool_cache_size().max(1);
    while guard.1.len() >= cap {
        guard.1.pop_front();
    }
    guard.1.push_back((num_threads, Arc::clone(&pool)));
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
/// `N` threads), returns `N`; otherwise returns the active process pool size
/// without touching a dead pre-fork global Rayon pool.
#[inline]
pub fn active_rayon_threads() -> usize {
    if let Some(n) = current_scoped_threads() {
        return n.max(1);
    }
    let pid = std::process::id();
    if let Some(n) = live_pool_for_pid(pid) {
        return n;
    }
    if rayon::current_thread_index().is_some() {
        return rayon::current_num_threads();
    }
    let init_pid = initial_pid();
    if pid != init_pid {
        return default_post_fork_threads();
    }
    rayon::current_num_threads()
}

/// Execute a type-erased closure once inside `target` scoped Rayon threads
/// (or directly on the current live pool when `None` or matching the active pool).
///
/// When `eff == 1`, executes `f()` directly inline on the calling OS thread with
/// `SCOPED_THREADS` set to `Some(1)` and zero Rayon pool locking or initialization.
/// In a forked child process (`std::process::id() != initial_pid`), dispatches
/// `target == None` onto a fresh post-fork cached pool so vanished pre-fork global
/// Rayon worker threads never deadlock.
#[inline(never)]
pub fn run_with_resolved_dyn(target: Option<usize>, f: &mut (dyn FnMut() + Send)) {
    let pid = std::process::id();
    let init_pid = initial_pid();
    let Some(n) = target else {
        if pid == init_pid
            || live_pool_for_pid(pid).is_some()
            || rayon::current_thread_index().is_some()
        {
            f();
            return;
        }
        let default_threads = default_post_fork_threads();
        if default_threads <= 1 {
            let _scoped = ScopedThreadsGuard::enter(Some(1));
            f();
            return;
        }
        match get_or_build_pool(default_threads) {
            Ok(pool) => pool.install(|| {
                let _scoped = ScopedThreadsGuard::enter(Some(default_threads));
                let _live = LivePoolGuard::enter(pid, default_threads);
                f();
            }),
            Err(_) => {
                let _scoped = ScopedThreadsGuard::enter(Some(1));
                f();
            }
        }
        return;
    };

    let eff = n.max(1);
    if eff == 1 {
        let _scoped = ScopedThreadsGuard::enter(Some(1));
        f();
        return;
    }
    if live_pool_for_pid(pid) == Some(eff) {
        let _scoped = ScopedThreadsGuard::enter(Some(eff));
        f();
        return;
    }
    if pid == init_pid && live_pool_for_pid(pid).is_none() && eff == rayon::current_num_threads() {
        let _scoped = ScopedThreadsGuard::enter(Some(eff));
        f();
        return;
    }
    match get_or_build_pool(eff) {
        Ok(pool) => pool.install(|| {
            let _scoped = ScopedThreadsGuard::enter(Some(eff));
            let _live = LivePoolGuard::enter(pid, eff);
            f();
        }),
        Err(_) => {
            let _scoped = ScopedThreadsGuard::enter(Some(1));
            f();
        }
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
                let active = active_rayon_threads();
                let total: usize = if crate::streaming::should_parallelize(usize::MAX) {
                    (1..=256).into_par_iter().sum()
                } else {
                    (1..=256).sum()
                };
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

        // Explicit eff == 1 runs inline on caller thread and restores outer scope.
        let caller_tid = std::thread::current().id();
        assert_eq!(
            run_with_threads(Some(1), || std::thread::current().id()),
            caller_tid
        );

        let (outer_tid, inner_active, inner_par, inner_tid) = run_with_threads(Some(3), || {
            let outer_tid = std::thread::current().id();
            let (inner_active, inner_par, inner_tid) = run_with_threads(Some(1), || {
                (
                    active_rayon_threads(),
                    crate::streaming::should_parallelize(usize::MAX),
                    std::thread::current().id(),
                )
            });
            (outer_tid, inner_active, inner_par, inner_tid)
        });
        assert_eq!(inner_active, 1);
        assert!(!inner_par);
        assert_eq!(inner_tid, outer_tid);
        assert_eq!(active_rayon_threads(), 2);
    }

    #[test]
    fn bounded_pool_cache_evicts_cleanly_without_unbounded_growth() {
        let cap = thread_pool_cache_size();
        for k in 1..=(cap + 3) {
            let observed = run_with_threads(Some(k), active_rayon_threads);
            assert_eq!(observed, k);
        }
        let guard = pool_cache().lock().unwrap_or_else(|e| e.into_inner());
        assert!(guard.1.len() <= cap);
    }

    #[test]
    fn stale_pid_cache_eviction_forgets_without_dropping_pools() {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        let before = Arc::strong_count(&pool);
        assert_eq!(before, 1);

        let mut cache: PidPoolCache = (0, VecDeque::new());
        cache.1.push_back((2, Arc::clone(&pool)));
        assert_eq!(Arc::strong_count(&pool), 2);

        evict_stale_pid_pools(&mut cache, 42);
        assert_eq!(cache.0, 42);
        assert!(cache.1.is_empty());
        // `std::mem::forget` kept the Arc refcount at 2 instead of dropping/joining the pool.
        assert_eq!(Arc::strong_count(&pool), 2);

        // Same-PID call is a no-op.
        evict_stale_pid_pools(&mut cache, 42);
        assert_eq!(cache.0, 42);

        // Rebalance the intentionally leaked Arc count in this synthetic test before dropping `pool`.
        // SAFETY: `Arc::clone(&pool)` above incremented the strong count for `cache` which was forgotten.
        unsafe {
            Arc::decrement_strong_count(Arc::as_ptr(&pool));
        }
        assert_eq!(Arc::strong_count(&pool), 1);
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

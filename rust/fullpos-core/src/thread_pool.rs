//! Bounded, cached scoped Rayon thread-pool control.
//!
//! Allows callers to execute Rayon-parallel FullPos kernels with a temporary
//! thread count `N` (either explicitly via [`run_with_threads`] or scoped on
//! the calling OS thread via [`set_scoped_threads`]) without mutating the
//! process-wide global Rayon thread pool or spawning new threads per call.

use std::cell::Cell;
use std::collections::VecDeque;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::runtime_config::thread_pool_cache_size;

static INITIAL_PID: OnceLock<u32> = OnceLock::new();

struct PoolEntry {
    num_threads: usize,
    pool: Arc<rayon::ThreadPool>,
    active_leases: usize,
    evict_on_return: bool,
}

struct PidPoolCache {
    pid: u32,
    entries: VecDeque<PoolEntry>,
    pending_sizes: Vec<usize>,
    leased_threads: usize,
}

impl PidPoolCache {
    fn new(pid: u32, cap: usize) -> Self {
        Self {
            pid,
            entries: VecDeque::with_capacity(cap),
            pending_sizes: Vec::new(),
            leased_threads: 0,
        }
    }

    fn evict_idle_down_to(
        &mut self,
        max_entries: usize,
        to_drop: &mut Vec<Arc<rayon::ThreadPool>>,
    ) {
        while self.entries.len() > max_entries {
            if let Some(pos) = self.entries.iter().position(|e| e.active_leases == 0) {
                if let Some(entry) = self.entries.remove(pos) {
                    to_drop.push(entry.pool);
                }
            } else {
                break;
            }
        }
    }
}

static POOL_CACHE: OnceLock<(Mutex<PidPoolCache>, Condvar)> = OnceLock::new();

thread_local! {
    static SCOPED_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
    /// `(pid, threads)` when executing inside a leased `lease_pool(threads)`
    /// created in the current OS process.
    static LIVE_POOL: Cell<Option<(u32, usize)>> = const { Cell::new(None) };
}

#[inline]
fn initial_pid() -> u32 {
    *INITIAL_PID.get_or_init(std::process::id)
}

#[inline]
fn host_cpu_budget() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1)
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
    host_cpu_budget()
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
    if guard.pid != pid {
        // Pre-fork Rayon pools own threads that no longer exist in a forked child;
        // dropping them would deadlock trying to join vanished OS threads.
        let stale = std::mem::take(&mut guard.entries);
        std::mem::forget(stale);
        guard.pending_sizes.clear();
        guard.leased_threads = 0;
        guard.pid = pid;
    }
}

fn pool_cache() -> &'static (Mutex<PidPoolCache>, Condvar) {
    let _ = initial_pid();
    POOL_CACHE.get_or_init(|| {
        (
            Mutex::new(PidPoolCache::new(
                std::process::id(),
                thread_pool_cache_size(),
            )),
            Condvar::new(),
        )
    })
}

/// RAII guard returning a leased Rayon pool back to [`POOL_CACHE`] on drop or panic.
struct PoolLease {
    pid: u32,
    pool: ManuallyDrop<Arc<rayon::ThreadPool>>,
}

impl PoolLease {
    #[inline]
    fn new(pid: u32, pool: Arc<rayon::ThreadPool>) -> Self {
        Self {
            pid,
            pool: ManuallyDrop::new(pool),
        }
    }

    #[inline]
    fn pool(&self) -> &rayon::ThreadPool {
        &self.pool
    }
}

impl Drop for PoolLease {
    fn drop(&mut self) {
        // SAFETY: `self.pool` is initialized in `PoolLease::new` and taken once here in `Drop`.
        let pool = unsafe { ManuallyDrop::take(&mut self.pool) };
        let current_pid = std::process::id();
        if current_pid != self.pid {
            // Never drop/join a pre-fork Rayon thread pool in a forked child process.
            std::mem::forget(pool);
            return;
        }
        let mut to_drop: Vec<Arc<rayon::ThreadPool>> = Vec::new();
        if let Some((lock, cvar)) = POOL_CACHE.get() {
            let cap = thread_pool_cache_size().max(1);
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            evict_stale_pid_pools(&mut guard, current_pid);
            if let Some(pos) = guard
                .entries
                .iter()
                .position(|entry| Arc::ptr_eq(&entry.pool, &pool))
            {
                if let Some(mut entry) = guard.entries.remove(pos) {
                    entry.active_leases = entry.active_leases.saturating_sub(1);
                    if entry.active_leases == 0 {
                        guard.leased_threads =
                            guard.leased_threads.saturating_sub(entry.num_threads);
                        if entry.evict_on_return {
                            to_drop.push(entry.pool);
                        } else {
                            guard.entries.push_back(entry);
                            guard.evict_idle_down_to(cap, &mut to_drop);
                        }
                    } else {
                        guard.entries.push_back(entry);
                    }
                }
            }
            if !guard.pending_sizes.is_empty() {
                cvar.notify_all();
            }
        }
        drop(to_drop);
        drop(pool);
    }
}

/// RAII guard rolling back a pending pool build reservation on error or panic.
struct PendingBuildGuard {
    pid: u32,
    num_threads: usize,
    armed: bool,
}

impl PendingBuildGuard {
    #[inline]
    fn new(pid: u32, num_threads: usize) -> Self {
        Self {
            pid,
            num_threads,
            armed: true,
        }
    }

    #[inline]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingBuildGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some((lock, cvar)) = POOL_CACHE.get() {
            let current_pid = std::process::id();
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.pid == current_pid && current_pid == self.pid {
                if let Some(pos) = guard
                    .pending_sizes
                    .iter()
                    .position(|&n| n == self.num_threads)
                {
                    guard.pending_sizes.swap_remove(pos);
                }
                guard.leased_threads = guard.leased_threads.saturating_sub(self.num_threads);
            } else {
                evict_stale_pid_pools(&mut guard, current_pid);
            }
            cvar.notify_all();
        }
    }
}

/// Evict oldest idle cached thread pools down to the current configured limit.
pub fn sync_pool_cache_limit() {
    let mut to_drop: Vec<Arc<rayon::ThreadPool>> = Vec::new();
    if let Some((lock, _)) = POOL_CACHE.get() {
        let pid = std::process::id();
        let cap = thread_pool_cache_size().max(1);
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        guard.evict_idle_down_to(cap, &mut to_drop);
    }
    drop(to_drop);
}

/// Clear all idle cached scoped Rayon thread pools and mark active ones for eviction on return.
pub fn clear_pool_cache() {
    let mut to_drop: Vec<Arc<rayon::ThreadPool>> = Vec::new();
    if let Some((lock, _)) = POOL_CACHE.get() {
        let pid = std::process::id();
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        let mut remaining = VecDeque::with_capacity(guard.entries.len());
        while let Some(mut entry) = guard.entries.pop_front() {
            if entry.active_leases == 0 {
                to_drop.push(entry.pool);
            } else {
                entry.evict_on_return = true;
                remaining.push_back(entry);
            }
        }
        guard.entries = remaining;
    }
    drop(to_drop);
}

fn build_and_register_pool(
    pid: u32,
    num_threads: usize,
) -> std::result::Result<PoolLease, rayon::ThreadPoolBuildError> {
    let mut pending = PendingBuildGuard::new(pid, num_threads);

    // Construct outside the cache mutex so concurrent callers do not stall.
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?,
    );

    let (lock, cvar) = pool_cache();
    let mut to_drop: Vec<Arc<rayon::ThreadPool>> = Vec::new();
    let lease = {
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let current_pid = std::process::id();
        let forked = guard.pid != current_pid || current_pid != pid;
        evict_stale_pid_pools(&mut guard, current_pid);
        pending.disarm();
        if forked {
            guard.leased_threads = guard.leased_threads.saturating_add(num_threads);
        } else if let Some(pos) = guard.pending_sizes.iter().position(|&n| n == num_threads) {
            guard.pending_sizes.swap_remove(pos);
        }

        let cap = thread_pool_cache_size().max(1);
        guard.evict_idle_down_to(cap.saturating_sub(1), &mut to_drop);
        let evict_on_return = guard.entries.len() >= cap;
        guard.entries.push_back(PoolEntry {
            num_threads,
            pool: Arc::clone(&pool),
            active_leases: 1,
            evict_on_return,
        });
        cvar.notify_all();
        PoolLease::new(current_pid, pool)
    };
    drop(to_drop);
    Ok(lease)
}

fn lease_pool(num_threads: usize) -> std::result::Result<PoolLease, rayon::ThreadPoolBuildError> {
    let pid = std::process::id();
    let (lock, cvar) = pool_cache();
    let mut budget_cache: Option<usize> = None;

    loop {
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        evict_stale_pid_pools(&mut guard, pid);
        let cap = thread_pool_cache_size().max(1);

        // 1. Checkout an idle cached pool of size `num_threads` (prefer MRU).
        if let Some(pos) = guard.entries.iter().rposition(|entry| {
            entry.num_threads == num_threads && entry.active_leases == 0 && !entry.evict_on_return
        }) {
            if let Some(mut entry) = guard.entries.remove(pos) {
                entry.active_leases = 1;
                let pool = Arc::clone(&entry.pool);
                guard.leased_threads = guard.leased_threads.saturating_add(num_threads);
                guard.entries.push_back(entry);
                return Ok(PoolLease::new(pid, pool));
            }
        }

        // 2. Build a new pool if within both the host CPU budget and `thread_pool_cache_size`.
        let budget = match budget_cache {
            Some(b) => b,
            None => {
                // Query the OS CPU budget outside the cache mutex before re-checking Step 1.
                drop(guard);
                let b = host_cpu_budget();
                budget_cache = Some(b);
                continue;
            }
        };
        let active_entries = guard
            .entries
            .iter()
            .filter(|entry| entry.active_leases > 0)
            .count();
        let active_or_pending = active_entries.saturating_add(guard.pending_sizes.len());
        let within_cpu_budget = guard.leased_threads.saturating_add(num_threads) <= budget;
        let within_cache_cap = active_or_pending < cap;

        if within_cpu_budget && within_cache_cap {
            guard.leased_threads = guard.leased_threads.saturating_add(num_threads);
            guard.pending_sizes.push(num_threads);
            drop(guard);
            return build_and_register_pool(pid, num_threads);
        }

        // 3. Budget or cache cap saturated: share the least-loaded active pool of size `num_threads`.
        if let Some(pos) = guard
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.num_threads == num_threads && entry.active_leases > 0)
            .min_by_key(|(_, entry)| entry.active_leases)
            .map(|(idx, _)| idx)
        {
            if let Some(entry) = guard.entries.get_mut(pos) {
                entry.active_leases = entry.active_leases.saturating_add(1);
                let pool = Arc::clone(&entry.pool);
                return Ok(PoolLease::new(pid, pool));
            }
        }

        // 4. Another thread is currently constructing a pool of this size; wait to avoid overshoot.
        if guard.pending_sizes.contains(&num_threads) {
            let _guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            continue;
        }

        // 5. No idle, active, or pending pool of size `num_threads` exists (e.g. `num_threads > budget`
        // or all active pools have other sizes). Build one to honor the caller's requested size.
        guard.leased_threads = guard.leased_threads.saturating_add(num_threads);
        guard.pending_sizes.push(num_threads);
        drop(guard);
        return build_and_register_pool(pid, num_threads);
    }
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
        match lease_pool(default_threads) {
            Ok(lease) => lease.pool().install(|| {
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
    match lease_pool(eff) {
        Ok(lease) => lease.pool().install(|| {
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
        let _serial = TEST_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    static TEST_CACHE_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn bounded_pool_cache_evicts_cleanly_without_unbounded_growth() {
        let _serial = TEST_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_pool_cache();
        let cap = thread_pool_cache_size();
        for k in 1..=(cap + 3) {
            let observed = run_with_threads(Some(k), active_rayon_threads);
            assert_eq!(observed, k);
        }
        let (lock, _) = pool_cache();
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        assert!(guard.entries.len() <= cap);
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

        let mut cache = PidPoolCache::new(0, 4);
        cache.entries.push_back(PoolEntry {
            num_threads: 2,
            pool: Arc::clone(&pool),
            active_leases: 1,
            evict_on_return: false,
        });
        cache.leased_threads = 2;
        assert_eq!(Arc::strong_count(&pool), 2);

        evict_stale_pid_pools(&mut cache, 42);
        assert_eq!(cache.pid, 42);
        assert!(cache.entries.is_empty());
        assert_eq!(cache.leased_threads, 0);
        // `std::mem::forget` kept the Arc refcount at 2 instead of dropping/joining the pool.
        assert_eq!(Arc::strong_count(&pool), 2);

        // Same-PID call is a no-op.
        evict_stale_pid_pools(&mut cache, 42);
        assert_eq!(cache.pid, 42);

        // Rebalance the intentionally leaked Arc count in this synthetic test before dropping `pool`.
        // SAFETY: `Arc::clone(&pool)` above incremented the strong count for `cache` which was forgotten.
        unsafe {
            Arc::decrement_strong_count(Arc::as_ptr(&pool));
        }
        assert_eq!(Arc::strong_count(&pool), 1);
    }

    #[test]
    fn panic_propagates_and_preserves_scoped_state() {
        let _serial = TEST_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    #[test]
    fn concurrent_pool_leases_respect_cpu_budget_and_return_cleanly() {
        let _serial = TEST_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_pool_cache();
        let budget = host_cpu_budget();
        let cap = thread_pool_cache_size().max(1);
        let k = 2usize;
        let expected_max_distinct = (budget / k).clamp(1, cap);
        let callers = expected_max_distinct + 2;

        // Hold `callers` simultaneous leases and inspect their underlying pool pointers.
        let mut leases = Vec::with_capacity(callers);
        for _ in 0..callers {
            leases.push(lease_pool(k).unwrap());
        }

        let mut distinct_ptrs: Vec<*const rayon::ThreadPool> = leases
            .iter()
            .map(|lease| lease.pool() as *const rayon::ThreadPool)
            .collect();
        distinct_ptrs.sort_unstable();
        distinct_ptrs.dedup();
        assert_eq!(distinct_ptrs.len(), expected_max_distinct);

        {
            let (lock, _) = pool_cache();
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let active_for_k: usize = guard
                .entries
                .iter()
                .filter(|e| e.num_threads == k && e.active_leases > 0)
                .count();
            assert_eq!(active_for_k, expected_max_distinct);
            let total_leases_for_k: usize = guard
                .entries
                .iter()
                .filter(|e| e.num_threads == k)
                .map(|e| e.active_leases)
                .sum();
            assert_eq!(total_leases_for_k, callers);
            assert_eq!(guard.leased_threads, expected_max_distinct * k);
        }

        // Release all leases and confirm they return cleanly and are reused on next checkout.
        drop(leases);

        {
            let (lock, _) = pool_cache();
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(guard.leased_threads, 0);
        }

        let reused = lease_pool(k).unwrap();
        let reused_ptr = reused.pool() as *const rayon::ThreadPool;
        assert!(distinct_ptrs.contains(&reused_ptr));
        drop(reused);
    }

    #[test]
    fn concurrent_threads_lease_distinct_pools_and_recover_from_panic() {
        let _serial = TEST_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_pool_cache();
        let budget = host_cpu_budget();
        let cap = thread_pool_cache_size().max(1);
        let k = 2usize;
        let expected_distinct = (budget / k).clamp(1, cap);

        let barrier = Arc::new(std::sync::Barrier::new(expected_distinct));
        let mut handles = Vec::with_capacity(expected_distinct);
        for idx in 0..expected_distinct {
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_with_threads(Some(k), || {
                        assert_eq!(active_rayon_threads(), k);
                        let worker_tid = std::thread::current().id();
                        b.wait();
                        if idx == 0 {
                            panic!("intentional panic inside leased pool");
                        }
                        worker_tid
                    })
                }));
                if idx == 0 {
                    assert!(res.is_err());
                    None
                } else {
                    Some(res.unwrap())
                }
            }));
        }

        let mut observed_tids = std::collections::HashSet::new();
        for h in handles {
            if let Some(tid) = h.join().unwrap() {
                observed_tids.insert(tid);
            }
        }
        assert_eq!(observed_tids.len(), expected_distinct.saturating_sub(1));

        // Verify a subsequent lease works cleanly after the panic unwound.
        let active = run_with_threads(Some(k), active_rayon_threads);
        assert_eq!(active, k);
    }
}

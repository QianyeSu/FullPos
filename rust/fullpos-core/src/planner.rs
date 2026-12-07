//! Cross-platform OS/cgroup/HPC memory probe and overflow-safe `u128`
//! dynamic streaming/rechunking planner.
//!
//! Provides:
//! - [`probe_system_memory`] / [`SystemMemoryInfo`]: Zero-subprocess memory
//!   and process RSS introspection across Linux (`/proc/meminfo`, nested
//!   cgroup v2/v1, Slurm/PBS limits, `/proc/self/status`), macOS (`libSystem`
//!   `sysctlbyname`, `host_statistics64`, `task_info`), Windows (`kernel32`
//!   `GlobalMemoryStatusEx`, `K32GetProcessMemoryInfo`), and conservative
//!   fallback targets.
//! - [`consolidate_chunks`], [`multistage_rechunking_plan`],
//!   [`plan_streaming_rechunk`], and [`adjust_batch_window`]: Overflow-safe
//!   `u128` planning for aligned single-pass streaming, zero-temp Zarr v3
//!   sharding, two-stage out-of-core rechunking, and closed-loop RSS control.

use crate::{FullposError, Result};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const MIB_128: u128 = 1024 * 1024;

/// Conservative fallback memory values used when OS introspection is unavailable.
const FALLBACK_TOTAL_BYTES: u64 = 2 * GIB;
const FALLBACK_AVAILABLE_BYTES: u64 = 512 * MIB;
const FALLBACK_RSS_BYTES: u64 = 64 * MIB;

/// Snapshot of host/container/scheduler memory availability and process RSS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemMemoryInfo {
    /// Total physical (or cgroup/scheduler-capped) memory in bytes.
    pub total_bytes: u64,
    /// Swap-safe available memory in bytes.
    pub available_bytes: u64,
    /// Current process resident set size (`VmRSS` / `resident_size` / `WorkingSetSize`) in bytes.
    pub process_rss_bytes: u64,
    /// Effective cgroup memory limit in bytes, if constrained by cgroup v1/v2.
    pub cgroup_limit_bytes: Option<u64>,
    /// Current cgroup memory usage in bytes, if available.
    pub cgroup_usage_bytes: Option<u64>,
    /// Effective HPC scheduler memory ceiling (`SLURM_*` / `PBS_VMEM`) in bytes.
    pub scheduler_limit_bytes: Option<u64>,
    /// Effective logical CPU concurrency (`RAYON_NUM_THREADS`, `SLURM_CPUS_PER_TASK`, or hardware).
    pub logical_cpus: usize,
    /// Identifier of the primary binding memory probe source.
    pub probe_source: String,
}

/// Single cgroup hierarchy level sample (used for deterministic nested cgroup testing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupLevelSample {
    pub limit_bytes: Option<u64>,
    pub high_bytes: Option<u64>,
    pub usage_bytes: Option<u64>,
}

/// One stage of a multi-stage out-of-core rechunking plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RechunkStage {
    pub read_chunks: Vec<u64>,
    pub write_chunks: Vec<u64>,
    pub working_set_bytes: u128,
    pub io_ops: u128,
}

/// Complete multi-stage rechunking plan minimizing total read+write chunk I/O within budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiStageRechunkPlan {
    pub stages: Vec<RechunkStage>,
    pub total_io_ops: u128,
    pub peak_working_set_bytes: u128,
}

/// Dynamic streaming and Zarr v3 sharding / spill execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingRechunkPlan {
    pub probe_source: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub process_rss_bytes: u64,
    pub budget_bytes: u128,
    pub pareto_cap_bytes: u128,
    pub per_plane_bytes: u128,
    pub logical_cpus: usize,
    pub strategy: String,
    pub batch_sizes: Vec<u64>,
    pub read_chunks: Vec<u64>,
    pub write_chunks: Vec<u64>,
    pub shard_chunks: Option<Vec<u64>>,
    pub temp_stages: Vec<RechunkStage>,
    pub estimated_working_set_bytes: u128,
    pub total_io_ops: u128,
}

/// Result of closed-loop runtime RSS governor adjustment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedBatchWindow {
    pub next_batch: Vec<u64>,
    pub action: String,
    pub rss_delta_bytes: u64,
    pub effective_budget_bytes: u128,
}

/// Parse effective CPU concurrency from environment strings and hardware count.
pub fn parse_parallelism(
    rayon_threads: Option<&str>,
    slurm_cpus: Option<&str>,
    pbs_ncpus: Option<&str>,
    hw_cpus: usize,
) -> usize {
    for raw in [rayon_threads, slurm_cpus, pbs_ncpus].into_iter().flatten() {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    hw_cpus.max(1)
}

/// Determine effective CPU concurrency from `RAYON_NUM_THREADS`,
/// `SLURM_CPUS_PER_TASK`, `PBS_NCPUS`, and `std::thread::available_parallelism`.
pub fn effective_parallelism() -> usize {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
    let slurm_env = std::env::var("SLURM_CPUS_PER_TASK").ok();
    let pbs_env = std::env::var("PBS_NCPUS").ok();
    parse_parallelism(
        rayon_env.as_deref(),
        slurm_env.as_deref(),
        pbs_env.as_deref(),
        hw,
    )
}

/// Parse `/proc/meminfo` text into `(total_bytes, available_bytes)`.
///
/// Uses `MemAvailable` when present; falls back to `MemFree + Buffers + Cached`
/// on older kernels.
pub fn parse_proc_meminfo(content: &str) -> Option<(u64, u64)> {
    let mut mem_total: Option<u64> = None;
    let mut mem_available: Option<u64> = None;
    let mut mem_free: Option<u64> = None;
    let mut buffers: Option<u64> = None;
    let mut cached: Option<u64> = None;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(kb) = val_str.parse::<u64>() else {
            continue;
        };
        let bytes = kb.saturating_mul(1024);
        match key {
            "MemTotal:" => mem_total = Some(bytes),
            "MemAvailable:" => mem_available = Some(bytes),
            "MemFree:" => mem_free = Some(bytes),
            "Buffers:" => buffers = Some(bytes),
            "Cached:" => cached = Some(bytes),
            _ => {}
        }
    }

    let total = mem_total.filter(|&v| v > 0)?;
    let avail = match mem_available {
        Some(ma) => ma,
        None => {
            if mem_free.is_none() && buffers.is_none() && cached.is_none() {
                return None;
            }
            mem_free
                .unwrap_or(0)
                .saturating_add(buffers.unwrap_or(0))
                .saturating_add(cached.unwrap_or(0))
        }
    };
    Some((total, avail.min(total)))
}

/// Parse `/proc/self/status` for `VmRSS` in bytes.
pub fn parse_proc_self_status_rss(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let mut parts = rest.split_whitespace();
            if let Some(val_str) = parts.next() {
                if let Ok(kb) = val_str.parse::<u64>() {
                    return Some(kb.saturating_mul(1024));
                }
            }
        }
    }
    None
}

/// Parse `/proc/self/cgroup` into `(cgroup_v2_rel_path, cgroup_v1_memory_rel_path)`.
pub fn parse_proc_self_cgroup(content: &str) -> (Option<String>, Option<String>) {
    let mut v2_path: Option<String> = None;
    let mut v1_mem_path: Option<String> = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() && v2_path.is_none() {
            v2_path = Some(path.trim().to_string());
        } else if controllers.split(',').any(|c| c == "memory") && v1_mem_path.is_none() {
            v1_mem_path = Some(path.trim().to_string());
        }
    }
    (v2_path, v1_mem_path)
}

/// Parse a cgroup v2 memory control file (`memory.max`, `memory.high`, or `memory.current`).
pub fn parse_cgroup_v2_value(content: &str) -> Option<u64> {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parse a cgroup v1 `memory.limit_in_bytes` value, filtering kernel unlimited sentinels.
pub fn parse_cgroup_v1_limit(content: &str, host_total: u64) -> Option<u64> {
    let val = content.trim().parse::<u64>().ok()?;
    // Linux cgroup v1 uses ~PAGE_COUNTER_MAX (~2^63 - 4096) for unlimited.
    if val == 0 || val >= (1u64 << 58) {
        return None;
    }
    if host_total > 0 && val > host_total.saturating_mul(2) {
        return None;
    }
    Some(val)
}

/// Aggregate nested cgroup ancestor samples into `(limit_bytes, usage_bytes, avail_bytes)`.
pub fn resolve_nested_cgroup_limits(
    levels: &[CgroupLevelSample],
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mut tightest_limit: Option<u64> = None;
    let mut tightest_avail: Option<u64> = None;
    let mut corresponding_usage: Option<u64> = None;
    let mut fallback_leaf_usage: Option<u64> = None;

    for sample in levels {
        if sample.usage_bytes.is_some() {
            fallback_leaf_usage = sample.usage_bytes;
        }
        let eff_limit = match (sample.limit_bytes, sample.high_bytes) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some(lim) = eff_limit.filter(|&v| v > 0) else {
            continue;
        };
        tightest_limit = Some(match tightest_limit {
            Some(prev) => prev.min(lim),
            None => lim,
        });
        if let Some(usage) = sample.usage_bytes {
            let headroom = lim.saturating_sub(usage);
            let replace = match tightest_avail {
                Some(prev) => headroom < prev,
                None => true,
            };
            if replace {
                tightest_avail = Some(headroom);
                corresponding_usage = Some(usage);
            }
        }
    }

    (
        tightest_limit,
        corresponding_usage.or(fallback_leaf_usage),
        tightest_avail,
    )
}

/// Parse a memory limit string such as `"4096"`, `"16GB"`, `"512MiB"`, or `"1048576K"`.
pub fn parse_memory_size_string(raw: &str, default_mib: bool) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let split_idx = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_raw) = s.split_at(split_idx);
    if num_str.is_empty() {
        return None;
    }
    let unit = unit_raw.trim().to_ascii_lowercase();
    let mult: u128 = match unit.as_str() {
        "" => {
            if default_mib {
                MIB as u128
            } else {
                1
            }
        }
        "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => MIB as u128,
        "g" | "gb" | "gib" => GIB as u128,
        "t" | "tb" | "tib" => (GIB as u128) * 1024,
        _ => return None,
    };

    if let Ok(int_val) = num_str.parse::<u128>() {
        if int_val == 0 {
            return None;
        }
        let bytes = int_val.saturating_mul(mult).min(u64::MAX as u128) as u64;
        return Some(bytes);
    }

    let float_val = num_str.parse::<f64>().ok()?;
    if !float_val.is_finite() || float_val <= 0.0 {
        return None;
    }
    let bytes_f = (float_val * (mult as f64)).floor();
    if !bytes_f.is_finite() || bytes_f < 1.0 {
        return None;
    }
    Some(bytes_f.min(u64::MAX as f64) as u64)
}

/// Resolve HPC batch scheduler memory limits (`SLURM_MEM_PER_NODE`, `SLURM_MEM_PER_CPU`, `PBS_VMEM`).
pub fn parse_hpc_memory_limit(
    slurm_mem_per_node: Option<&str>,
    slurm_mem_per_cpu: Option<&str>,
    slurm_cpus: Option<&str>,
    pbs_vmem: Option<&str>,
    logical_cpus: usize,
) -> Option<(u64, &'static str)> {
    let mut best: Option<(u64, &'static str)> = None;

    if let Some(raw) = slurm_mem_per_node {
        if let Some(bytes) = parse_memory_size_string(raw, true) {
            best = Some((bytes, "linux_slurm"));
        }
    }

    if let Some(raw) = slurm_mem_per_cpu {
        if let Some(per_cpu) = parse_memory_size_string(raw, true) {
            let cpus = slurm_cpus
                .and_then(|s| s.trim().parse::<u64>().ok())
                .filter(|&c| c > 0)
                .unwrap_or(logical_cpus.max(1) as u64);
            let total = per_cpu.saturating_mul(cpus);
            best = Some(match best {
                Some((prev, prev_src)) if prev <= total => (prev, prev_src),
                _ => (total, "linux_slurm"),
            });
        }
    }

    if let Some(raw) = pbs_vmem {
        if let Some(bytes) = parse_memory_size_string(raw, false) {
            best = Some(match best {
                Some((prev, prev_src)) if prev <= bytes => (prev, prev_src),
                _ => (bytes, "linux_pbs"),
            });
        }
    }

    best
}

#[cfg(target_os = "linux")]
fn probe_linux_cgroup_fs(
    root: &std::path::Path,
    rel_path: &str,
    is_v2: bool,
    host_total: u64,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mut dirs = vec![root.to_path_buf()];
    let mut cur = root.to_path_buf();
    for seg in rel_path.trim_start_matches('/').split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            continue;
        }
        cur.push(seg);
        dirs.push(cur.clone());
    }

    let mut samples = Vec::with_capacity(dirs.len());
    for dir in dirs {
        if is_v2 {
            let max_v = std::fs::read_to_string(dir.join("memory.max"))
                .ok()
                .and_then(|s| parse_cgroup_v2_value(&s))
                .filter(|&v| v > 0);
            let high_v = std::fs::read_to_string(dir.join("memory.high"))
                .ok()
                .and_then(|s| parse_cgroup_v2_value(&s))
                .filter(|&v| v > 0);
            let cur_v = std::fs::read_to_string(dir.join("memory.current"))
                .ok()
                .and_then(|s| parse_cgroup_v2_value(&s));
            samples.push(CgroupLevelSample {
                limit_bytes: max_v,
                high_bytes: high_v,
                usage_bytes: cur_v,
            });
        } else {
            let lim_v = std::fs::read_to_string(dir.join("memory.limit_in_bytes"))
                .ok()
                .and_then(|s| parse_cgroup_v1_limit(&s, host_total));
            let cur_v = std::fs::read_to_string(dir.join("memory.usage_in_bytes"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            samples.push(CgroupLevelSample {
                limit_bytes: lim_v,
                high_bytes: None,
                usage_bytes: cur_v,
            });
        }
    }

    resolve_nested_cgroup_limits(&samples)
}

#[cfg(target_os = "linux")]
fn probe_system_memory_impl() -> SystemMemoryInfo {
    let logical_cpus = effective_parallelism();
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    let Some((host_total, host_avail)) = meminfo.as_deref().and_then(parse_proc_meminfo) else {
        return fallback_memory_info(logical_cpus);
    };

    let process_rss_bytes = std::fs::read_to_string("/proc/self/status")
        .ok()
        .as_deref()
        .and_then(parse_proc_self_status_rss)
        .unwrap_or(0);

    let cgroup_text = std::fs::read_to_string("/proc/self/cgroup").ok();
    let (v2_rel, v1_rel) = cgroup_text
        .as_deref()
        .map(parse_proc_self_cgroup)
        .unwrap_or((None, None));

    let mut cgroup_limit_bytes: Option<u64> = None;
    let mut cgroup_usage_bytes: Option<u64> = None;
    let mut cgroup_avail: Option<u64> = None;
    let mut cgroup_source = "linux_proc_meminfo";

    if let Some(rel) = v2_rel {
        let v2_root = std::path::Path::new("/sys/fs/cgroup");
        if v2_root.join("cgroup.controllers").exists() || v2_root.join("memory.current").exists() {
            let (lim, use_b, avail_b) = probe_linux_cgroup_fs(v2_root, &rel, true, host_total);
            if lim.is_some() {
                cgroup_limit_bytes = lim;
                cgroup_usage_bytes = use_b;
                cgroup_avail = avail_b;
                cgroup_source = "linux_cgroup_v2";
            }
        }
    }
    if cgroup_limit_bytes.is_none() {
        if let Some(rel) = v1_rel {
            let v1_root = std::path::Path::new("/sys/fs/cgroup/memory");
            if v1_root.exists() {
                let (lim, use_b, avail_b) = probe_linux_cgroup_fs(v1_root, &rel, false, host_total);
                if lim.is_some() {
                    cgroup_limit_bytes = lim;
                    cgroup_usage_bytes = use_b;
                    cgroup_avail = avail_b;
                    cgroup_source = "linux_cgroup_v1";
                }
            }
        }
    }

    let slurm_node = std::env::var("SLURM_MEM_PER_NODE").ok();
    let slurm_cpu = std::env::var("SLURM_MEM_PER_CPU").ok();
    let slurm_cpus = std::env::var("SLURM_CPUS_PER_TASK")
        .ok()
        .or_else(|| std::env::var("SLURM_CPUS_ON_NODE").ok());
    let pbs_vmem = std::env::var("PBS_VMEM")
        .ok()
        .or_else(|| std::env::var("PBS_RESC_MEM").ok());
    let sched = parse_hpc_memory_limit(
        slurm_node.as_deref(),
        slurm_cpu.as_deref(),
        slurm_cpus.as_deref(),
        pbs_vmem.as_deref(),
        logical_cpus,
    );

    let mut total_bytes = host_total;
    let mut available_bytes = host_avail;
    let mut probe_source = "linux_proc_meminfo".to_string();

    if let Some(cg_lim) = cgroup_limit_bytes {
        total_bytes = total_bytes.min(cg_lim);
        if let Some(cg_av) = cgroup_avail {
            if cg_av < available_bytes {
                available_bytes = cg_av;
                probe_source = cgroup_source.to_string();
            }
        } else {
            let est_av = cg_lim.saturating_sub(process_rss_bytes);
            if est_av < available_bytes {
                available_bytes = est_av;
                probe_source = cgroup_source.to_string();
            }
        }
    }

    let scheduler_limit_bytes = sched.map(|(lim, _)| lim);
    if let Some((sched_lim, sched_src)) = sched {
        total_bytes = total_bytes.min(sched_lim);
        let sched_avail = sched_lim.saturating_sub(process_rss_bytes);
        if sched_avail < available_bytes {
            available_bytes = sched_avail;
            probe_source = sched_src.to_string();
        }
    }

    available_bytes = available_bytes.min(total_bytes);

    SystemMemoryInfo {
        total_bytes,
        available_bytes,
        process_rss_bytes,
        cgroup_limit_bytes,
        cgroup_usage_bytes,
        scheduler_limit_bytes,
        logical_cpus,
        probe_source,
    }
}

#[cfg(target_os = "macos")]
mod macos_probe {
    use super::{effective_parallelism, fallback_memory_info, SystemMemoryInfo};
    use core::ffi::{c_char, c_void};

    const HOST_VM_INFO64: i32 = 4;
    const MACH_TASK_BASIC_INFO: i32 = 20;

    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTimeValue {
        seconds: i32,
        microseconds: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: MachTimeValue,
        system_time: MachTimeValue,
        policy: i32,
        suspend_count: i32,
    }

    const _: () = assert!(core::mem::size_of::<VmStatistics64Rev1>() == 152);
    const _: () = assert!(core::mem::size_of::<MachTaskBasicInfo>() == 48);

    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host: u32,
            flavor: i32,
            host_info64_out: *mut i32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: i32,
            task_info_out: *mut i32,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    pub fn probe() -> SystemMemoryInfo {
        let logical_cpus = effective_parallelism();

        let mut total_bytes: u64 = 0;
        let mut size = core::mem::size_of::<u64>();
        let sysctl_ok = unsafe {
            sysctlbyname(
                b"hw.memsize\0".as_ptr().cast::<c_char>(),
                (&mut total_bytes as *mut u64).cast::<c_void>(),
                &mut size,
                core::ptr::null(),
                0,
            ) == 0
        };
        if !sysctl_ok || total_bytes == 0 {
            return fallback_memory_info(logical_cpus);
        }

        let host = unsafe { mach_host_self() };
        let mut page_size: usize = 0;
        let page_ok = unsafe { host_page_size(host, &mut page_size) == 0 };
        if !page_ok || page_size == 0 {
            page_size = 4096;
        }

        let mut vm_stat = VmStatistics64Rev1::default();
        let mut vm_count =
            (core::mem::size_of::<VmStatistics64Rev1>() / core::mem::size_of::<i32>()) as u32;
        let vm_ok = unsafe {
            host_statistics64(
                host,
                HOST_VM_INFO64,
                (&mut vm_stat as *mut VmStatistics64Rev1).cast::<i32>(),
                &mut vm_count,
            ) == 0
        };

        let available_bytes = if vm_ok {
            let ps = page_size as u64;
            let free_inactive_purgeable = (vm_stat.free_count as u64)
                .saturating_add(vm_stat.inactive_count as u64)
                .saturating_add(vm_stat.purgeable_count as u64);
            let wired_and_compressed = (vm_stat.wire_count as u64)
                .saturating_add(vm_stat.compressor_page_count as u64)
                .saturating_mul(ps);
            let swap_safe_ceiling = total_bytes.saturating_sub(wired_and_compressed);
            free_inactive_purgeable
                .saturating_mul(ps)
                .min(swap_safe_ceiling)
                .min(total_bytes)
        } else {
            return fallback_memory_info(logical_cpus);
        };

        let mut tinfo = MachTaskBasicInfo::default();
        let mut tcount =
            (core::mem::size_of::<MachTaskBasicInfo>() / core::mem::size_of::<i32>()) as u32;
        let task_ok = unsafe {
            task_info(
                mach_task_self(),
                MACH_TASK_BASIC_INFO,
                (&mut tinfo as *mut MachTaskBasicInfo).cast::<i32>(),
                &mut tcount,
            ) == 0
        };
        let process_rss_bytes = if task_ok { tinfo.resident_size } else { 0 };

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus,
            probe_source: "macos_mach_vm".to_string(),
        }
    }
}

#[cfg(target_os = "windows")]
mod windows_probe {
    use super::{effective_parallelism, fallback_memory_info, SystemMemoryInfo};
    use core::ffi::c_void;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    const _: () = assert!(core::mem::size_of::<MemoryStatusEx>() == 64);
    const _: () = assert!(
        core::mem::size_of::<ProcessMemoryCounters>() == 8 + 8 * core::mem::size_of::<usize>()
    );

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    pub fn probe() -> SystemMemoryInfo {
        let logical_cpus = effective_parallelism();
        let mut status = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) != 0 };
        if !ok || status.ull_total_phys == 0 {
            return fallback_memory_info(logical_cpus);
        }

        let total_bytes = status.ull_total_phys;
        let available_bytes = status.ull_avail_phys.min(total_bytes);

        let mut pmc = ProcessMemoryCounters {
            cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        let proc_ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 };
        let process_rss_bytes = if proc_ok {
            pmc.working_set_size as u64
        } else {
            0
        };

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus,
            probe_source: "windows_global_memory_status".to_string(),
        }
    }
}

fn fallback_memory_info(logical_cpus: usize) -> SystemMemoryInfo {
    SystemMemoryInfo {
        total_bytes: FALLBACK_TOTAL_BYTES,
        available_bytes: FALLBACK_AVAILABLE_BYTES,
        process_rss_bytes: FALLBACK_RSS_BYTES,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: logical_cpus.max(1),
        probe_source: "fallback_conservative".to_string(),
    }
}

/// Probe OS, cgroup v1/v2, HPC scheduler memory limits, and live process RSS.
pub fn probe_system_memory() -> SystemMemoryInfo {
    #[cfg(target_os = "linux")]
    {
        probe_system_memory_impl()
    }
    #[cfg(target_os = "macos")]
    {
        macos_probe::probe()
    }
    #[cfg(target_os = "windows")]
    {
        windows_probe::probe()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        fallback_memory_info(effective_parallelism())
    }
}

#[inline]
fn ceil_div_u128(a: u128, b: u128) -> u128 {
    if b == 0 || a == 0 {
        return 0;
    }
    (a - 1) / b + 1
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

#[inline]
fn lcm_u128_capped(a: u128, b: u128, cap: u128) -> u128 {
    if a == 0 || b == 0 {
        return cap;
    }
    let g = gcd_u128(a, b);
    let div = a / g;
    match div.checked_mul(b) {
        Some(v) => v.min(cap),
        None => cap,
    }
}

fn checked_prod_u128(dims: &[u64]) -> u128 {
    let mut acc: u128 = 1;
    for &d in dims {
        acc = acc.saturating_mul(d as u128);
    }
    acc
}

fn count_chunks_u128(shape: &[u64], chunks: &[u64]) -> u128 {
    if shape.contains(&0) {
        return 0;
    }
    let mut ops: u128 = 1;
    for (&s, &c) in shape.iter().zip(chunks.iter()) {
        ops = ops.saturating_mul(ceil_div_u128(s as u128, (c.max(1)) as u128));
    }
    ops
}

fn stage_io_ops_u128(
    shape: &[u64],
    src_chunks: &[u64],
    read_block: &[u64],
    write_chunks: &[u64],
) -> u128 {
    if shape.contains(&0) {
        return 0;
    }
    let n_read_blocks = count_chunks_u128(shape, read_block);
    let mut src_per_block: u128 = 1;
    for (&rb, &sc) in read_block.iter().zip(src_chunks.iter()) {
        src_per_block =
            src_per_block.saturating_mul(ceil_div_u128(rb as u128, (sc.max(1)) as u128));
    }
    let read_ops = n_read_blocks.saturating_mul(src_per_block);
    let write_ops = count_chunks_u128(shape, write_chunks);
    read_ops.saturating_add(write_ops)
}

/// Consolidate integer multiples of `base_chunks` without exceeding `max_bytes`.
pub fn consolidate_chunks(
    shape: &[u64],
    base_chunks: &[u64],
    itemsize: u64,
    max_bytes: u128,
    axis_priority: Option<&[usize]>,
    fixed_axes: Option<&[bool]>,
) -> Result<Vec<u64>> {
    if shape.len() != base_chunks.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} dimensions", shape.len()),
            format!("{} base chunks", base_chunks.len()),
        ));
    }
    if itemsize == 0 {
        return Err(FullposError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if let Some(fixed) = fixed_axes {
        if fixed.len() != shape.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} fixed flags", shape.len()),
                format!("{} flags", fixed.len()),
            ));
        }
    }

    let ndim = shape.len();
    if ndim == 0 {
        return Ok(Vec::new());
    }
    if shape.contains(&0) {
        return Ok(shape
            .iter()
            .zip(base_chunks.iter())
            .map(|(&s, &c)| if s == 0 { 0 } else { c.clamp(1, s) })
            .collect());
    }

    let clamped_base: Vec<u64> = shape
        .iter()
        .zip(base_chunks.iter())
        .map(|(&s, &c)| c.clamp(1, s))
        .collect();
    let mut current = clamped_base.clone();

    let order: Vec<usize> = match axis_priority {
        Some(p) => {
            if p.len() != ndim {
                return Err(FullposError::dim_mismatch(
                    format!("{ndim} priority axes"),
                    format!("{} priority axes", p.len()),
                ));
            }
            p.to_vec()
        }
        None => (0..ndim).collect(),
    };

    let base_bytes = checked_prod_u128(&current).saturating_mul(itemsize as u128);
    if base_bytes >= max_bytes {
        return Ok(current);
    }

    for &ax in &order {
        if ax >= ndim {
            return Err(FullposError::InvalidArgument(format!(
                "axis index {ax} out of range for {ndim}D shape"
            )));
        }
        if fixed_axes.is_some_and(|f| f[ax]) {
            continue;
        }
        let mut other_bytes = itemsize as u128;
        for (j, &c) in current.iter().enumerate() {
            if j != ax {
                other_bytes = other_bytes.saturating_mul(c as u128);
            }
        }
        if other_bytes == 0 {
            continue;
        }
        let max_axis = (max_bytes / other_bytes).min(shape[ax] as u128) as u64;
        if max_axis <= current[ax] {
            continue;
        }
        if max_axis >= shape[ax] {
            current[ax] = shape[ax];
        } else {
            let mult = (max_axis / clamped_base[ax]).max(1);
            current[ax] = mult.saturating_mul(clamped_base[ax]).min(shape[ax]);
        }
    }

    Ok(current)
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

fn shrink_chunks_to_budget(shape: &[u64], chunks: &mut [u64], itemsize: u64, max_bytes: u128) {
    let mut cur_bytes = checked_prod_u128(chunks).saturating_mul(itemsize as u128);
    while cur_bytes > max_bytes {
        let Some((ax, _)) = chunks
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 1)
            .max_by_key(|(_, &c)| c)
        else {
            break;
        };
        let excess = ceil_div_u128(cur_bytes, max_bytes.max(1));
        let next_c = ((chunks[ax] as u128) / excess.max(2))
            .max(1)
            .min(shape[ax].max(1) as u128) as u64;
        if next_c >= chunks[ax] {
            chunks[ax] = (chunks[ax] / 2).max(1);
        } else {
            chunks[ax] = next_c;
        }
        cur_bytes = checked_prod_u128(chunks).saturating_mul(itemsize as u128);
    }
}

/// Solve for a minimal-I/O single- or multi-stage rechunking plan within `max_mem_bytes`.
pub fn multistage_rechunking_plan(
    shape: &[u64],
    source_chunks: &[u64],
    target_chunks: &[u64],
    itemsize: u64,
    max_mem_bytes: u128,
) -> Result<MultiStageRechunkPlan> {
    let ndim = shape.len();
    if source_chunks.len() != ndim || target_chunks.len() != ndim {
        return Err(FullposError::dim_mismatch(
            format!("{ndim} dimensions"),
            format!(
                "source_chunks={}, target_chunks={}",
                source_chunks.len(),
                target_chunks.len()
            ),
        ));
    }
    if itemsize == 0 {
        return Err(FullposError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if max_mem_bytes == 0 {
        return Err(FullposError::InvalidArgument(
            "max_mem_bytes must be positive".to_string(),
        ));
    }

    if ndim == 0 || shape.contains(&0) {
        return Ok(MultiStageRechunkPlan {
            stages: vec![RechunkStage {
                read_chunks: shape.to_vec(),
                write_chunks: target_chunks.to_vec(),
                working_set_bytes: 0,
                io_ops: 0,
            }],
            total_io_ops: 0,
            peak_working_set_bytes: 0,
        });
    }

    let src_c: Vec<u64> = shape
        .iter()
        .zip(source_chunks.iter())
        .map(|(&s, &c)| c.clamp(1, s))
        .collect();
    let tgt_c: Vec<u64> = shape
        .iter()
        .zip(target_chunks.iter())
        .map(|(&s, &c)| c.clamp(1, s))
        .collect();

    let tgt_chunk_bytes = checked_prod_u128(&tgt_c).saturating_mul(itemsize as u128);
    let rev_order: Vec<usize> = (0..ndim).rev().collect();

    // Candidate 1: direct single-stage plan (feasible only if 1 target chunk fits in budget).
    let single_plan = if tgt_chunk_bytes <= max_mem_bytes {
        let read_fwd = consolidate_chunks(shape, &tgt_c, itemsize, max_mem_bytes, None, None)?;
        let read_rev = consolidate_chunks(
            shape,
            &tgt_c,
            itemsize,
            max_mem_bytes,
            Some(&rev_order),
            None,
        )?;
        let io_fwd = stage_io_ops_u128(shape, &src_c, &read_fwd, &tgt_c);
        let io_rev = stage_io_ops_u128(shape, &src_c, &read_rev, &tgt_c);
        let (best_read, best_io) = if io_rev < io_fwd {
            (read_rev, io_rev)
        } else {
            (read_fwd, io_fwd)
        };
        let ws = checked_prod_u128(&best_read).saturating_mul(itemsize as u128);
        Some(MultiStageRechunkPlan {
            stages: vec![RechunkStage {
                read_chunks: best_read,
                write_chunks: tgt_c.clone(),
                working_set_bytes: ws,
                io_ops: best_io,
            }],
            total_io_ops: best_io,
            peak_working_set_bytes: ws,
        })
    } else {
        None
    };

    // Candidate 2: geometric intermediate chunks `M[i] = isqrt(src_c[i] * tgt_c[i])`.
    let mut mid_c = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let s = src_c[i] as u128;
        let t = tgt_c[i] as u128;
        let g = isqrt_u128(s.saturating_mul(t))
            .clamp(s.min(t), s.max(t))
            .min(shape[i] as u128) as u64;
        // Snap intermediate chunk to divide target chunk cleanly when shrinking or match source.
        let snapped = if t > 0 && g < tgt_c[i] && tgt_c[i].is_multiple_of(g.max(1)) {
            g
        } else if g < tgt_c[i] && tgt_c[i] > 1 {
            let divs = (tgt_c[i] / g.max(1)).max(1);
            (tgt_c[i] / divs).max(1)
        } else {
            g.max(1)
        };
        mid_c.push(snapped.clamp(1, shape[i]));
    }
    shrink_chunks_to_budget(shape, &mut mid_c, itemsize, max_mem_bytes);

    let s1_read_fwd = consolidate_chunks(shape, &mid_c, itemsize, max_mem_bytes, None, None)?;
    let s1_read_rev = consolidate_chunks(
        shape,
        &mid_c,
        itemsize,
        max_mem_bytes,
        Some(&rev_order),
        None,
    )?;
    let s1_io_fwd = stage_io_ops_u128(shape, &src_c, &s1_read_fwd, &mid_c);
    let s1_io_rev = stage_io_ops_u128(shape, &src_c, &s1_read_rev, &mid_c);
    let (s1_read, s1_io) = if s1_io_rev < s1_io_fwd {
        (s1_read_rev, s1_io_rev)
    } else {
        (s1_read_fwd, s1_io_fwd)
    };
    let s1_ws = checked_prod_u128(&s1_read).saturating_mul(itemsize as u128);

    let mut s2_base = tgt_c.clone();
    if tgt_chunk_bytes > max_mem_bytes {
        shrink_chunks_to_budget(shape, &mut s2_base, itemsize, max_mem_bytes);
    }
    let s2_read_fwd = consolidate_chunks(shape, &s2_base, itemsize, max_mem_bytes, None, None)?;
    let s2_read_rev = consolidate_chunks(
        shape,
        &s2_base,
        itemsize,
        max_mem_bytes,
        Some(&rev_order),
        None,
    )?;
    let s2_io_fwd = stage_io_ops_u128(shape, &mid_c, &s2_read_fwd, &tgt_c);
    let s2_io_rev = stage_io_ops_u128(shape, &mid_c, &s2_read_rev, &tgt_c);
    let (s2_read, s2_io) = if s2_io_rev < s2_io_fwd {
        (s2_read_rev, s2_io_rev)
    } else {
        (s2_read_fwd, s2_io_fwd)
    };
    let s2_ws = checked_prod_u128(&s2_read).saturating_mul(itemsize as u128);

    let two_stage = MultiStageRechunkPlan {
        stages: vec![
            RechunkStage {
                read_chunks: s1_read,
                write_chunks: mid_c,
                working_set_bytes: s1_ws,
                io_ops: s1_io,
            },
            RechunkStage {
                read_chunks: s2_read,
                write_chunks: tgt_c,
                working_set_bytes: s2_ws,
                io_ops: s2_io,
            },
        ],
        total_io_ops: s1_io.saturating_add(s2_io),
        peak_working_set_bytes: s1_ws.max(s2_ws),
    };

    Ok(match single_plan {
        Some(one) if one.total_io_ops <= two_stage.total_io_ops => one,
        Some(one) if two_stage.stages[0].write_chunks == one.stages[0].write_chunks => one,
        Some(_) => two_stage,
        None => two_stage,
    })
}

fn pareto_knee_cap(logical_cpus: usize, budget_bytes: u128) -> u128 {
    let cpu_scaled = (logical_cpus.max(1) as u128).saturating_mul(8 * MIB_128);
    cpu_scaled
        .clamp(64 * MIB_128, 256 * MIB_128)
        .min(budget_bytes.max(1))
}

#[allow(clippy::too_many_arguments)]
fn build_outer_batches(
    outer_shape: &[u64],
    source_outer_chunks: Option<&[u64]>,
    target_outer_chunks: Option<&[u64]>,
    per_plane_bytes: u128,
    pareto_budget: u128,
    hard_budget: u128,
    explicit_batch_size: Option<u64>,
    dim0_inherited_batch: bool,
) -> Result<(Vec<u64>, Vec<u64>)> {
    let n_outer = outer_shape.len();
    if n_outer == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if outer_shape.contains(&0) {
        let zeros: Vec<u64> = outer_shape
            .iter()
            .map(|&s| if s == 0 { 0 } else { 1 })
            .collect();
        return Ok((zeros.clone(), zeros));
    }

    // Target outer chunk sizes (`0` sentinel in `target_outer_chunks` means omitted/auto).
    let resolved_target_outer: Option<Vec<u64>> = target_outer_chunks.map(|tc| {
        tc.iter()
            .zip(outer_shape.iter())
            .map(|(&t, &s)| if t == 0 { 1 } else { t.clamp(1, s) })
            .collect()
    });

    if let Some(exp) = explicit_batch_size {
        if exp == 0 {
            return Err(FullposError::InvalidArgument(
                "batch_size must be positive".to_string(),
            ));
        }
        let mut batches = vec![1u64; n_outer];
        if dim0_inherited_batch {
            if let Some(tc) = target_outer_chunks {
                for (ax, (&t, &s)) in tc.iter().zip(outer_shape.iter()).enumerate() {
                    batches[ax] = if ax == 0 {
                        exp.clamp(1, s)
                    } else if t == 0 {
                        s
                    } else {
                        t.clamp(1, s)
                    };
                }
                return Ok((batches.clone(), batches));
            }
        }
        let mut rem = exp;
        for ax in (0..n_outer).rev() {
            let sz = outer_shape[ax];
            if rem <= 1 {
                batches[ax] = 1;
            } else {
                let take = sz.min(rem);
                batches[ax] = take;
                rem = (rem / take).max(1);
            }
        }
        let write_c = match resolved_target_outer {
            Some(tc) => tc,
            None => batches.clone(),
        };
        return Ok((batches, write_c));
    }

    // Determine alignment unit chunks on disk (`write_outer`) and batch quanta.
    let mut unit_chunks = vec![1u64; n_outer];
    let mut align_quanta = vec![1u64; n_outer];
    let mut has_constrained_target = false;
    for ax in 0..n_outer {
        let sz = outer_shape[ax];
        let sc = source_outer_chunks.map(|s| s[ax].clamp(1, sz));
        let tc = target_outer_chunks.and_then(|t| {
            if t[ax] == 0 {
                None
            } else {
                has_constrained_target = true;
                Some(t[ax].clamp(1, sz))
            }
        });
        match (sc, tc) {
            (Some(s), Some(t)) => {
                unit_chunks[ax] = t;
                let lcm = lcm_u128_capped(s as u128, t as u128, sz as u128) as u64;
                align_quanta[ax] = lcm.clamp(1, sz);
            }
            (None, Some(t)) => {
                unit_chunks[ax] = t;
                align_quanta[ax] = t;
            }
            (Some(s), None) => {
                unit_chunks[ax] = s;
                align_quanta[ax] = s;
            }
            (None, None) => {
                unit_chunks[ax] = 1;
                align_quanta[ax] = 1;
            }
        }
    }

    // Grow inner-to-outer within `pareto_budget` first, respecting `align_quanta` up to `hard_budget`.
    let inner_to_outer: Vec<usize> = (0..n_outer).rev().collect();
    let mut batches = if has_constrained_target {
        unit_chunks.clone()
    } else {
        align_quanta.clone()
    };

    // If initial aligned quantum exceeds hard_budget, shrink to fit hard_budget (clamped to >= 1 plane).
    let max_planes_hard = (hard_budget / per_plane_bytes.max(1)).max(1);
    if checked_prod_u128(&batches) > max_planes_hard {
        for ax in 0..n_outer {
            let cur_planes = checked_prod_u128(&batches);
            if cur_planes <= max_planes_hard {
                break;
            }
            let other = (cur_planes / (batches[ax].max(1) as u128)).max(1);
            let allowed = (max_planes_hard / other).max(1) as u64;
            batches[ax] = allowed.clamp(1, outer_shape[ax]);
            if !has_constrained_target {
                unit_chunks[ax] = batches[ax];
            }
        }
    }

    if !has_constrained_target && source_outer_chunks.is_none() {
        let max_planes_pareto = (pareto_budget / per_plane_bytes.max(1)).max(1);
        batches = consolidate_chunks(
            outer_shape,
            &vec![1u64; n_outer],
            1,
            max_planes_pareto,
            Some(&inner_to_outer),
            None,
        )?;
        unit_chunks = batches.clone();
        if batches[0] >= 8 {
            let divisor = if batches[0] % 4 == 0 {
                4
            } else if batches[0] % 2 == 0 {
                2
            } else {
                1
            };
            unit_chunks[0] = (batches[0] / divisor).max(1);
        }
    } else {
        // Coalesce integer multiples of `unit_chunks` up to `pareto_budget` (or `align_quanta` up to `hard_budget`).
        let max_planes_pareto = (pareto_budget / per_plane_bytes.max(1)).max(1);
        let mut target_planes = max_planes_pareto;
        if checked_prod_u128(&align_quanta) <= max_planes_hard {
            target_planes = target_planes.max(checked_prod_u128(&align_quanta));
        }
        let target_planes = target_planes.min(max_planes_hard);
        batches = consolidate_chunks(
            outer_shape,
            &batches,
            1,
            target_planes,
            Some(&inner_to_outer),
            None,
        )?;
        // If `target_outer_chunks` had `0` (omitted) axes, align `unit_chunks` to `batches` on omitted axes
        // so on-disk chunks don't default to 1 on omitted axis 0 when `batch` > 1.
        if let Some(tc) = target_outer_chunks {
            for ax in 0..n_outer {
                if tc[ax] == 0 {
                    unit_chunks[ax] = batches[ax];
                }
            }
        }
    }

    Ok((batches, unit_chunks))
}

/// Compute a complete dynamic streaming & rechunking plan from live OS/cgroup memory,
/// array geometry, chunk constraints, and Zarr v3 sharding availability.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk(
    outer_shape: &[u64],
    horiz_src_elements: u64,
    horiz_tgt_shape: &[u64],
    itemsize: u64,
    num_concurrent_vars: u64,
    source_outer_chunks: Option<&[u64]>,
    target_outer_chunks: Option<&[u64]>,
    target_horiz_chunks: Option<&[u64]>,
    explicit_batch_size: Option<u64>,
    explicit_max_mem_bytes: Option<u128>,
    zarr_v3_sharding_available: bool,
    has_vertical_fn: bool,
    mem_info_override: Option<&SystemMemoryInfo>,
) -> Result<StreamingRechunkPlan> {
    plan_streaming_rechunk_with_opts(
        outer_shape,
        horiz_src_elements,
        horiz_tgt_shape,
        itemsize,
        num_concurrent_vars,
        source_outer_chunks,
        target_outer_chunks,
        target_horiz_chunks,
        explicit_batch_size,
        explicit_max_mem_bytes,
        zarr_v3_sharding_available,
        has_vertical_fn,
        false,
        mem_info_override,
    )
}

/// Extended planner entrypoint supporting inherited omitted axis-0 batch semantics.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_with_opts(
    outer_shape: &[u64],
    horiz_src_elements: u64,
    horiz_tgt_shape: &[u64],
    itemsize: u64,
    num_concurrent_vars: u64,
    source_outer_chunks: Option<&[u64]>,
    target_outer_chunks: Option<&[u64]>,
    target_horiz_chunks: Option<&[u64]>,
    explicit_batch_size: Option<u64>,
    explicit_max_mem_bytes: Option<u128>,
    zarr_v3_sharding_available: bool,
    has_vertical_fn: bool,
    dim0_inherited_batch: bool,
    mem_info_override: Option<&SystemMemoryInfo>,
) -> Result<StreamingRechunkPlan> {
    if itemsize == 0 {
        return Err(FullposError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if let Some(sc) = source_outer_chunks {
        if sc.len() != outer_shape.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} outer dims", outer_shape.len()),
                format!("{} source_outer_chunks", sc.len()),
            ));
        }
    }
    if let Some(tc) = target_outer_chunks {
        if tc.len() != outer_shape.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} outer dims", outer_shape.len()),
                format!("{} target_outer_chunks", tc.len()),
            ));
        }
    }
    if let Some(th) = target_horiz_chunks {
        if th.len() != horiz_tgt_shape.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} horiz dims", horiz_tgt_shape.len()),
                format!("{} target_horiz_chunks", th.len()),
            ));
        }
    }

    let owned_probe;
    let mem = match mem_info_override {
        Some(m) => m,
        None => {
            owned_probe = probe_system_memory();
            &owned_probe
        }
    };

    let budget_bytes: u128 = match explicit_max_mem_bytes {
        Some(b) => b.max(1),
        None => {
            let avail = mem.available_bytes as u128;
            let safe = (avail.saturating_mul(50)) / 100;
            let floor = avail.min(16 * MIB_128);
            safe.max(floor).max(1)
        }
    };

    let horiz_tgt_elems = checked_prod_u128(horiz_tgt_shape);
    let src_plane_bytes = (horiz_src_elements as u128).saturating_mul(itemsize as u128);
    let tgt_plane_bytes = horiz_tgt_elems.saturating_mul(itemsize as u128);
    let extra_vfn = if has_vertical_fn { tgt_plane_bytes } else { 0 };
    let per_plane_bytes = src_plane_bytes
        .saturating_add(tgt_plane_bytes.saturating_mul(2))
        .saturating_add(extra_vfn)
        .saturating_mul(num_concurrent_vars.max(1) as u128)
        .max(1);

    let pareto_budget = pareto_knee_cap(mem.logical_cpus, budget_bytes);
    let max_planes_budget = (budget_bytes / per_plane_bytes).max(1);

    let clamped_tgt_horiz: Vec<u64> = match target_horiz_chunks {
        Some(th) => th
            .iter()
            .zip(horiz_tgt_shape.iter())
            .map(|(&c, &s)| if s == 0 { 0 } else { c.clamp(1, s) })
            .collect(),
        None => horiz_tgt_shape.to_vec(),
    };
    let horiz_is_split = horiz_tgt_shape
        .iter()
        .zip(clamped_tgt_horiz.iter())
        .any(|(&s, &c)| s > 0 && c < s);

    let has_empty_outer = outer_shape.contains(&0);

    // Determine outer batching and strategy.
    let (batch_sizes, write_outer_chunks) = build_outer_batches(
        outer_shape,
        source_outer_chunks,
        target_outer_chunks,
        per_plane_bytes,
        pareto_budget,
        budget_bytes,
        explicit_batch_size,
        dim0_inherited_batch,
    )?;

    let mut read_chunks = batch_sizes.clone();
    read_chunks.extend_from_slice(horiz_tgt_shape);

    let batch_covers_write_outer = batch_sizes
        .iter()
        .zip(write_outer_chunks.iter())
        .enumerate()
        .all(|(ax, (&b, &w))| b >= w && (w == 0 || b % w == 0 || b == outer_shape[ax]));

    if has_empty_outer
        || (!horiz_is_split && (explicit_batch_size.is_none() || batch_covers_write_outer))
    {
        let mut write_chunks = write_outer_chunks;
        write_chunks.extend_from_slice(horiz_tgt_shape);
        let full_shape: Vec<u64> = outer_shape
            .iter()
            .chain(horiz_tgt_shape.iter())
            .copied()
            .collect();
        let batch_planes = checked_prod_u128(&batch_sizes);
        let est_ws = if has_empty_outer {
            0
        } else {
            batch_planes.saturating_mul(per_plane_bytes)
        };
        let total_io = count_chunks_u128(&full_shape, &write_chunks).saturating_mul(2);
        return Ok(StreamingRechunkPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes: pareto_budget,
            per_plane_bytes,
            logical_cpus: mem.logical_cpus,
            strategy: "direct_single_pass".to_string(),
            batch_sizes,
            read_chunks,
            write_chunks,
            shard_chunks: None,
            temp_stages: Vec::new(),
            estimated_working_set_bytes: est_ws,
            total_io_ops: total_io,
        });
    }

    // Orthogonal spatial -> timeseries (or explicit sub-chunk batch) rechunking requested.
    let req_outer: Vec<u64> = match target_outer_chunks {
        Some(tc) => tc
            .iter()
            .zip(outer_shape.iter())
            .enumerate()
            .map(|(ax, (&c, &s))| {
                if c == 0 {
                    batch_sizes.get(ax).copied().unwrap_or(s).clamp(1, s)
                } else {
                    c.clamp(1, s)
                }
            })
            .collect(),
        None => outer_shape.to_vec(),
    };
    let req_outer_planes = checked_prod_u128(&req_outer);
    let batch_planes = checked_prod_u128(&batch_sizes);

    let batch_covers_req_outer = batch_sizes
        .iter()
        .zip(req_outer.iter())
        .enumerate()
        .all(|(ax, (&b, &r))| b >= r && (r == 0 || b % r == 0 || b == outer_shape[ax]));
    let req_fits_budget = req_outer_planes <= max_planes_budget
        && (explicit_batch_size.is_none() || batch_covers_req_outer);

    if horiz_is_split && req_fits_budget && zarr_v3_sharding_available {
        // Mode 2: Zero-temp Zarr v3 native ShardingCodec single-pass!
        let aligned_outer = if explicit_batch_size.is_some() {
            batch_sizes.clone()
        } else {
            let target_planes = pareto_budget
                .max(req_outer_planes.saturating_mul(per_plane_bytes))
                .min(budget_bytes);
            let max_p = (target_planes / per_plane_bytes).max(req_outer_planes);
            let inner_to_outer: Vec<usize> = (0..outer_shape.len()).rev().collect();
            consolidate_chunks(
                outer_shape,
                &req_outer,
                1,
                max_p,
                Some(&inner_to_outer),
                None,
            )?
        };

        let mut shard_chunks: Vec<u64> = aligned_outer
            .iter()
            .zip(req_outer.iter())
            .map(|(&a, &r)| {
                let step = r.max(1);
                (ceil_div_u128(a as u128, step as u128) as u64).saturating_mul(step)
            })
            .collect();
        for (&hs, &hc) in horiz_tgt_shape.iter().zip(clamped_tgt_horiz.iter()) {
            let mult = ceil_div_u128(hs as u128, hc.max(1) as u128) as u64;
            shard_chunks.push(mult.saturating_mul(hc.max(1)));
        }
        let mut write_chunks = req_outer;
        write_chunks.extend_from_slice(&clamped_tgt_horiz);

        let mut read_chunks_sharded = aligned_outer.clone();
        read_chunks_sharded.extend_from_slice(horiz_tgt_shape);

        let full_shape: Vec<u64> = outer_shape
            .iter()
            .chain(horiz_tgt_shape.iter())
            .copied()
            .collect();
        let est_ws = checked_prod_u128(&aligned_outer).saturating_mul(per_plane_bytes);
        let shard_writes = count_chunks_u128(&full_shape, &shard_chunks);
        let total_io =
            count_chunks_u128(&full_shape, &read_chunks_sharded).saturating_add(shard_writes);

        return Ok(StreamingRechunkPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes: pareto_budget,
            per_plane_bytes,
            logical_cpus: mem.logical_cpus,
            strategy: "zarr_v3_sharded".to_string(),
            batch_sizes: aligned_outer,
            read_chunks: read_chunks_sharded,
            write_chunks,
            shard_chunks: Some(shard_chunks),
            temp_stages: Vec::new(),
            estimated_working_set_bytes: est_ws,
            total_io_ops: total_io,
        });
    }

    if horiz_is_split && req_fits_budget && !zarr_v3_sharding_available {
        // Zarr v2 / no-sharding single-pass when batch covers full target outer chunks.
        let eff_outer = if explicit_batch_size.is_some() {
            batch_sizes.clone()
        } else {
            req_outer.clone()
        };
        let mut write_chunks = req_outer;
        write_chunks.extend_from_slice(&clamped_tgt_horiz);
        let mut read_c = eff_outer.clone();
        read_c.extend_from_slice(horiz_tgt_shape);
        let full_shape: Vec<u64> = outer_shape
            .iter()
            .chain(horiz_tgt_shape.iter())
            .copied()
            .collect();
        let est_ws = checked_prod_u128(&eff_outer).saturating_mul(per_plane_bytes);
        let total_io = count_chunks_u128(&full_shape, &read_c)
            .saturating_add(count_chunks_u128(&full_shape, &write_chunks));
        return Ok(StreamingRechunkPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes: pareto_budget,
            per_plane_bytes,
            logical_cpus: mem.logical_cpus,
            strategy: "direct_single_pass".to_string(),
            batch_sizes: eff_outer,
            read_chunks: read_c,
            write_chunks,
            shard_chunks: None,
            temp_stages: Vec::new(),
            estimated_working_set_bytes: est_ws,
            total_io_ops: total_io,
        });
    }

    // Mode 3: Automatic two-stage temp_store spill (extreme orthogonal transpose exceeding budget).
    let stage1_outer = if explicit_batch_size.is_some() {
        batch_sizes
    } else {
        build_outer_batches(
            outer_shape,
            source_outer_chunks,
            None,
            per_plane_bytes,
            pareto_budget,
            budget_bytes,
            None,
            false,
        )?
        .0
    };
    let mut stage1_chunks = stage1_outer.clone();
    stage1_chunks.extend_from_slice(horiz_tgt_shape);

    let full_shape: Vec<u64> = outer_shape
        .iter()
        .chain(horiz_tgt_shape.iter())
        .copied()
        .collect();
    let mut final_chunks = req_outer;
    final_chunks.extend_from_slice(&clamped_tgt_horiz);

    // Stage 2 rechunks `stage1_chunks -> final_chunks` within `budget_bytes`.
    let stage2_budget = (budget_bytes / num_concurrent_vars.max(1) as u128).max(1);
    let ms_plan = multistage_rechunking_plan(
        &full_shape,
        &stage1_chunks,
        &final_chunks,
        itemsize,
        stage2_budget,
    )?;

    let s1_ws = checked_prod_u128(&stage1_outer)
        .saturating_mul(per_plane_bytes)
        .max(
            batch_planes
                .saturating_mul(per_plane_bytes)
                .min(budget_bytes),
        );
    let s1_io = count_chunks_u128(&full_shape, &stage1_chunks).saturating_mul(2);

    let mut temp_stages = Vec::with_capacity(1 + ms_plan.stages.len());
    temp_stages.push(RechunkStage {
        read_chunks: stage1_chunks.clone(),
        write_chunks: stage1_chunks.clone(),
        working_set_bytes: s1_ws,
        io_ops: s1_io,
    });
    temp_stages.extend(ms_plan.stages);

    let total_io = temp_stages
        .iter()
        .fold(0u128, |acc, st| acc.saturating_add(st.io_ops));
    let est_ws = temp_stages
        .iter()
        .map(|st| st.working_set_bytes)
        .max()
        .unwrap_or(s1_ws);

    Ok(StreamingRechunkPlan {
        probe_source: mem.probe_source.clone(),
        total_bytes: mem.total_bytes,
        available_bytes: mem.available_bytes,
        process_rss_bytes: mem.process_rss_bytes,
        budget_bytes,
        pareto_cap_bytes: pareto_budget,
        per_plane_bytes,
        logical_cpus: mem.logical_cpus,
        strategy: "two_stage_temp_store".to_string(),
        batch_sizes: stage1_outer,
        read_chunks: stage1_chunks,
        write_chunks: final_chunks,
        shard_chunks: None,
        temp_stages,
        estimated_working_set_bytes: est_ws,
        total_io_ops: total_io,
    })
}

/// Closed-loop runtime RSS governor adjusting the next outer batch window while
/// preserving chunk boundary alignment.
#[allow(clippy::too_many_arguments)]
pub fn adjust_batch_window(
    current_batch: &[u64],
    align_chunks: &[u64],
    outer_shape: &[u64],
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    estimated_working_set_bytes: u128,
    allow_coalesce: bool,
) -> Result<AdjustedBatchWindow> {
    adjust_batch_window_capped(
        current_batch,
        align_chunks,
        outer_shape,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        estimated_working_set_bytes,
        allow_coalesce,
        None,
    )
}

/// Closed-loop runtime RSS governor with explicit Pareto ceiling cap.
#[allow(clippy::too_many_arguments)]
pub fn adjust_batch_window_capped(
    current_batch: &[u64],
    align_chunks: &[u64],
    outer_shape: &[u64],
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    estimated_working_set_bytes: u128,
    allow_coalesce: bool,
    pareto_cap_bytes: Option<u128>,
) -> Result<AdjustedBatchWindow> {
    let n = current_batch.len();
    if align_chunks.len() != n || outer_shape.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("{n} batch dims"),
            format!("align={}, shape={}", align_chunks.len(), outer_shape.len()),
        ));
    }
    if n == 0 {
        return Ok(AdjustedBatchWindow {
            next_batch: Vec::new(),
            action: "hold".to_string(),
            rss_delta_bytes: current_rss_bytes.saturating_sub(baseline_rss_bytes),
            effective_budget_bytes: budget_bytes,
        });
    }

    let rss_delta = current_rss_bytes.saturating_sub(baseline_rss_bytes);
    let rss_delta_128 = rss_delta as u128;
    let headroom = (available_bytes as u128).saturating_mul(70) / 100;
    let effective_budget = budget_bytes.min(headroom.max(1));

    let cur_planes = checked_prod_u128(current_batch).max(1);
    let per_plane_ws = (estimated_working_set_bytes / cur_planes).max(1);
    let pareto_cap = pareto_cap_bytes.unwrap_or(budget_bytes).max(1);
    let coalesce_ceiling = effective_budget.min(pareto_cap);

    let high_watermark = (budget_bytes.saturating_mul(80)) / 100;
    let unexpected_growth = rss_delta_128 > estimated_working_set_bytes.saturating_mul(2)
        && rss_delta_128 > (budget_bytes.saturating_mul(45)) / 100;
    let node_pressure = headroom < estimated_working_set_bytes
        && available_bytes > 0
        && estimated_working_set_bytes > 0;

    let mut next_batch = current_batch.to_vec();

    if rss_delta_128 > high_watermark || unexpected_growth || node_pressure {
        let mut shrunk = false;
        // Shrink outermost shrinkable axis while preserving integer multiple of `align_chunks`.
        for ax in 0..n {
            let align = align_chunks[ax].clamp(1, outer_shape[ax].max(1));
            let cur = next_batch[ax];
            if cur > align {
                let cur_mult = (cur / align).max(1);
                let next_mult = (cur_mult / 2).max(1);
                let candidate = next_mult.saturating_mul(align).max(align);
                if candidate < cur {
                    next_batch[ax] = candidate;
                    shrunk = true;
                    break;
                }
            }
        }
        // If already at 1x align_chunks and RSS exceeds full budget, allow halving to >= 1.
        if !shrunk && (rss_delta_128 > budget_bytes || node_pressure) {
            for ax in 0..n {
                if next_batch[ax] > 1 {
                    let align = align_chunks[ax].max(1);
                    let half = (next_batch[ax] / 2).max(1);
                    let candidate = (2..=64)
                        .filter_map(|d| align.is_multiple_of(d).then_some(align / d))
                        .find(|&q| q <= half)
                        .unwrap_or(half);
                    next_batch[ax] = candidate;
                    shrunk = true;
                    break;
                }
            }
        }

        let action = if shrunk { "shrink" } else { "hold" };
        return Ok(AdjustedBatchWindow {
            next_batch,
            action: action.to_string(),
            rss_delta_bytes: rss_delta,
            effective_budget_bytes: effective_budget,
        });
    }

    // Coalesce only when candidate working set stays strictly within `min(effective_budget, pareto_cap)`
    // and incremental RSS headroom permits.
    if allow_coalesce
        && rss_delta_128 <= (effective_budget / 4)
        && estimated_working_set_bytes < coalesce_ceiling
    {
        for ax in 0..n {
            let align = align_chunks[ax].clamp(1, outer_shape[ax].max(1));
            let cur = next_batch[ax];
            if cur < outer_shape[ax] {
                let next_mult = (cur / align).max(1).saturating_add(1);
                let candidate = next_mult.saturating_mul(align).min(outer_shape[ax]);
                if candidate > cur {
                    let mut cand_batch = next_batch.clone();
                    cand_batch[ax] = candidate;
                    let cand_ws = checked_prod_u128(&cand_batch).saturating_mul(per_plane_ws);
                    let added_ws = cand_ws.saturating_sub(estimated_working_set_bytes);
                    if cand_ws <= coalesce_ceiling
                        && rss_delta_128.saturating_add(added_ws) <= effective_budget
                    {
                        next_batch = cand_batch;
                        return Ok(AdjustedBatchWindow {
                            next_batch,
                            action: "coalesce".to_string(),
                            rss_delta_bytes: rss_delta,
                            effective_budget_bytes: effective_budget,
                        });
                    }
                }
            }
        }
    }

    Ok(AdjustedBatchWindow {
        next_batch,
        action: "hold".to_string(),
        rss_delta_bytes: rss_delta,
        effective_budget_bytes: effective_budget,
    })
}

/// Repack a contiguous C-order block of bytes (`block_shape` x `itemsize`) into
/// contiguous chunk-tile byte buffers in parallel using Rayon.
pub fn repack_contiguous_tiles(
    src: &[u8],
    block_shape: &[usize],
    tile_shape: &[usize],
    itemsize: usize,
) -> Result<Vec<(Vec<usize>, Vec<u8>)>> {
    use rayon::prelude::*;

    if block_shape.len() != tile_shape.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} block dims", block_shape.len()),
            format!("{} tile dims", tile_shape.len()),
        ));
    }
    if itemsize == 0 {
        return Err(FullposError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    let ndim = block_shape.len();
    let expected_elems: usize = block_shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| FullposError::InvalidArgument("block_shape product overflow".to_string()))?;
    let expected_bytes = expected_elems
        .checked_mul(itemsize)
        .ok_or_else(|| FullposError::InvalidArgument("block byte size overflow".to_string()))?;
    if src.len() != expected_bytes {
        return Err(FullposError::dim_mismatch(
            format!("{expected_bytes} bytes"),
            format!("{} bytes", src.len()),
        ));
    }
    if expected_elems == 0 || ndim == 0 {
        return Ok(Vec::new());
    }

    let mut tile_ranges: Vec<Vec<(usize, usize)>> = Vec::with_capacity(ndim);
    for (&b, &t) in block_shape.iter().zip(tile_shape.iter()) {
        let step = t.max(1);
        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < b {
            let stop = (start + step).min(b);
            ranges.push((start, stop));
            start = stop;
        }
        tile_ranges.push(ranges);
    }

    // Enumerate Cartesian product of tile coordinates.
    let mut coords: Vec<Vec<(usize, usize)>> = vec![Vec::with_capacity(ndim)];
    for axis_ranges in &tile_ranges {
        let mut next = Vec::with_capacity(coords.len() * axis_ranges.len());
        for prefix in &coords {
            for &r in axis_ranges {
                let mut item = prefix.clone();
                item.push(r);
                next.push(item);
            }
        }
        coords = next;
    }

    let mut src_strides = vec![itemsize; ndim];
    for ax in (0..ndim.saturating_sub(1)).rev() {
        src_strides[ax] = src_strides[ax + 1] * block_shape[ax + 1];
    }

    let last_ax = ndim - 1;
    let out: Vec<(Vec<usize>, Vec<u8>)> = coords
        .into_par_iter()
        .map(|bounds| {
            let starts: Vec<usize> = bounds.iter().map(|&(s, _)| s).collect();
            let lens: Vec<usize> = bounds.iter().map(|&(s, e)| e - s).collect();
            let row_bytes = lens[last_ax] * itemsize;
            let n_rows: usize = lens[..last_ax].iter().product();
            let mut buf = vec![0u8; n_rows * row_bytes];

            if ndim == 1 {
                let off = starts[0] * itemsize;
                buf.copy_from_slice(&src[off..off + row_bytes]);
                return (starts, buf);
            }

            let mut idx = vec![0usize; last_ax];
            for r in 0..n_rows {
                let mut src_off = starts[last_ax] * itemsize;
                for ax in 0..last_ax {
                    src_off += (starts[ax] + idx[ax]) * src_strides[ax];
                }
                let dst_off = r * row_bytes;
                buf[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&src[src_off..src_off + row_bytes]);

                for ax in (0..last_ax).rev() {
                    idx[ax] += 1;
                    if idx[ax] < lens[ax] {
                        break;
                    }
                    idx[ax] = 0;
                }
            }
            (starts, buf)
        })
        .collect();

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_meminfo_parses_available_and_fallback() {
        let modern = "\
MemTotal:       65536000 kB
MemFree:         4000000 kB
MemAvailable:   32768000 kB
Buffers:         1000000 kB
Cached:         20000000 kB
";
        assert_eq!(
            parse_proc_meminfo(modern),
            Some((65_536_000 * 1024, 32_768_000 * 1024))
        );

        let legacy = "\
MemTotal:       16384000 kB
MemFree:         2000000 kB
Buffers:          500000 kB
Cached:          4500000 kB
";
        assert_eq!(
            parse_proc_meminfo(legacy),
            Some((16_384_000 * 1024, 7_000_000 * 1024))
        );
        assert_eq!(parse_proc_meminfo("invalid"), None);
    }

    #[test]
    fn proc_status_and_cgroup_parsers_work_across_all_os() {
        let status = "\
Name:\tpython3
State:\tR (running)
VmPeak:\t  512000 kB
VmRSS:\t  262144 kB
";
        assert_eq!(parse_proc_self_status_rss(status), Some(262_144 * 1024));

        let cgroup_hybrid = "\
12:memory:/slurm/uid_1000/job_42
5:cpuacct,cpu:/slurm/uid_1000/job_42
0::/user.slice/user-1000.slice/session-1.scope
";
        assert_eq!(
            parse_proc_self_cgroup(cgroup_hybrid),
            (
                Some("/user.slice/user-1000.slice/session-1.scope".to_string()),
                Some("/slurm/uid_1000/job_42".to_string())
            )
        );
    }

    #[test]
    fn nested_cgroup_v2_and_v1_choose_tightest_ancestor() {
        let v2_levels = vec![
            CgroupLevelSample {
                limit_bytes: None,
                high_bytes: None,
                usage_bytes: Some(12 * GIB),
            },
            CgroupLevelSample {
                limit_bytes: Some(8 * GIB),
                high_bytes: Some(6 * GIB),
                usage_bytes: Some(4 * GIB),
            },
            CgroupLevelSample {
                limit_bytes: None,
                high_bytes: None,
                usage_bytes: Some(GIB),
            },
        ];
        assert_eq!(
            resolve_nested_cgroup_limits(&v2_levels),
            (Some(6 * GIB), Some(4 * GIB), Some(2 * GIB))
        );

        assert_eq!(parse_cgroup_v2_value("max\n"), None);
        assert_eq!(parse_cgroup_v2_value("4294967296\n"), Some(4 * GIB));
        assert_eq!(
            parse_cgroup_v1_limit("9223372036854771712\n", 64 * GIB),
            None
        );
        assert_eq!(
            parse_cgroup_v1_limit("8589934592\n", 64 * GIB),
            Some(8 * GIB)
        );
    }

    #[test]
    fn hpc_scheduler_and_parallelism_parsers() {
        assert_eq!(
            parse_hpc_memory_limit(Some("16384"), None, None, None, 8),
            Some((16_384 * MIB, "linux_slurm"))
        );
        assert_eq!(
            parse_hpc_memory_limit(Some("0"), Some("2048"), Some("4"), None, 8),
            Some((8_192 * MIB, "linux_slurm"))
        );
        assert_eq!(
            parse_hpc_memory_limit(None, None, None, Some("32gb"), 8),
            Some((32 * GIB, "linux_pbs"))
        );
        assert_eq!(parse_parallelism(Some("6"), Some("12"), None, 32), 6);
        assert_eq!(parse_parallelism(None, Some("12"), None, 32), 12);
        assert_eq!(parse_parallelism(None, None, Some("4"), 32), 4);
        assert_eq!(parse_parallelism(None, None, None, 32), 32);
    }

    #[test]
    fn live_probe_system_memory_is_sane() {
        let info = probe_system_memory();
        assert!(info.total_bytes > 0);
        assert!(info.available_bytes > 0);
        assert!(info.total_bytes >= info.available_bytes);
        assert!(info.logical_cpus >= 1);
        #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
        {
            assert_ne!(info.probe_source, "fallback_conservative");
            assert!(info.process_rss_bytes > 0);
        }
    }

    #[test]
    fn consolidate_chunks_u128_overflow_safe_and_aligned() {
        let shape = [100_000_000, 100_000, 180, 360];
        let base = [4, 2, 180, 360];
        let max_bytes: u128 = 512 * MIB_128;
        let out = consolidate_chunks(&shape, &base, 4, max_bytes, None, None).unwrap();
        assert_eq!(out[2], 180);
        assert_eq!(out[3], 360);
        assert_eq!(out[0] % 4, 0);
        assert_eq!(out[1] % 2, 0);
        assert!(checked_prod_u128(&out) * 4 <= max_bytes);
    }

    #[test]
    fn multistage_solver_picks_two_stage_for_orthogonal_transpose() {
        // Spatial planes (1, 1, 128, 256) -> timeseries (256, 8, 1, 1) under tight 4 MiB cap
        let shape = [256, 8, 128, 256];
        let src_c = [1, 1, 128, 256];
        let tgt_c = [256, 8, 1, 1];
        let plan = multistage_rechunking_plan(&shape, &src_c, &tgt_c, 4, 4 * MIB_128).unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert!(plan.peak_working_set_bytes <= 4 * MIB_128);
        assert_eq!(plan.stages[1].write_chunks, vec![256, 8, 1, 1]);
    }

    #[test]
    fn dynamic_planner_selects_all_three_strategies_and_governor_shrinks() {
        let fake_mem = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 8,
            probe_source: "mock".to_string(),
        };

        // 1. Direct single pass
        let p_direct = plan_streaming_rechunk(
            &[12, 4],
            208,
            &[16, 32],
            4,
            1,
            Some(&[3, 4]),
            None,
            None,
            None,
            None,
            true,
            false,
            Some(&fake_mem),
        )
        .unwrap();
        assert_eq!(p_direct.strategy, "direct_single_pass");
        assert!(p_direct.shard_chunks.is_none());
        assert!(p_direct.temp_stages.is_empty());

        // 2. Zarr v3 sharded zero-temp orthogonal
        let p_shard = plan_streaming_rechunk(
            &[12, 2],
            208,
            &[16, 32],
            4,
            1,
            Some(&[2, 2]),
            Some(&[12, 1]),
            Some(&[4, 8]),
            None,
            Some(16 * MIB_128),
            true,
            false,
            Some(&fake_mem),
        )
        .unwrap();
        assert_eq!(p_shard.strategy, "zarr_v3_sharded");
        assert!(p_shard.temp_stages.is_empty());
        let shards = p_shard.shard_chunks.as_ref().unwrap();
        for (&s, &c) in shards.iter().zip(p_shard.write_chunks.iter()) {
            assert_eq!(s % c, 0);
        }

        // 3. Two-stage temp_store when orthogonal target exceeds budget
        let p_spill = plan_streaming_rechunk(
            &[64, 4],
            4096,
            &[128, 256],
            8,
            1,
            Some(&[1, 1]),
            Some(&[64, 4]),
            Some(&[4, 4]),
            None,
            Some(4 * MIB_128),
            true,
            false,
            Some(&fake_mem),
        )
        .unwrap();
        assert_eq!(p_spill.strategy, "two_stage_temp_store");
        assert!(!p_spill.temp_stages.is_empty());
        assert_eq!(p_spill.write_chunks, vec![64, 4, 4, 4]);

        // 4. Closed-loop RSS governor shrinkage preserves alignment
        let adj = adjust_batch_window(
            &[8, 4],
            &[2, 2],
            &[64, 4],
            100 * MIB,
            109 * MIB,
            512 * MIB,
            10 * MIB_128,
            2 * MIB_128,
            true,
        )
        .unwrap();
        assert_eq!(adj.action, "shrink");
        assert_eq!(adj.next_batch, vec![4, 4]);
        assert_eq!(adj.next_batch[0] % 2, 0);
    }

    #[test]
    fn repack_contiguous_tiles_roundtrip() {
        // (2, 3, 4) u32 array split into (1, 2, 2) tiles
        let mut src = Vec::new();
        for v in 0u32..24 {
            src.extend_from_slice(&v.to_ne_bytes());
        }
        let tiles = repack_contiguous_tiles(&src, &[2, 3, 4], &[1, 2, 2], 4).unwrap();
        assert_eq!(tiles.len(), 8);
        // Tile at (1, 2, 2) has shape (1, 1, 2) containing values [22, 23]
        let last = tiles.iter().find(|(s, _)| s == &[1, 2, 2]).unwrap();
        let (chunks, _) = last.1.as_chunks::<4>();
        let vals: Vec<u32> = chunks.iter().map(|&c| u32::from_ne_bytes(c)).collect();
        assert_eq!(vals, vec![22, 23]);
    }
}

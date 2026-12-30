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

use std::collections::BTreeMap;

use crate::{FullposError, Result};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const MIB_128: u128 = 1024 * 1024;
const LOW_RAM_SINGLE_WORKER_CEILING: u64 = 32 * GIB;
const ULTRA_LOW_RAM_AVAILABLE_CEILING: u64 = 4 * GIB;
const DEFAULT_WORKER_MIN_BUDGET: u128 = 64 * MIB_128;

/// Tunable policy thresholds and hardware ceilings for the streaming/worker planner and
/// closed-loop RSS governors.
///
/// Defaults preserve the calibrated safety margins (`0.70` node headroom, `0.50` auto budget,
/// `0.80` shrink high watermark, `2.0x` & `0.45` spike guard, `0.25` / `0.35` regrow ratios,
/// `32 GiB` / `4 GiB` low-RAM guards, `64 MiB` worker floor, and `auto` Pareto knee cap).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannerPolicy {
    pub node_headroom_ratio: f64,
    pub auto_budget_ratio: f64,
    pub high_watermark_ratio: f64,
    pub spike_multiplier: f64,
    pub spike_budget_ratio: f64,
    pub batch_coalesce_ratio: f64,
    pub vertical_grow_ratio: f64,
    pub low_ram_ceiling_bytes: u64,
    pub ultra_low_ram_ceiling_bytes: u64,
    pub worker_min_budget_bytes: u64,
    pub knee_cap_bytes: Option<u64>,
    pub knee_cap_per_cpu_bytes: u64,
    pub knee_cap_min_bytes: u64,
    pub knee_cap_max_bytes: u64,
}

impl Default for PlannerPolicy {
    fn default() -> Self {
        Self {
            node_headroom_ratio: 0.70,
            auto_budget_ratio: 0.50,
            high_watermark_ratio: 0.80,
            spike_multiplier: 2.0,
            spike_budget_ratio: 0.45,
            batch_coalesce_ratio: 0.25,
            vertical_grow_ratio: 0.35,
            low_ram_ceiling_bytes: LOW_RAM_SINGLE_WORKER_CEILING,
            ultra_low_ram_ceiling_bytes: ULTRA_LOW_RAM_AVAILABLE_CEILING,
            worker_min_budget_bytes: DEFAULT_WORKER_MIN_BUDGET as u64,
            knee_cap_bytes: None,
            knee_cap_per_cpu_bytes: 8 * MIB,
            knee_cap_min_bytes: 64 * MIB,
            knee_cap_max_bytes: 256 * MIB,
        }
    }
}

impl PlannerPolicy {
    /// Validate that all ratios, multipliers, and byte caps lie within safe bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, r) in [
            ("node_headroom_ratio", self.node_headroom_ratio),
            ("auto_budget_ratio", self.auto_budget_ratio),
            ("high_watermark_ratio", self.high_watermark_ratio),
            ("spike_budget_ratio", self.spike_budget_ratio),
            ("batch_coalesce_ratio", self.batch_coalesce_ratio),
            ("vertical_grow_ratio", self.vertical_grow_ratio),
        ] {
            if !r.is_finite() || r <= 0.0 || r > 1.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PlannerPolicy.{name} must lie in (0.0, 1.0], got {r}"
                )));
            }
        }
        if !self.spike_multiplier.is_finite() || self.spike_multiplier <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PlannerPolicy.spike_multiplier must be finite and > 0.0, got {}",
                self.spike_multiplier
            )));
        }
        if self.worker_min_budget_bytes == 0 {
            return Err(FullposError::InvalidArgument(
                "PlannerPolicy.worker_min_budget_bytes must be >= 1".to_string(),
            ));
        }
        if let Some(cap) = self.knee_cap_bytes {
            if cap == 0 {
                return Err(FullposError::InvalidArgument(
                    "PlannerPolicy.knee_cap_bytes must be >= 1 when set".to_string(),
                ));
            }
        }
        if self.knee_cap_per_cpu_bytes == 0 {
            return Err(FullposError::InvalidArgument(
                "PlannerPolicy.knee_cap_per_cpu_bytes must be >= 1".to_string(),
            ));
        }
        if self.knee_cap_min_bytes == 0 {
            return Err(FullposError::InvalidArgument(
                "PlannerPolicy.knee_cap_min_bytes must be >= 1".to_string(),
            ));
        }
        if self.knee_cap_max_bytes < self.knee_cap_min_bytes {
            return Err(FullposError::InvalidArgument(format!(
                "PlannerPolicy.knee_cap_max_bytes ({}) must be >= knee_cap_min_bytes ({})",
                self.knee_cap_max_bytes, self.knee_cap_min_bytes
            )));
        }
        Ok(())
    }
}

/// Overflow-safe `u128` ratio multiplication using exact basis-point integer arithmetic
/// whenever `ratio` represents exact 1/10000 steps (reproducing integer `* p / 100`
/// bit-for-bit up to `u128::MAX`), with high-range float fallback otherwise.
#[inline]
fn scale_u128_by_ratio(val: u128, ratio: f64) -> u128 {
    if val == 0 || !ratio.is_finite() || ratio <= 0.0 {
        return 0;
    }
    if (ratio - 1.0).abs() <= 1.0e-15 {
        return val;
    }
    let bps_f = ratio * 10_000.0;
    let bps_round = bps_f.round();
    if (bps_f - bps_round).abs() <= 1.0e-9 && bps_round >= 0.0 && bps_round <= 10_000.0 {
        let bps = bps_round as u128;
        return (val / 10_000)
            .saturating_mul(bps)
            .saturating_add(((val % 10_000).saturating_mul(bps)) / 10_000);
    }
    let prod = (val as f64) * ratio;
    if !prod.is_finite() || prod <= 0.0 {
        0
    } else if prod >= (u128::MAX as f64) {
        u128::MAX
    } else {
        prod.floor() as u128
    }
}

#[inline]
fn scale_u128_by_multiplier(val: u128, mult: f64) -> u128 {
    if val == 0 || !mult.is_finite() || mult <= 0.0 {
        return 0;
    }
    let rounded = mult.round();
    if (mult - rounded).abs() <= 1.0e-12 && rounded >= 1.0 && rounded <= 1_000_000.0 {
        return val.saturating_mul(rounded as u128);
    }
    let prod = (val as f64) * mult;
    if !prod.is_finite() || prod <= 0.0 {
        0
    } else if prod >= (u128::MAX as f64) {
        u128::MAX
    } else {
        prod.floor() as u128
    }
}

/// Optional streaming accumulator memory sizing passed to worker-pool planning.
///
/// Mirrors the `estimate_memory_bytes(1)` tuple reported by vertical streaming
/// accumulators (`state_bytes` retained across chunks, `per_level_input_bytes`
/// per slab level, and `tile_scratch_bytes` per tile). When `clamp_low_ram` is
/// enabled, [`plan_worker_pool_with_streaming_env`] reserves an extra
/// `state_bytes` finalization headroom so non-consuming `finalize()` calls do
/// not push RSS into swap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamingSizing {
    pub state_bytes: u64,
    pub per_level_input_bytes: u64,
    pub tile_scratch_bytes: u64,
}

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
    /// Effective HPC scheduler memory ceiling (`SLURM_*` / `PBS_VMEM` / `LSB_*` / `SGE_*` / Job Object) in bytes.
    pub scheduler_limit_bytes: Option<u64>,
    /// Effective logical CPU concurrency (`RAYON_NUM_THREADS`, scheduler allocation, or hardware).
    pub logical_cpus: usize,
    /// Compressed memory footprint in bytes when reported by OS VM statistics (e.g. macOS compressor).
    pub compressed_bytes: Option<u64>,
    /// Physical CPU core count (excluding SMT siblings), bounded by `logical_cpus`.
    pub physical_cpus: usize,
    /// Host NUMA node count (`>= 1`).
    pub numa_nodes: usize,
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
///
/// Emitted by [`plan_streaming_rechunk_with_topology_env`]; selects
/// `"direct_single_pass"`, `"zarr_v3_sharded"`, or `"two_stage_temp_store"`
/// within `budget_bytes` and `pareto_cap_bytes` so out-of-core execution avoids
/// OS swap while keeping outer chunk I/O aligned.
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
    pub num_workers: usize,
    pub rayon_threads_per_worker: usize,
    pub single_process_rayon_threads: usize,
    pub prefetch_buffers: usize,
    pub extra_private_bytes: u64,
    pub shared_mmap_bytes: u64,
    pub vertical_chunk_levels: Option<usize>,
    pub oversubscribed: bool,
    pub warnings: Vec<String>,
}

/// Multi-worker process and Rayon thread pool sizing plan.
///
/// Enforces zero-swap personal-machine safety (`<= 32 GiB` total RAM clamps
/// `num_workers = 1` while sizing `vertical_chunk_levels` strictly from
/// `per_worker_budget_bytes`, working-set headroom, and `storage_chunk_levels`),
/// accounts for host-wide `shared_mmap_bytes` once rather than per worker, and emits
/// `env_recommendations` (`FULLPOS_NUM_WORKERS`, `RAYON_NUM_THREADS`,
/// `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerPoolPlan {
    pub probe_source: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub logical_cpus: usize,
    pub physical_cpus: usize,
    pub numa_nodes: usize,
    pub numa_aligned: bool,
    pub num_workers: usize,
    pub rayon_threads_per_worker: usize,
    pub per_worker_budget_bytes: u128,
    pub estimated_total_rss_bytes: u128,
    pub shared_mmap_bytes: u64,
    pub prefetch_buffers: usize,
    pub storage_chunk_levels: Option<usize>,
    pub vertical_chunk_levels: Option<usize>,
    pub task_count: Option<usize>,
    pub waves: Option<usize>,
    pub oversubscribed: bool,
    pub low_ram_clamped: bool,
    pub env_recommendations: BTreeMap<String, String>,
    pub warnings: Vec<String>,
}

/// Result of closed-loop runtime RSS governor adjustment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedBatchWindow {
    pub next_batch: Vec<u64>,
    pub action: String,
    pub rss_delta_bytes: u64,
    pub effective_budget_bytes: u128,
}

/// Result of closed-loop vertical chunk level adjustment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedVerticalChunkLevels {
    pub next_chunk_levels: usize,
    pub action: String,
    pub rss_delta_bytes: u64,
    pub effective_budget_bytes: u128,
}

/// Parse Slurm CPU allocation string (e.g. `"16"`, `"16(x2)"`, `"16(x2),8"`, `"4,4"`)
/// for a given `node_id` (from `SLURM_NODEID`, defaulting to `0`).
pub fn parse_slurm_cpu_count(raw: &str, node_id: usize) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut expanded: Vec<usize> = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(open_idx) = t.find("(x") {
            let count_str = t[..open_idx].trim();
            let rest = t[open_idx + 2..].trim();
            let repeat_str = rest.strip_suffix(')')?;
            let count = count_str.parse::<usize>().ok()?;
            let repeat = repeat_str.trim().parse::<usize>().ok()?;
            if count == 0 || repeat == 0 {
                return None;
            }
            for _ in 0..repeat.min(1024) {
                expanded.push(count);
            }
        } else {
            let count = t.parse::<usize>().ok()?;
            if count == 0 {
                return None;
            }
            expanded.push(count);
        }
    }
    if expanded.is_empty() {
        None
    } else {
        expanded
            .get(node_id)
            .copied()
            .or_else(|| expanded.first().copied())
    }
}

/// Parse LSF `LSB_MCPU_HOSTS` (`"hostA 8 hostB 16"`) returning local-host CPU slots.
pub fn parse_lsf_mcpu_hosts(raw: &str, local_hostname: Option<&str>) -> Option<usize> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() < 2 || !tokens.len().is_multiple_of(2) {
        return None;
    }
    let short_local = local_hostname.map(|h| h.split('.').next().unwrap_or(h));
    let mut first_val: Option<usize> = None;
    for &[host, raw_slots] in tokens.as_chunks::<2>().0 {
        let slots = raw_slots.parse::<usize>().ok().filter(|&n| n > 0)?;
        if first_val.is_none() {
            first_val = Some(slots);
        }
        if let Some(local) = local_hostname {
            let host_short = host.split('.').next().unwrap_or(host);
            if host == local || short_local == Some(host_short) {
                return Some(slots);
            }
        }
    }
    first_val
}

/// Parse effective CPU concurrency from environment strings and hardware count.
pub fn parse_parallelism(
    rayon_threads: Option<&str>,
    slurm_cpus: Option<&str>,
    pbs_ncpus: Option<&str>,
    hw_cpus: usize,
) -> usize {
    if let Some(n) = parse_positive_usize_opt(rayon_threads) {
        return n;
    }
    if let Some(raw) = slurm_cpus {
        if let Some(n) = parse_slurm_cpu_count(raw, 0) {
            return n;
        }
    }
    if let Some(n) = parse_positive_usize_opt(pbs_ncpus) {
        return n;
    }
    hw_cpus.max(1)
}

/// Determine host/scheduler CPU allocation excluding per-process `RAYON_NUM_THREADS`.
pub fn allocation_parallelism(
    slurm_cpus_per_task: Option<&str>,
    slurm_cpus_on_node: Option<&str>,
    pbs_ncpus: Option<&str>,
    hw_cpus: usize,
) -> usize {
    allocation_parallelism_full(
        slurm_cpus_per_task,
        slurm_cpus_on_node,
        None,
        pbs_ncpus,
        None,
        None,
        None,
        None,
        hw_cpus,
    )
}

/// Determine host/scheduler CPU allocation across Slurm, PBS, LSF, and SGE/UGE.
#[allow(clippy::too_many_arguments)]
pub fn allocation_parallelism_full(
    slurm_cpus_per_task: Option<&str>,
    slurm_cpus_on_node: Option<&str>,
    slurm_node_id: Option<&str>,
    pbs_ncpus: Option<&str>,
    lsf_djob_numproc: Option<&str>,
    lsf_mcpu_hosts: Option<&str>,
    local_hostname: Option<&str>,
    sge_nslots: Option<&str>,
    hw_cpus: usize,
) -> usize {
    let node_id = slurm_node_id
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    for raw in [slurm_cpus_per_task, slurm_cpus_on_node]
        .into_iter()
        .flatten()
    {
        if let Some(n) = parse_slurm_cpu_count(raw, node_id) {
            return n;
        }
    }
    if let Some(n) = parse_positive_usize_opt(pbs_ncpus) {
        return n;
    }
    if let Some(raw) = lsf_mcpu_hosts {
        if let Some(n) = parse_lsf_mcpu_hosts(raw, local_hostname) {
            return n;
        }
    }
    if let Some(n) = parse_positive_usize_opt(lsf_djob_numproc) {
        return n;
    }
    if let Some(n) = parse_positive_usize_opt(sge_nslots) {
        return n;
    }
    hw_cpus.max(1)
}

/// Probe live scheduler CPU allocation (`SLURM_*`, `PBS_NCPUS`, `LSB_*`, `NSLOTS`), falling back to `std::thread::available_parallelism`.
///
/// Rationale: prevents oversubscribing shared HPC nodes when job-scheduler quotas allocate
/// fewer cores than visible host hardware threads.
pub fn probe_allocation_parallelism() -> usize {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let slurm_task = std::env::var("SLURM_CPUS_PER_TASK").ok();
    let slurm_node = std::env::var("SLURM_CPUS_ON_NODE").ok();
    let slurm_nodeid = std::env::var("SLURM_NODEID").ok();
    let pbs_env = std::env::var("PBS_NCPUS").ok();
    let lsf_djob = std::env::var("LSB_DJOB_NUMPROC").ok();
    let lsf_hosts = std::env::var("LSB_MCPU_HOSTS").ok();
    let hostname = if lsf_hosts.is_some() {
        std::env::var("HOSTNAME").ok()
    } else {
        None
    };
    let nslots = std::env::var("NSLOTS").ok();
    allocation_parallelism_full(
        slurm_task.as_deref(),
        slurm_node.as_deref(),
        slurm_nodeid.as_deref(),
        pbs_env.as_deref(),
        lsf_djob.as_deref(),
        lsf_hosts.as_deref(),
        hostname.as_deref(),
        nslots.as_deref(),
        hw,
    )
}

/// Resolve effective worker count from explicit `num_workers`, `FULLPOS_NUM_WORKERS`,
/// or `SKYBORN_NUM_WORKERS` fallback.
pub fn resolve_num_workers_from_env_pair(
    explicit: Option<usize>,
    fullpos_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> Result<usize> {
    if let Some(w) = explicit {
        if w == 0 {
            return Err(FullposError::InvalidArgument(
                "num_workers must be positive".to_string(),
            ));
        }
        return Ok(w);
    }
    for (name, raw_opt) in [
        ("FULLPOS_NUM_WORKERS", fullpos_env),
        ("SKYBORN_NUM_WORKERS", skyborn_env),
    ] {
        if let Some(raw) = raw_opt {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(w) = trimmed.parse::<usize>() {
                    if w > 0 {
                        return Ok(w);
                    }
                }
                return Err(FullposError::InvalidArgument(format!(
                    "{name} must be a positive integer, got {trimmed:?}"
                )));
            }
        }
    }
    Ok(1)
}

/// Resolve effective worker count from explicit `num_workers` or `FULLPOS_NUM_WORKERS` value.
pub fn resolve_num_workers_from_env(
    explicit: Option<usize>,
    env_val: Option<&str>,
) -> Result<usize> {
    resolve_num_workers_from_env_pair(explicit, env_val, None)
}

fn read_workers_env() -> Option<String> {
    std::env::var("FULLPOS_NUM_WORKERS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("SKYBORN_NUM_WORKERS")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
}

/// Parse `FULLPOS_MAX_MEM_BYTES` into bytes (accepting raw integer bytes or size suffixes).
pub fn parse_max_mem_env(raw: Option<&str>) -> Option<u128> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = s.parse::<u128>() {
        return (v > 0).then_some(v);
    }
    parse_memory_size_string(s, false).map(|v| v as u128)
}

fn read_max_mem_env() -> Option<u128> {
    let raw = std::env::var("FULLPOS_MAX_MEM_BYTES").ok();
    parse_max_mem_env(raw.as_deref())
}

/// Resolve effective worker count from explicit `num_workers`, `FULLPOS_NUM_WORKERS`,
/// or `SKYBORN_NUM_WORKERS`.
pub fn resolve_num_workers(explicit: Option<usize>) -> Result<usize> {
    let env_val = read_workers_env();
    resolve_num_workers_from_env(explicit, env_val.as_deref())
}

fn parse_positive_usize_opt(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Determine effective CPU concurrency from `RAYON_NUM_THREADS`,
/// `SLURM_CPUS_PER_TASK` / `SLURM_CPUS_ON_NODE`, `PBS_NCPUS`, `LSB_*`, `NSLOTS`, and hardware.
pub fn effective_parallelism() -> usize {
    let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
    if let Some(n) = parse_positive_usize_opt(rayon_env.as_deref()) {
        return n;
    }
    probe_allocation_parallelism()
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

/// Parse LSF memory limit (`LSB_MAX_MEM_RUSAGE`) honoring `LSF_UNIT_FOR_LIMITS`
/// (`KB`/`MB`/`GB`/`TB`; LSF defaults to KiB when bare integer is given).
pub fn parse_lsf_memory_limit(raw: &str, unit_for_limits: Option<&str>) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let has_alpha = s.chars().any(|c| c.is_ascii_alphabetic());
    if has_alpha {
        return parse_memory_size_string(s, false);
    }
    let mult_str = match unit_for_limits
        .map(|u| u.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("b") => "b",
        Some("m") | Some("mb") | Some("mib") => "m",
        Some("g") | Some("gb") | Some("gib") => "g",
        Some("t") | Some("tb") | Some("tib") => "t",
        _ => "k",
    };
    parse_memory_size_string(&format!("{s}{mult_str}"), false)
}

/// Parse SGE/UGE `SGE_HGR_h_vmem` (or `h_vmem`) string into bytes.
pub fn parse_sge_h_vmem(raw: &str) -> Option<u64> {
    let mut best: Option<u64> = None;
    for tok in raw.split([',', ';', ' ']) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(b) = parse_memory_size_string(t, true) {
            best = Some(best.map_or(b, |p| p.min(b)));
        }
    }
    best
}

/// Resolve HPC batch scheduler memory limits (`SLURM_*`, `PBS_VMEM`, `LSB_MAX_MEM_RUSAGE`, `SGE_HGR_h_vmem`).
pub fn parse_hpc_memory_limit(
    slurm_mem_per_node: Option<&str>,
    slurm_mem_per_cpu: Option<&str>,
    slurm_cpus: Option<&str>,
    pbs_vmem: Option<&str>,
    logical_cpus: usize,
) -> Option<(u64, &'static str)> {
    parse_hpc_memory_limit_full(
        slurm_mem_per_node,
        slurm_mem_per_cpu,
        slurm_cpus,
        None,
        pbs_vmem,
        None,
        None,
        None,
        logical_cpus,
    )
}

/// Resolve HPC batch scheduler memory limits across Slurm, PBS, LSF, and SGE/UGE.
#[allow(clippy::too_many_arguments)]
pub fn parse_hpc_memory_limit_full(
    slurm_mem_per_node: Option<&str>,
    slurm_mem_per_cpu: Option<&str>,
    slurm_cpus: Option<&str>,
    slurm_node_id: Option<&str>,
    pbs_vmem: Option<&str>,
    lsf_max_mem_rusage: Option<&str>,
    lsf_unit_for_limits: Option<&str>,
    sge_h_vmem: Option<&str>,
    logical_cpus: usize,
) -> Option<(u64, &'static str)> {
    let mut best: Option<(u64, &'static str)> = None;
    let node_id = slurm_node_id
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

    if let Some(raw) = slurm_mem_per_node {
        if let Some(bytes) = parse_memory_size_string(raw, true) {
            best = Some((bytes, "linux_slurm"));
        }
    }

    if let Some(raw) = slurm_mem_per_cpu {
        if let Some(per_cpu) = parse_memory_size_string(raw, true) {
            let cpus = slurm_cpus
                .and_then(|s| parse_slurm_cpu_count(s, node_id))
                .filter(|&c| c > 0)
                .unwrap_or(logical_cpus.max(1)) as u64;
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

    if let Some(raw) = lsf_max_mem_rusage {
        if let Some(bytes) = parse_lsf_memory_limit(raw, lsf_unit_for_limits) {
            best = Some(match best {
                Some((prev, prev_src)) if prev <= bytes => (prev, prev_src),
                _ => (bytes, "linux_lsf"),
            });
        }
    }

    if let Some(raw) = sge_h_vmem {
        if let Some(bytes) = parse_sge_h_vmem(raw) {
            best = Some(match best {
                Some((prev, prev_src)) if prev <= bytes => (prev, prev_src),
                _ => (bytes, "linux_sge"),
            });
        }
    }

    best
}

/// Parse Linux `/sys/devices/system/node/online` range list (e.g. `"0"`, `"0-1"`, `"0,2-3"`).
pub fn parse_linux_numa_online(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut count = 0usize;
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let lo = a.trim().parse::<usize>().ok()?;
            let hi = b.trim().parse::<usize>().ok()?;
            if hi < lo {
                return None;
            }
            count = count.saturating_add(hi - lo + 1);
        } else {
            let _ = p.parse::<usize>().ok()?;
            count = count.saturating_add(1);
        }
    }
    (count > 0).then_some(count)
}

/// Parse Linux `/proc/cpuinfo` text to estimate physical core count (excluding SMT siblings).
pub fn parse_linux_cpuinfo_physical_cores(content: &str) -> Option<usize> {
    let mut pairs: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    let mut phys_cores_by_socket: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cur_phys: Option<usize> = None;
    let mut cur_core: Option<usize> = None;
    let mut cur_cpu_cores: Option<usize> = None;

    let flush_block = |cur_phys: &mut Option<usize>,
                       cur_core: &mut Option<usize>,
                       cur_cpu_cores: &mut Option<usize>,
                       pairs: &mut std::collections::BTreeSet<(usize, usize)>,
                       phys_cores_by_socket: &mut BTreeMap<usize, usize>| {
        if let (Some(p), Some(c)) = (*cur_phys, *cur_core) {
            pairs.insert((p, c));
        }
        if let (Some(p), Some(cc)) = (*cur_phys, *cur_cpu_cores) {
            if cc > 0 {
                phys_cores_by_socket
                    .entry(p)
                    .and_modify(|v| *v = (*v).max(cc))
                    .or_insert(cc);
            }
        }
        *cur_phys = None;
        *cur_core = None;
        *cur_cpu_cores = None;
    };

    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() {
            flush_block(
                &mut cur_phys,
                &mut cur_core,
                &mut cur_cpu_cores,
                &mut pairs,
                &mut phys_cores_by_socket,
            );
            continue;
        }
        if let Some((k, v)) = t.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "physical id" => cur_phys = val.parse::<usize>().ok(),
                "core id" => cur_core = val.parse::<usize>().ok(),
                "cpu cores" => cur_cpu_cores = val.parse::<usize>().ok(),
                _ => {}
            }
        }
    }
    flush_block(
        &mut cur_phys,
        &mut cur_core,
        &mut cur_cpu_cores,
        &mut pairs,
        &mut phys_cores_by_socket,
    );

    if !pairs.is_empty() {
        return Some(pairs.len());
    }
    if !phys_cores_by_socket.is_empty() {
        let sum: usize = phys_cores_by_socket.values().copied().sum();
        if sum > 0 {
            return Some(sum);
        }
    }
    None
}

/// Compute effective macOS available bytes after accounting for compressed memory pressure.
pub fn macos_effective_available_bytes(
    total_bytes: u64,
    page_size: u64,
    free_count: u64,
    inactive_count: u64,
    purgeable_count: u64,
    wire_count: u64,
    compressor_page_count: u64,
) -> (u64, u64) {
    let ps = page_size.max(4096);
    let free_inactive_purgeable = free_count
        .saturating_add(inactive_count)
        .saturating_add(purgeable_count);
    let compressed_bytes = compressor_page_count.saturating_mul(ps);
    let wired_and_compressed = wire_count
        .saturating_mul(ps)
        .saturating_add(compressed_bytes);
    let swap_safe_ceiling = total_bytes.saturating_sub(wired_and_compressed);
    let raw_avail = free_inactive_purgeable
        .saturating_mul(ps)
        .min(swap_safe_ceiling)
        .min(total_bytes);
    let effective = if compressed_bytes == 0 || raw_avail == 0 {
        raw_avail
    } else {
        let discount = if compressed_bytes >= total_bytes / 4 {
            compressed_bytes
        } else {
            compressed_bytes / 2
        };
        raw_avail.saturating_sub(discount)
    };
    (effective.min(total_bytes), compressed_bytes)
}

/// Apply optional Windows Job Object memory limits onto GlobalMemoryStatusEx snapshot.
pub fn apply_windows_job_limit(
    total_bytes: u64,
    available_bytes: u64,
    process_rss_bytes: u64,
    job_memory_limit: Option<u64>,
    process_memory_limit: Option<u64>,
) -> (u64, u64, Option<u64>, &'static str) {
    let bound = match (
        job_memory_limit.filter(|&v| v > 0),
        process_memory_limit.filter(|&v| v > 0),
    ) {
        (Some(j), Some(p)) => Some(j.min(p)),
        (Some(j), None) => Some(j),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    };
    if let Some(lim) = bound {
        let new_total = total_bytes.min(lim);
        let job_avail = lim.saturating_sub(process_rss_bytes);
        if job_avail < available_bytes || lim < total_bytes {
            return (
                new_total,
                available_bytes.min(job_avail).min(new_total),
                Some(lim),
                "windows_job_object",
            );
        }
        return (
            new_total,
            available_bytes.min(new_total),
            Some(lim),
            "windows_global_memory_status",
        );
    }
    (
        total_bytes,
        available_bytes.min(total_bytes),
        None,
        "windows_global_memory_status",
    )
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
    let slurm_nodeid = std::env::var("SLURM_NODEID").ok();
    let pbs_vmem = std::env::var("PBS_VMEM")
        .ok()
        .or_else(|| std::env::var("PBS_RESC_MEM").ok());
    let lsf_mem = std::env::var("LSB_MAX_MEM_RUSAGE").ok();
    let lsf_unit = std::env::var("LSF_UNIT_FOR_LIMITS").ok();
    let sge_vmem = std::env::var("SGE_HGR_h_vmem").ok();
    let sched = parse_hpc_memory_limit_full(
        slurm_node.as_deref(),
        slurm_cpu.as_deref(),
        slurm_cpus.as_deref(),
        slurm_nodeid.as_deref(),
        pbs_vmem.as_deref(),
        lsf_mem.as_deref(),
        lsf_unit.as_deref(),
        sge_vmem.as_deref(),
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

    static LINUX_TOPOLOGY: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let &(raw_phys, numa_nodes) = LINUX_TOPOLOGY.get_or_init(|| {
        let phys = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|s| parse_linux_cpuinfo_physical_cores(&s))
            .unwrap_or(0);
        let numa = std::fs::read_to_string("/sys/devices/system/node/online")
            .ok()
            .and_then(|s| parse_linux_numa_online(&s))
            .or_else(|| {
                std::fs::read_dir("/sys/devices/system/node")
                    .ok()
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .filter(|e| {
                                let name = e.file_name();
                                let s = name.to_string_lossy();
                                s.starts_with("node") && s[4..].chars().all(|c| c.is_ascii_digit())
                            })
                            .count()
                    })
                    .filter(|&c| c > 0)
            })
            .unwrap_or(1);
        (phys, numa)
    });
    let physical_cpus = if raw_phys > 0 {
        raw_phys.clamp(1, logical_cpus.max(1))
    } else {
        logical_cpus.max(1)
    };

    SystemMemoryInfo {
        total_bytes,
        available_bytes,
        process_rss_bytes,
        cgroup_limit_bytes,
        cgroup_usage_bytes,
        scheduler_limit_bytes,
        logical_cpus,
        compressed_bytes: None,
        physical_cpus,
        numa_nodes,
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

    /// Probe macOS physical RAM, VM page availability (including compressor pages), task RSS, and physical CPU count.
    pub fn probe() -> SystemMemoryInfo {
        let logical_cpus = effective_parallelism();

        let mut total_bytes: u64 = 0;
        let mut size = core::mem::size_of::<u64>();
        // SAFETY: `b"hw.memsize\0"` is NUL-terminated and `total_bytes`/`size` point to valid initialized stack storage.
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

        // SAFETY: `mach_host_self()` returns a send right to the host port with no pointer arguments.
        let host = unsafe { mach_host_self() };
        let mut page_size: usize = 0;
        // SAFETY: `page_size` is valid aligned writable stack storage passed for output.
        let page_ok = unsafe { host_page_size(host, &mut page_size) == 0 };
        if !page_ok || page_size == 0 {
            page_size = 4096;
        }

        let mut vm_stat = VmStatistics64Rev1::default();
        let mut vm_count =
            (core::mem::size_of::<VmStatistics64Rev1>() / core::mem::size_of::<i32>()) as u32;
        // SAFETY: `vm_stat` is zero-initialized `repr(C)` storage matching `vm_count` `i32` words.
        let vm_ok = unsafe {
            host_statistics64(
                host,
                HOST_VM_INFO64,
                (&mut vm_stat as *mut VmStatistics64Rev1).cast::<i32>(),
                &mut vm_count,
            ) == 0
        };

        let (available_bytes, compressed_bytes) = if vm_ok {
            super::macos_effective_available_bytes(
                total_bytes,
                page_size as u64,
                vm_stat.free_count as u64,
                vm_stat.inactive_count as u64,
                vm_stat.purgeable_count as u64,
                vm_stat.wire_count as u64,
                vm_stat.compressor_page_count as u64,
            )
        } else {
            return fallback_memory_info(logical_cpus);
        };

        static MACOS_PHYS_CPUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let raw_phys = *MACOS_PHYS_CPUS.get_or_init(|| {
            let mut phys_u32: u32 = 0;
            let mut phys_size = core::mem::size_of::<u32>();
            // SAFETY: `b"hw.physicalcpu\0"` is NUL-terminated and `phys_u32`/`phys_size` are valid writable stack storage.
            let phys_ok = unsafe {
                sysctlbyname(
                    b"hw.physicalcpu\0".as_ptr().cast::<c_char>(),
                    (&mut phys_u32 as *mut u32).cast::<c_void>(),
                    &mut phys_size,
                    core::ptr::null(),
                    0,
                ) == 0
            };
            if phys_ok {
                phys_u32 as usize
            } else {
                0
            }
        });
        let physical_cpus = if raw_phys > 0 {
            raw_phys.clamp(1, logical_cpus.max(1))
        } else {
            logical_cpus.max(1)
        };

        let mut tinfo = MachTaskBasicInfo::default();
        let mut tcount =
            (core::mem::size_of::<MachTaskBasicInfo>() / core::mem::size_of::<i32>()) as u32;
        // SAFETY: `mach_task_self()` yields the valid current task port and `tinfo`/`tcount` match `MachTaskBasicInfo` layout.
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
            compressed_bytes: Some(compressed_bytes),
            physical_cpus,
            numa_nodes: 1,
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

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
    const RELATION_PROCESSOR_CORE: u32 = 0;

    const _: () = assert!(core::mem::size_of::<MemoryStatusEx>() == 64);
    const _: () = assert!(
        core::mem::size_of::<ProcessMemoryCounters>() == 8 + 8 * core::mem::size_of::<usize>()
    );
    const _: () = assert!(
        core::mem::size_of::<JobObjectExtendedLimitInformation>()
            == if core::mem::size_of::<usize>() == 8 {
                144
            } else {
                112
            }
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
        fn QueryInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *mut c_void,
            cb_job_object_information_length: u32,
            lp_return_length: *mut u32,
        ) -> i32;
        fn GetNumaHighestNodeNumber(highest_node_number: *mut u32) -> i32;
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }

    /// Probe Windows physical RAM, process working set, and active Job Object memory/CPU limits.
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
        // SAFETY: `status` is `repr(C)` stack storage with `dw_length == size_of::<MemoryStatusEx>()`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) != 0 };
        if !ok || status.ull_total_phys == 0 {
            return fallback_memory_info(logical_cpus);
        }

        let raw_total = status.ull_total_phys;
        let raw_avail = status.ull_avail_phys.min(raw_total);

        let mut pmc = ProcessMemoryCounters {
            cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: `GetCurrentProcess()` returns the pseudo-handle for the current process and `pmc` matches `pmc.cb`.
        let proc_ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 };
        let process_rss_bytes = if proc_ok {
            pmc.working_set_size as u64
        } else {
            0
        };

        let mut job_ext = JobObjectExtendedLimitInformation::default();
        let mut ret_len: u32 = 0;
        // SAFETY: `job_ext` is zero-initialized `repr(C)` storage matching `size_of::<JobObjectExtendedLimitInformation>()` and `ret_len` is writable.
        let job_ok = unsafe {
            QueryInformationJobObject(
                core::ptr::null_mut(),
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                (&mut job_ext as *mut JobObjectExtendedLimitInformation).cast::<c_void>(),
                core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                &mut ret_len,
            ) != 0
        };
        let (job_lim, proc_lim) = if job_ok {
            let flags = job_ext.basic_limit_information.limit_flags;
            let jl = (flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0 && job_ext.job_memory_limit > 0)
                .then_some(job_ext.job_memory_limit as u64);
            let pl = (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0
                && job_ext.process_memory_limit > 0)
                .then_some(job_ext.process_memory_limit as u64);
            (jl, pl)
        } else {
            (None, None)
        };
        let (total_bytes, available_bytes, scheduler_limit_bytes, probe_source) =
            super::apply_windows_job_limit(
                raw_total,
                raw_avail,
                process_rss_bytes,
                job_lim,
                proc_lim,
            );

        let mut highest_node: u32 = 0;
        // SAFETY: `highest_node` is valid writable `u32` stack storage.
        let numa_nodes = if unsafe { GetNumaHighestNodeNumber(&mut highest_node) != 0 } {
            (highest_node as usize).saturating_add(1).max(1)
        } else {
            1
        };

        let mut proc_len: u32 = 0;
        // SAFETY: Null buffer size query writes required byte count into `proc_len`.
        unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                core::ptr::null_mut(),
                &mut proc_len,
            );
        }
        let mut physical_cpus = logical_cpus.max(1);
        if proc_len > 0 {
            let mut buf = vec![0u8; proc_len as usize];
            // SAFETY: `buf` is allocated with `proc_len` bytes matching the preceding length query.
            if unsafe {
                GetLogicalProcessorInformationEx(
                    RELATION_PROCESSOR_CORE,
                    buf.as_mut_ptr(),
                    &mut proc_len,
                ) != 0
            } {
                let mut count = 0usize;
                let mut off = 0usize;
                let limit = (proc_len as usize).min(buf.len());
                while off + 8 <= limit {
                    let rel =
                        u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                    let sz = u32::from_ne_bytes([
                        buf[off + 4],
                        buf[off + 5],
                        buf[off + 6],
                        buf[off + 7],
                    ]) as usize;
                    if sz < 8 || off + sz > limit {
                        break;
                    }
                    if rel == RELATION_PROCESSOR_CORE {
                        count += 1;
                    }
                    off += sz;
                }
                if count > 0 {
                    physical_cpus = count.clamp(1, logical_cpus.max(1));
                }
            }
        }

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes,
            logical_cpus,
            compressed_bytes: None,
            physical_cpus,
            numa_nodes,
            probe_source: probe_source.to_string(),
        }
    }
}

fn fallback_memory_info(logical_cpus: usize) -> SystemMemoryInfo {
    let cpus = logical_cpus.max(1);
    SystemMemoryInfo {
        total_bytes: FALLBACK_TOTAL_BYTES,
        available_bytes: FALLBACK_AVAILABLE_BYTES,
        process_rss_bytes: FALLBACK_RSS_BYTES,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: cpus,
        compressed_bytes: None,
        physical_cpus: cpus,
        numa_nodes: 1,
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

fn pareto_knee_cap_with_policy(
    logical_cpus: usize,
    budget_bytes: u128,
    policy: &PlannerPolicy,
) -> u128 {
    let raw_cap = if let Some(explicit) = policy.knee_cap_bytes {
        explicit.max(1) as u128
    } else {
        let cpu_scaled =
            (logical_cpus.max(1) as u128).saturating_mul(policy.knee_cap_per_cpu_bytes as u128);
        cpu_scaled.clamp(
            policy.knee_cap_min_bytes as u128,
            policy.knee_cap_max_bytes as u128,
        )
    };
    raw_cap.min(budget_bytes.max(1))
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
///
/// Delegates to [`plan_streaming_rechunk_with_topology_env`] with default
/// single-worker, non-inherited axis-0 settings.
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
    plan_streaming_rechunk_multiprocess(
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
        dim0_inherited_batch,
        mem_info_override,
        None,
        0,
    )
}

/// Multi-process aware streaming & rechunking planner honoring `num_workers`
/// (or `FULLPOS_NUM_WORKERS`), `extra_private_bytes`, and Rayon thread caps.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_multiprocess(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
) -> Result<StreamingRechunkPlan> {
    let fullpos_workers_env = read_workers_env();
    let eff_max_mem = explicit_max_mem_bytes.or_else(read_max_mem_env);
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let alloc_cpus_override = if mem_info_override.is_none() {
        Some(probe_allocation_parallelism())
    } else {
        None
    };
    plan_streaming_rechunk_with_env(
        outer_shape,
        horiz_src_elements,
        horiz_tgt_shape,
        itemsize,
        num_concurrent_vars,
        source_outer_chunks,
        target_outer_chunks,
        target_horiz_chunks,
        explicit_batch_size,
        eff_max_mem,
        zarr_v3_sharding_available,
        has_vertical_fn,
        dim0_inherited_batch,
        mem_info_override,
        num_workers,
        extra_private_bytes,
        fullpos_workers_env.as_deref(),
        rayon_threads_env.as_deref(),
        alloc_cpus_override,
    )
}

/// Deterministic environment-injected multi-process streaming planner.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_with_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
) -> Result<StreamingRechunkPlan> {
    plan_streaming_rechunk_with_vertical_env(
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
        dim0_inherited_batch,
        mem_info_override,
        num_workers,
        extra_private_bytes,
        None,
        None,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
    )
}

/// Align raw budget-derived vertical chunk levels to `storage_chunk_levels`
/// (selecting the largest multiple of `sc` when `raw_max >= sc`, or the largest
/// divisor of `sc` `<= raw_max` when `raw_max < sc` to avoid straddling chunks).
pub fn align_vertical_chunk_levels(
    raw_max: usize,
    total_levels: usize,
    storage_chunk_levels: Option<usize>,
) -> usize {
    let n_lev = total_levels.max(1);
    let raw = raw_max.clamp(1, n_lev);
    let Some(sc_raw) = storage_chunk_levels else {
        return raw;
    };
    let sc = sc_raw.clamp(1, n_lev);
    if sc <= 1 || raw >= n_lev {
        return raw;
    }
    if raw >= sc {
        ((raw / sc) * sc).clamp(1, n_lev)
    } else {
        (1..=raw).rev().find(|&d| sc % d == 0).unwrap_or(1)
    }
}

fn validate_vertical_chunk_args(
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
) -> Result<()> {
    if total_levels == Some(0) {
        return Err(FullposError::InvalidArgument(
            "total_levels must be positive".to_string(),
        ));
    }
    if per_level_bytes == Some(0) {
        return Err(FullposError::InvalidArgument(
            "per_level_bytes must be positive".to_string(),
        ));
    }
    if storage_chunk_levels == Some(0) {
        return Err(FullposError::InvalidArgument(
            "storage_chunk_levels must be positive".to_string(),
        ));
    }
    if prefetch_buffers == 0 {
        return Err(FullposError::InvalidArgument(
            "prefetch_buffers must be positive".to_string(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compute_vertical_chunk_levels(
    total_levels: Option<usize>,
    unit_bytes: u128,
    prefetch_buffers: usize,
    budget_bytes: u128,
    clamp_low_ram: bool,
    state_bytes: u128,
    tile_scratch_bytes: u128,
    storage_chunk_levels: Option<usize>,
) -> Option<usize> {
    total_levels.map(|n_lev| {
        let eff_unit = unit_bytes.saturating_mul(prefetch_buffers.max(1) as u128);
        let max_cap = n_lev.max(1);
        let raw_max = budget_bytes.checked_div(eff_unit).map_or(max_cap, |q| {
            usize::try_from(q).unwrap_or(usize::MAX).clamp(1, max_cap)
        });
        let mut chunk_levels = align_vertical_chunk_levels(raw_max, n_lev, storage_chunk_levels);
        if clamp_low_ram && (state_bytes > 0 || tile_scratch_bytes > 0) {
            // Conservative finalization spike headroom (~state_bytes for non-consuming finalize()).
            let finalization_headroom = state_bytes;
            while chunk_levels > 1 {
                let working_set = state_bytes
                    .saturating_add(tile_scratch_bytes)
                    .saturating_add((chunk_levels as u128).saturating_mul(eff_unit))
                    .saturating_add(finalization_headroom);
                if working_set <= budget_bytes {
                    break;
                }
                let next =
                    align_vertical_chunk_levels(chunk_levels - 1, n_lev, storage_chunk_levels);
                chunk_levels = if next < chunk_levels {
                    next
                } else {
                    chunk_levels - 1
                };
            }
        }
        chunk_levels
    })
}

/// Deterministic environment-injected multi-process streaming planner with vertical chunk co-sizing.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_with_vertical_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
) -> Result<StreamingRechunkPlan> {
    plan_streaming_rechunk_with_topology_env(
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
        dim0_inherited_batch,
        mem_info_override,
        num_workers,
        extra_private_bytes,
        0,
        total_levels,
        per_level_bytes,
        None,
        1,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
    )
}

/// Topology- and shared-mmap-aware deterministic streaming planner with host-wide
/// `shared_mmap_bytes`, `storage_chunk_levels` alignment, and `prefetch_buffers` accounting.
///
/// Chooses `"zarr_v3_sharded"` when Zarr v3 sharding is available and target
/// chunks pack cleanly inside memory-bounded shard windows, `"direct_single_pass"`
/// when output chunks align with streaming batches, or `"two_stage_temp_store"`
/// when rechunking transpose conflicts exceed `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_with_topology_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
) -> Result<StreamingRechunkPlan> {
    plan_streaming_rechunk_with_policy_env(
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
        dim0_inherited_batch,
        mem_info_override,
        num_workers,
        extra_private_bytes,
        shared_mmap_bytes,
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
        &PlannerPolicy::default(),
    )
}

/// Policy-configurable streaming planner entry point.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_with_policy_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
    policy: &PlannerPolicy,
) -> Result<StreamingRechunkPlan> {
    plan_streaming_rechunk_with_streaming_policy_env(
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
        dim0_inherited_batch,
        mem_info_override,
        num_workers,
        extra_private_bytes,
        shared_mmap_bytes,
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
        policy,
        0,
        0,
    )
}

/// Policy- and streaming-accumulator-configurable streaming planner entry point.
#[allow(clippy::too_many_arguments)]
pub fn plan_streaming_rechunk_with_streaming_policy_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
    policy: &PlannerPolicy,
    state_bytes: u64,
    tile_scratch_bytes: u64,
) -> Result<StreamingRechunkPlan> {
    policy.validate()?;
    if itemsize == 0 {
        return Err(FullposError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    validate_vertical_chunk_args(
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
    )?;
    let eff_workers = resolve_num_workers_from_env(num_workers, fullpos_workers_env)?;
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

    let w_128 = eff_workers as u128;
    let extra_128 = extra_private_bytes as u128;
    let shared_128 = shared_mmap_bytes as u128;
    let avail = mem.available_bytes as u128;
    let avail_after_shared = avail.saturating_sub(shared_128);
    let per_worker_avail = (avail_after_shared / w_128).max(1);

    let budget_bytes: u128 = match explicit_max_mem_bytes {
        Some(b) => (b.max(1).saturating_sub(shared_128) / w_128)
            .saturating_sub(extra_128)
            .max(1),
        None => {
            let safe = scale_u128_by_ratio(avail_after_shared, policy.auto_budget_ratio) / w_128;
            let floor = per_worker_avail.min((16 * MIB_128) / w_128).max(1);
            safe.max(floor)
                .saturating_sub(extra_128)
                .min(per_worker_avail)
                .max(1)
        }
    };

    let alloc_cpus = alloc_cpus_override
        .unwrap_or(mem.logical_cpus)
        .max(mem.logical_cpus)
        .max(1);
    let rayon_env = parse_positive_usize_opt(rayon_threads_env);
    let current_threads = rayon_env.unwrap_or(alloc_cpus);
    let recommended_threads = (alloc_cpus / eff_workers).max(1);
    let total_threads = eff_workers.saturating_mul(current_threads);
    let oversubscribed = total_threads > alloc_cpus;
    let mut warnings = Vec::new();
    if oversubscribed {
        if let Some(r_env) = rayon_env {
            warnings.push(format!(
                "Oversubscription detected: num_workers={eff_workers} x RAYON_NUM_THREADS={r_env} ({total_threads} threads) exceeds {alloc_cpus} logical CPUs; set RAYON_NUM_THREADS={recommended_threads} per worker."
            ));
        } else {
            warnings.push(format!(
                "Oversubscription risk: num_workers={eff_workers} without RAYON_NUM_THREADS would spawn up to {total_threads} threads across {alloc_cpus} logical CPUs; set RAYON_NUM_THREADS={recommended_threads} per worker."
            ));
        }
    }
    let rayon_threads_per_worker = if oversubscribed {
        recommended_threads
    } else {
        current_threads.max(1)
    };
    let single_process_rayon_threads = current_threads.min(alloc_cpus).max(1);
    let eff_prefetch_buffers = prefetch_buffers.max(1);

    let horiz_tgt_elems = checked_prod_u128(horiz_tgt_shape);
    let src_plane_bytes = (horiz_src_elements as u128).saturating_mul(itemsize as u128);
    let tgt_plane_bytes = horiz_tgt_elems.saturating_mul(itemsize as u128);
    let extra_vfn = if has_vertical_fn { tgt_plane_bytes } else { 0 };
    let base_per_plane_bytes = src_plane_bytes
        .saturating_add(tgt_plane_bytes.saturating_mul(2))
        .saturating_add(extra_vfn)
        .saturating_mul(num_concurrent_vars.max(1) as u128)
        .max(1);
    let per_plane_bytes = base_per_plane_bytes
        .saturating_mul(eff_prefetch_buffers as u128)
        .max(1);

    let pareto_budget = pareto_knee_cap_with_policy(rayon_threads_per_worker, budget_bytes, policy);
    let max_planes_budget = (budget_bytes / per_plane_bytes).max(1);
    let level_unit = per_level_bytes
        .map(|b| b as u128)
        .unwrap_or(base_per_plane_bytes)
        .max(1);
    let vertical_chunk_levels = compute_vertical_chunk_levels(
        total_levels,
        level_unit,
        prefetch_buffers,
        budget_bytes,
        true,
        state_bytes as u128,
        tile_scratch_bytes as u128,
        storage_chunk_levels,
    );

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

    if has_empty_outer || (!horiz_is_split && batch_covers_write_outer) {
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
            num_workers: eff_workers,
            rayon_threads_per_worker,
            single_process_rayon_threads,
            prefetch_buffers: eff_prefetch_buffers,
            extra_private_bytes,
            shared_mmap_bytes,
            vertical_chunk_levels,
            oversubscribed,
            warnings,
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
            num_workers: eff_workers,
            rayon_threads_per_worker,
            single_process_rayon_threads,
            prefetch_buffers: eff_prefetch_buffers,
            extra_private_bytes,
            shared_mmap_bytes,
            vertical_chunk_levels,
            oversubscribed,
            warnings,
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
            num_workers: eff_workers,
            rayon_threads_per_worker,
            single_process_rayon_threads,
            prefetch_buffers: eff_prefetch_buffers,
            extra_private_bytes,
            shared_mmap_bytes,
            vertical_chunk_levels,
            oversubscribed,
            warnings,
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
        num_workers: eff_workers,
        rayon_threads_per_worker,
        single_process_rayon_threads,
        prefetch_buffers: eff_prefetch_buffers,
        extra_private_bytes,
        shared_mmap_bytes,
        vertical_chunk_levels,
        oversubscribed,
        warnings,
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
    adjust_batch_window_multiprocess(
        current_batch,
        align_chunks,
        outer_shape,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        estimated_working_set_bytes,
        allow_coalesce,
        pareto_cap_bytes,
        None,
        0,
    )
}

/// Multi-process aware closed-loop runtime RSS governor.
#[allow(clippy::too_many_arguments)]
pub fn adjust_batch_window_multiprocess(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
) -> Result<AdjustedBatchWindow> {
    let env_val = read_workers_env();
    adjust_batch_window_with_env(
        current_batch,
        align_chunks,
        outer_shape,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        estimated_working_set_bytes,
        allow_coalesce,
        pareto_cap_bytes,
        num_workers,
        extra_private_bytes,
        env_val.as_deref(),
    )
}

/// Deterministic environment-injected closed-loop runtime RSS governor.
#[allow(clippy::too_many_arguments)]
pub fn adjust_batch_window_with_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    fullpos_workers_env: Option<&str>,
) -> Result<AdjustedBatchWindow> {
    adjust_batch_window_with_shared_env(
        current_batch,
        align_chunks,
        outer_shape,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        estimated_working_set_bytes,
        allow_coalesce,
        pareto_cap_bytes,
        num_workers,
        extra_private_bytes,
        0,
        fullpos_workers_env,
    )
}

/// Multi-process closed-loop runtime RSS governor accounting for host-wide `shared_mmap_bytes`.
///
/// Shrinks the outermost shrinkable batch axis (preserving integer multiples of
/// `align_chunks` unless full `budget_bytes` or node headroom is breached) when
/// `rss_delta > 0.80 * budget_bytes`, unexpected `2x` growth, or node pressure is
/// observed; coalesces up toward `min(effective_budget, pareto_cap_bytes)` when
/// `allow_coalesce` is set and `rss_delta <= 0.25 * effective_budget`.
#[allow(clippy::too_many_arguments)]
pub fn adjust_batch_window_with_shared_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    fullpos_workers_env: Option<&str>,
) -> Result<AdjustedBatchWindow> {
    adjust_batch_window_with_policy_env(
        current_batch,
        align_chunks,
        outer_shape,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        estimated_working_set_bytes,
        allow_coalesce,
        pareto_cap_bytes,
        num_workers,
        extra_private_bytes,
        shared_mmap_bytes,
        fullpos_workers_env,
        &PlannerPolicy::default(),
    )
}

/// Policy-configurable multi-process closed-loop runtime RSS governor.
#[allow(clippy::too_many_arguments)]
pub fn adjust_batch_window_with_policy_env(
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
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    fullpos_workers_env: Option<&str>,
    policy: &PlannerPolicy,
) -> Result<AdjustedBatchWindow> {
    policy.validate()?;
    let eff_workers = resolve_num_workers_from_env(num_workers, fullpos_workers_env)?;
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
    let raw_headroom = scale_u128_by_ratio(available_bytes as u128, policy.node_headroom_ratio)
        .saturating_sub(shared_mmap_bytes as u128);
    let headroom =
        (raw_headroom / (eff_workers as u128)).saturating_sub(extra_private_bytes as u128);
    let effective_budget = budget_bytes.min(headroom.max(1));

    let cur_planes = checked_prod_u128(current_batch).max(1);
    let per_plane_ws = (estimated_working_set_bytes / cur_planes).max(1);
    let pareto_cap = pareto_cap_bytes.unwrap_or(budget_bytes).max(1);
    let coalesce_ceiling = effective_budget.min(pareto_cap);

    let high_watermark = scale_u128_by_ratio(budget_bytes, policy.high_watermark_ratio);
    let unexpected_growth = rss_delta_128
        > scale_u128_by_multiplier(estimated_working_set_bytes, policy.spike_multiplier)
        && rss_delta_128 > scale_u128_by_ratio(budget_bytes, policy.spike_budget_ratio);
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
        && rss_delta_128 <= scale_u128_by_ratio(effective_budget, policy.batch_coalesce_ratio)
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

/// Closed-loop vertical chunk governor adjusting `chunk_levels` between vertical chunks
/// while honoring `storage_chunk_levels` alignment and `chunk_levels >= 1`.
#[allow(clippy::too_many_arguments)]
pub fn adjust_vertical_chunk_levels(
    current_chunk_levels: usize,
    total_levels: usize,
    storage_chunk_levels: Option<usize>,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    per_level_bytes: u64,
    prefetch_buffers: usize,
    allow_grow: bool,
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
) -> Result<AdjustedVerticalChunkLevels> {
    let env_val = read_workers_env();
    adjust_vertical_chunk_levels_with_env(
        current_chunk_levels,
        total_levels,
        storage_chunk_levels,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        per_level_bytes,
        prefetch_buffers,
        allow_grow,
        num_workers,
        extra_private_bytes,
        shared_mmap_bytes,
        env_val.as_deref(),
    )
}

/// Deterministic environment-injected closed-loop vertical chunk governor.
#[allow(clippy::too_many_arguments)]
pub fn adjust_vertical_chunk_levels_with_env(
    current_chunk_levels: usize,
    total_levels: usize,
    storage_chunk_levels: Option<usize>,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    per_level_bytes: u64,
    prefetch_buffers: usize,
    allow_grow: bool,
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    fullpos_workers_env: Option<&str>,
) -> Result<AdjustedVerticalChunkLevels> {
    adjust_vertical_chunk_levels_with_policy_env(
        current_chunk_levels,
        total_levels,
        storage_chunk_levels,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        per_level_bytes,
        prefetch_buffers,
        allow_grow,
        num_workers,
        extra_private_bytes,
        shared_mmap_bytes,
        fullpos_workers_env,
        &PlannerPolicy::default(),
    )
}

/// Policy-configurable closed-loop vertical chunk governor.
#[allow(clippy::too_many_arguments)]
pub fn adjust_vertical_chunk_levels_with_policy_env(
    current_chunk_levels: usize,
    total_levels: usize,
    storage_chunk_levels: Option<usize>,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    per_level_bytes: u64,
    prefetch_buffers: usize,
    allow_grow: bool,
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    fullpos_workers_env: Option<&str>,
    policy: &PlannerPolicy,
) -> Result<AdjustedVerticalChunkLevels> {
    policy.validate()?;
    if current_chunk_levels == 0 {
        return Err(FullposError::InvalidArgument(
            "current_chunk_levels must be positive".to_string(),
        ));
    }
    validate_vertical_chunk_args(
        Some(total_levels),
        Some(per_level_bytes),
        storage_chunk_levels,
        prefetch_buffers,
    )?;
    let eff_workers = resolve_num_workers_from_env(num_workers, fullpos_workers_env)?;
    let cur = current_chunk_levels.min(total_levels);
    let rss_delta = current_rss_bytes.saturating_sub(baseline_rss_bytes);
    let rss_delta_128 = rss_delta as u128;
    let raw_headroom = scale_u128_by_ratio(available_bytes as u128, policy.node_headroom_ratio)
        .saturating_sub(shared_mmap_bytes as u128);
    let headroom =
        (raw_headroom / (eff_workers as u128)).saturating_sub(extra_private_bytes as u128);
    let effective_budget = budget_bytes.max(1).min(headroom.max(1));

    let unit_bytes = (per_level_bytes as u128)
        .saturating_mul(prefetch_buffers.max(1) as u128)
        .max(1);
    let cur_ws = (cur as u128).saturating_mul(unit_bytes);
    let high_watermark = scale_u128_by_ratio(budget_bytes, policy.high_watermark_ratio);
    let unexpected_growth = rss_delta_128
        > scale_u128_by_multiplier(cur_ws, policy.spike_multiplier)
        && rss_delta_128 > scale_u128_by_ratio(budget_bytes, policy.spike_budget_ratio);
    let node_pressure = headroom < cur_ws && available_bytes > 0;

    if rss_delta_128 > high_watermark || unexpected_growth || node_pressure {
        let half = (cur / 2).max(1);
        let max_afford = usize::try_from(effective_budget / unit_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, total_levels);
        let raw_target = half.min(max_afford).max(1);
        let mut next = align_vertical_chunk_levels(raw_target, total_levels, storage_chunk_levels);
        if cur > 1 && next >= cur {
            next = (cur / 2).max(1);
        }
        let action = if next < cur { "shrink" } else { "hold" };
        return Ok(AdjustedVerticalChunkLevels {
            next_chunk_levels: next.max(1),
            action: action.to_string(),
            rss_delta_bytes: rss_delta,
            effective_budget_bytes: effective_budget,
        });
    }

    if allow_grow
        && cur < total_levels
        && rss_delta_128 < scale_u128_by_ratio(effective_budget, policy.vertical_grow_ratio)
    {
        let raw_grow = cur.saturating_mul(2).min(total_levels);
        let cand = align_vertical_chunk_levels(raw_grow, total_levels, storage_chunk_levels);
        if cand > cur {
            let cand_ws = (cand as u128).saturating_mul(unit_bytes);
            let extra_ws = ((cand - cur) as u128).saturating_mul(unit_bytes);
            if cand_ws <= effective_budget
                && rss_delta_128.saturating_add(extra_ws) <= effective_budget
            {
                return Ok(AdjustedVerticalChunkLevels {
                    next_chunk_levels: cand,
                    action: "grow".to_string(),
                    rss_delta_bytes: rss_delta,
                    effective_budget_bytes: effective_budget,
                });
            }
        }
    }

    Ok(AdjustedVerticalChunkLevels {
        next_chunk_levels: cur,
        action: "hold".to_string(),
        rss_delta_bytes: rss_delta,
        effective_budget_bytes: effective_budget,
    })
}

/// Plan a safe multi-worker process and Rayon thread pool configuration from live
/// OS/cgroup/scheduler memory and CPU limits; delegates to
/// [`plan_worker_pool_with_streaming_env`].
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
) -> Result<WorkerPoolPlan> {
    let fullpos_workers_env = read_workers_env();
    let eff_max_mem = explicit_max_mem_bytes.or_else(read_max_mem_env);
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let alloc_cpus_override = if mem_info_override.is_none() {
        Some(probe_allocation_parallelism())
    } else {
        None
    };
    plan_worker_pool_with_full_env(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        total_levels,
        per_level_bytes,
        eff_max_mem,
        mem_info_override,
        fullpos_workers_env.as_deref(),
        rayon_threads_env.as_deref(),
        alloc_cpus_override,
    )
}

/// Deterministic environment-injected worker-pool sizing helper.
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool_with_env(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
) -> Result<WorkerPoolPlan> {
    plan_worker_pool_with_full_env(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        total_levels,
        per_level_bytes,
        explicit_max_mem_bytes,
        mem_info_override,
        None,
        rayon_threads_env,
        alloc_cpus_override,
    )
}

/// Deterministic worker-pool sizing helper honoring both `FULLPOS_NUM_WORKERS` and `RAYON_NUM_THREADS`.
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool_with_full_env(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
) -> Result<WorkerPoolPlan> {
    plan_worker_pool_with_topology_env(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        0,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        total_levels,
        per_level_bytes,
        None,
        1,
        false,
        true,
        explicit_max_mem_bytes,
        mem_info_override,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
    )
}

/// Topology- and shared-mmap-aware live worker-pool planner supporting host-wide
/// `shared_mmap_bytes`, `storage_chunk_levels`, `prefetch_buffers`, `prefer_physical_cores`,
/// and `clamp_low_ram`.
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool_with_topology(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    prefer_physical_cores: bool,
    clamp_low_ram: bool,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
) -> Result<WorkerPoolPlan> {
    let fullpos_workers_env = read_workers_env();
    let eff_max_mem = explicit_max_mem_bytes.or_else(read_max_mem_env);
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let alloc_cpus_override = if mem_info_override.is_none() {
        Some(probe_allocation_parallelism())
    } else {
        None
    };
    plan_worker_pool_with_topology_env(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        shared_mmap_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
        prefer_physical_cores,
        clamp_low_ram,
        eff_max_mem,
        mem_info_override,
        fullpos_workers_env.as_deref(),
        rayon_threads_env.as_deref(),
        alloc_cpus_override,
    )
}

/// Topology-aware deterministic worker-pool sizing helper.
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool_with_topology_env(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    prefer_physical_cores: bool,
    clamp_low_ram: bool,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
) -> Result<WorkerPoolPlan> {
    plan_worker_pool_with_streaming_env(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        shared_mmap_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
        prefer_physical_cores,
        clamp_low_ram,
        explicit_max_mem_bytes,
        mem_info_override,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
        None,
    )
}

/// Topology- and streaming-accumulator-aware worker-pool sizing helper.
///
/// Core implementation behind [`plan_worker_pool`] and its deterministic test
/// entry points: deducts host-wide `shared_mmap_bytes` before dividing memory
/// across workers, applies the `<= 32 GiB` single-worker guard and enforces
/// working-set-bounded vertical chunk sizing when `clamp_low_ram` is true, aligns threads to
/// physical/NUMA boundaries when requested, and flags `oversubscribed` if
/// `num_workers * rayon_threads_per_worker` exceeds effective CPU allocation.
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool_with_streaming_env(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    prefer_physical_cores: bool,
    clamp_low_ram: bool,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
    streaming_sizing: Option<StreamingSizing>,
) -> Result<WorkerPoolPlan> {
    plan_worker_pool_with_policy_env(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        shared_mmap_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
        prefer_physical_cores,
        clamp_low_ram,
        explicit_max_mem_bytes,
        mem_info_override,
        fullpos_workers_env,
        rayon_threads_env,
        alloc_cpus_override,
        streaming_sizing,
        &PlannerPolicy::default(),
    )
}

/// Policy-configurable worker-pool planner entry point.
#[allow(clippy::too_many_arguments)]
pub fn plan_worker_pool_with_policy_env(
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
    storage_chunk_levels: Option<usize>,
    prefetch_buffers: usize,
    prefer_physical_cores: bool,
    clamp_low_ram: bool,
    explicit_max_mem_bytes: Option<u128>,
    mem_info_override: Option<&SystemMemoryInfo>,
    fullpos_workers_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    alloc_cpus_override: Option<usize>,
    streaming_sizing: Option<StreamingSizing>,
    policy: &PlannerPolicy,
) -> Result<WorkerPoolPlan> {
    policy.validate()?;
    if task_count == Some(0) {
        return Err(FullposError::InvalidArgument(
            "task_count must be positive".to_string(),
        ));
    }
    if max_workers == Some(0) {
        return Err(FullposError::InvalidArgument(
            "max_workers must be positive".to_string(),
        ));
    }
    if threads_per_worker == Some(0) {
        return Err(FullposError::InvalidArgument(
            "threads_per_worker must be positive".to_string(),
        ));
    }
    if min_worker_budget_bytes == Some(0) {
        return Err(FullposError::InvalidArgument(
            "min_worker_budget_bytes must be positive".to_string(),
        ));
    }
    validate_vertical_chunk_args(
        total_levels,
        per_level_bytes,
        storage_chunk_levels,
        prefetch_buffers,
    )?;
    let env_workers: Option<usize> = match fullpos_workers_env {
        Some(s) if !s.trim().is_empty() => Some(resolve_num_workers_from_env(None, Some(s))?),
        _ => None,
    };

    let owned_probe;
    let mem = match mem_info_override {
        Some(m) => m,
        None => {
            owned_probe = probe_system_memory();
            &owned_probe
        }
    };

    let alloc_cpus = alloc_cpus_override
        .unwrap_or(mem.logical_cpus)
        .max(mem.logical_cpus)
        .max(1);
    let physical_cpus = mem.physical_cpus.clamp(1, alloc_cpus);
    let numa_nodes = mem.numa_nodes.max(1);
    let eff_cpus = if prefer_physical_cores {
        physical_cpus
    } else {
        alloc_cpus
    };

    let avail = mem.available_bytes as u128;
    let mut warnings = Vec::new();
    let safe_pool: u128 = match explicit_max_mem_bytes {
        Some(b) => {
            let b1 = b.max(1);
            if b1 > avail {
                warnings.push(format!(
                    "Requested max_mem ({:.1} MiB) exceeds current available memory ({:.1} MiB).",
                    (b1 as f64) / (MIB_128 as f64),
                    (avail as f64) / (MIB_128 as f64),
                ));
            }
            b1
        }
        None => {
            let safe = scale_u128_by_ratio(avail, policy.auto_budget_ratio);
            let floor = avail.min(16 * MIB_128);
            safe.max(floor).max(1)
        }
    };
    let shared_128 = shared_mmap_bytes as u128;
    if shared_128 >= safe_pool && shared_mmap_bytes > 0 {
        warnings.push(format!(
            "shared_mmap_bytes ({:.1} MiB) meets or exceeds safe host pool ({:.1} MiB); clamping worker budget.",
            (shared_128 as f64) / (MIB_128 as f64),
            (safe_pool as f64) / (MIB_128 as f64),
        ));
    }
    let eff_safe_pool = safe_pool.saturating_sub(shared_128).max(1);

    let eff_base: u128 = if per_worker_base_bytes > 0 {
        per_worker_base_bytes as u128
    } else {
        mem.process_rss_bytes as u128
    };
    let has_streaming_sizing = streaming_sizing.is_some();
    let s_state_128 = streaming_sizing.map_or(0, |s| s.state_bytes as u128);
    let s_tile_128 = streaming_sizing.map_or(0, |s| s.tile_scratch_bytes as u128);
    let s_per_level_128 = streaming_sizing.map_or(0, |s| s.per_level_input_bytes as u128);
    let extra_128 = extra_private_bytes as u128;
    let total_extra_128 = extra_128
        .saturating_add(s_state_128)
        .saturating_add(s_tile_128);
    let prefetch_mult = prefetch_buffers.max(1) as u128;
    let level_bytes_128 = (per_level_bytes.unwrap_or(0) as u128).max(s_per_level_128);
    let default_worker_min_128 = (policy.worker_min_budget_bytes as u128).max(1);
    let min_budget_128: u128 = min_worker_budget_bytes
        .map(|v| (v as u128).max(1))
        .unwrap_or_else(|| {
            let derived = level_bytes_128
                .saturating_mul(prefetch_mult)
                .max(per_task_bytes as u128);
            if derived > 0 {
                derived
            } else {
                default_worker_min_128.min(eff_safe_pool)
            }
        });

    let footprint_per_worker = eff_base
        .saturating_add(total_extra_128)
        .saturating_add(min_budget_128)
        .max(1);
    let mem_max_workers: usize = if per_worker_base_bytes > 0 || explicit_max_mem_bytes.is_some() {
        usize::try_from((eff_safe_pool / footprint_per_worker).max(1)).unwrap_or(usize::MAX)
    } else {
        usize::try_from((eff_safe_pool.saturating_add(eff_base) / footprint_per_worker).max(1))
            .unwrap_or(usize::MAX)
    };

    let effective_total = mem.total_bytes as u128;
    let is_low_ram = clamp_low_ram && effective_total <= policy.low_ram_ceiling_bytes as u128;
    let mut low_ram_clamped = false;

    let cpu_cap = match threads_per_worker {
        Some(t) => (eff_cpus / t.max(1)).max(1),
        None => eff_cpus.max(1),
    };
    let mut cap = cpu_cap.min(mem_max_workers);
    if let Some(mw) = max_workers {
        cap = cap.min(mw);
    } else if let Some(ew) = env_workers {
        cap = cap.min(ew);
    }
    if let Some(tc) = task_count {
        cap = cap.min(tc.max(1));
    }
    cap = cap.max(1);

    let mut num_workers = if is_low_ram {
        low_ram_clamped = true;
        if max_workers.is_some_and(|mw| mw > 1)
            || env_workers.is_some_and(|ew| ew > 1)
            || task_count.is_some_and(|tc| tc > 1)
        {
            warnings.push(format!(
                "Low-RAM environment ({:.1} GiB <= {:.1} GiB): clamping num_workers=1 to avoid multi-process RSS duplication and swap; using Rayon intra-process parallelism.",
                (effective_total as f64) / (GIB as f64),
                (policy.low_ram_ceiling_bytes as f64) / (GIB as f64)
            ));
        }
        1usize
    } else if threads_per_worker.is_some() || max_workers.is_some() || env_workers.is_some() {
        if numa_nodes > 1
            && env_workers.is_none()
            && threads_per_worker.is_none()
            && task_count.is_none()
            && cap > numa_nodes
            && cap % numa_nodes != 0
        {
            ((cap / numa_nodes) * numa_nodes).max(numa_nodes)
        } else {
            cap
        }
    } else {
        let target_threads = if eff_cpus >= 16 {
            4
        } else if eff_cpus >= 8 {
            2
        } else {
            1
        };
        let raw_auto = (eff_cpus / target_threads).max(1).min(cap);
        if numa_nodes > 1 && cap >= numa_nodes {
            let aligned = ((raw_auto / numa_nodes) * numa_nodes).max(numa_nodes);
            if aligned <= cap {
                aligned
            } else {
                ((cap / numa_nodes) * numa_nodes).max(1)
            }
        } else {
            raw_auto
        }
    };

    let mut waves = if let Some(tc) = task_count {
        if num_workers > 1 {
            let target_waves = ceil_div_u128(tc as u128, num_workers as u128) as usize;
            let balanced = ceil_div_u128(tc as u128, target_waves.max(1) as u128) as usize;
            if balanced < num_workers {
                warnings.push(format!(
                    "Tail-balance adjustment: reduced num_workers from {num_workers} to {balanced} for task_count={tc} ({target_waves} wave(s)) to eliminate idle tail workers and increase per-worker headroom."
                ));
                num_workers = balanced.max(1);
            }
            Some(ceil_div_u128(tc as u128, num_workers as u128) as usize)
        } else {
            Some(tc)
        }
    } else {
        None
    };

    if numa_nodes > 1
        && !is_low_ram
        && env_workers.is_none()
        && threads_per_worker.is_none()
        && max_workers.is_none()
        && num_workers > numa_nodes
        && num_workers % numa_nodes != 0
    {
        let snapped = ((num_workers / numa_nodes) * numa_nodes).max(numa_nodes);
        if snapped < num_workers {
            num_workers = snapped;
            if let Some(tc) = task_count {
                waves = Some(ceil_div_u128(tc as u128, num_workers as u128) as usize);
            }
        }
    }

    let cpus_per_numa = (eff_cpus / numa_nodes).max(1);
    let max_threads_per_worker =
        if numa_nodes > 1 && num_workers >= numa_nodes && num_workers % numa_nodes == 0 {
            (eff_cpus / num_workers).min(cpus_per_numa).max(1)
        } else {
            (eff_cpus / num_workers).max(1)
        };
    let mut oversubscribed = false;
    let rayon_threads_per_worker = match threads_per_worker {
        Some(req) => {
            if num_workers.saturating_mul(req) > eff_cpus {
                oversubscribed = true;
                warnings.push(format!(
                    "Oversubscription detected: {num_workers} workers x {req} threads ({}) exceeds {} {}; clamping rayon_threads_per_worker={max_threads_per_worker}.",
                    num_workers.saturating_mul(req),
                    eff_cpus,
                    if prefer_physical_cores { "physical CPUs" } else { "logical CPUs" },
                ));
                max_threads_per_worker
            } else {
                req.max(1)
            }
        }
        None => max_threads_per_worker,
    };

    let numa_aligned = if numa_nodes <= 1 {
        true
    } else {
        (num_workers >= numa_nodes
            && num_workers % numa_nodes == 0
            && rayon_threads_per_worker <= cpus_per_numa)
            || (num_workers == 1 && rayon_threads_per_worker <= cpus_per_numa)
    };

    if let Some(env_r) = parse_positive_usize_opt(rayon_threads_env) {
        let env_total = num_workers.saturating_mul(env_r);
        if env_total > eff_cpus {
            oversubscribed = true;
            warnings.push(format!(
                "Active RAYON_NUM_THREADS={env_r} across {num_workers} workers ({env_total} threads) exceeds {} CPUs; apply env_recommendations['RAYON_NUM_THREADS']='{rayon_threads_per_worker}' before spawning.",
                eff_cpus
            ));
        }
    }

    let w_128 = num_workers as u128;
    let base_deduct: u128 = if per_worker_base_bytes > 0 {
        per_worker_base_bytes as u128
    } else if explicit_max_mem_bytes.is_some() {
        eff_base
    } else if num_workers > 1 {
        eff_base.saturating_mul((num_workers - 1) as u128) / w_128
    } else {
        0
    };
    let per_worker_budget_bytes = (eff_safe_pool / w_128)
        .saturating_sub(base_deduct.saturating_add(total_extra_128))
        .max(1);

    let vertical_chunk_levels = compute_vertical_chunk_levels(
        total_levels,
        level_bytes_128.max(per_task_bytes as u128),
        prefetch_buffers,
        per_worker_budget_bytes,
        clamp_low_ram,
        s_state_128,
        s_tile_128,
        storage_chunk_levels,
    );

    let per_worker_total_rss = if has_streaming_sizing {
        let chunk_lvls = vertical_chunk_levels.unwrap_or(1) as u128;
        let chunk_unit = if s_per_level_128 > 0 {
            s_per_level_128
        } else {
            level_bytes_128
        };
        let chunk_input = chunk_lvls
            .saturating_mul(chunk_unit)
            .saturating_mul(prefetch_mult);
        eff_base
            .saturating_add(total_extra_128)
            .saturating_add(chunk_input)
    } else {
        eff_base
            .saturating_add(extra_128)
            .saturating_add(per_worker_budget_bytes)
    };
    let estimated_total_rss_bytes =
        shared_128.saturating_add(w_128.saturating_mul(per_worker_total_rss));

    let mut env_recommendations = BTreeMap::new();
    env_recommendations.insert("FULLPOS_NUM_WORKERS".to_string(), num_workers.to_string());
    env_recommendations.insert("OMP_NUM_THREADS".to_string(), "1".to_string());
    env_recommendations.insert("OPENBLAS_NUM_THREADS".to_string(), "1".to_string());
    env_recommendations.insert(
        "RAYON_NUM_THREADS".to_string(),
        rayon_threads_per_worker.to_string(),
    );

    Ok(WorkerPoolPlan {
        probe_source: mem.probe_source.clone(),
        total_bytes: mem.total_bytes,
        available_bytes: mem.available_bytes,
        logical_cpus: alloc_cpus,
        physical_cpus,
        numa_nodes,
        numa_aligned,
        num_workers,
        rayon_threads_per_worker,
        per_worker_budget_bytes,
        estimated_total_rss_bytes,
        shared_mmap_bytes,
        prefetch_buffers,
        storage_chunk_levels,
        vertical_chunk_levels,
        task_count,
        waves,
        oversubscribed,
        low_ram_clamped,
        env_recommendations,
        warnings,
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
    use crate::streaming::par_map_collect;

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
    for (ax, &t) in tile_shape.iter().enumerate() {
        if t == 0 {
            return Err(FullposError::InvalidArgument(format!(
                "tile_shape[{ax}] must be positive, got 0"
            )));
        }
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
        let step = t;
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
    let pack_tile = |bounds: Vec<(usize, usize)>| -> (Vec<usize>, Vec<u8>) {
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
            buf[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);

            for ax in (0..last_ax).rev() {
                idx[ax] += 1;
                if idx[ax] < lens[ax] {
                    break;
                }
                idx[ax] = 0;
            }
        }
        (starts, buf)
    };
    let par = coords.len() > 1 && crate::streaming::should_parallelize(src.len());
    let out: Vec<(Vec<usize>, Vec<u8>)> =
        par_map_collect(coords.len(), 1, par, |ci| pack_tile(coords[ci].clone()));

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
            compressed_bytes: None,
            physical_cpus: 8,
            numa_nodes: 1,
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

        // Zero tile_shape entries must error rather than clamping to 1.
        assert!(repack_contiguous_tiles(&src, &[2, 3, 4], &[0, 2, 2], 4).is_err());
        assert!(repack_contiguous_tiles(&[], &[0, 4], &[0, 2], 4).is_err());
    }

    #[test]
    fn multiprocess_env_guard_and_budget_partitioning() {
        assert_eq!(resolve_num_workers_from_env(None, None).unwrap(), 1);
        assert_eq!(resolve_num_workers_from_env(None, Some(" 4 ")).unwrap(), 4);
        assert_eq!(resolve_num_workers_from_env(Some(2), Some("4")).unwrap(), 2);
        assert!(resolve_num_workers_from_env(Some(0), None).is_err());
        assert!(resolve_num_workers_from_env(None, Some("0")).is_err());
        assert!(resolve_num_workers_from_env(None, Some("abc")).is_err());

        assert_eq!(allocation_parallelism(Some("4"), Some("64"), None, 32), 4);
        assert_eq!(allocation_parallelism(None, Some("64"), None, 32), 64);
        assert_eq!(allocation_parallelism(None, None, Some("8"), 32), 8);

        let hpc_mem = SystemMemoryInfo {
            total_bytes: 256 * GIB,
            available_bytes: 16 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: Some(16 * GIB),
            logical_cpus: 16,
            compressed_bytes: None,
            physical_cpus: 16,
            numa_nodes: 1,
            probe_source: "linux_slurm".to_string(),
        };

        // 4 workers via FULLPOS_NUM_WORKERS + 512 MiB extra_private_bytes, RAYON_NUM_THREADS unset
        let p_env = plan_streaming_rechunk_with_env(
            &[24, 4],
            1024,
            &[32, 64],
            4,
            1,
            None,
            None,
            None,
            None,
            None,
            true,
            false,
            false,
            Some(&hpc_mem),
            None,
            512 * MIB,
            Some("4"),
            None,
            None,
        )
        .unwrap();
        assert_eq!(p_env.num_workers, 4);
        assert_eq!(p_env.rayon_threads_per_worker, 4);
        assert_eq!(p_env.extra_private_bytes, 512 * MIB);
        // (50% * 16 GiB) / 4 - 512 MiB = 2 GiB - 512 MiB = 1.5 GiB
        assert_eq!(p_env.budget_bytes, 1536 * MIB_128);
        assert!(p_env.oversubscribed);
        assert!(!p_env.warnings.is_empty());

        // Properly pinned RAYON_NUM_THREADS=4 clears oversubscription warning
        let p_pinned = plan_streaming_rechunk_with_env(
            &[24, 4],
            1024,
            &[32, 64],
            4,
            1,
            None,
            None,
            None,
            None,
            None,
            true,
            false,
            false,
            Some(&hpc_mem),
            Some(4),
            0,
            None,
            Some("4"),
            None,
        )
        .unwrap();
        assert_eq!(p_pinned.num_workers, 4);
        assert_eq!(p_pinned.rayon_threads_per_worker, 4);
        assert_eq!(p_pinned.budget_bytes, 2 * (GIB as u128));
        assert!(!p_pinned.oversubscribed);
        assert!(p_pinned.warnings.is_empty());

        // Multi-worker governor shrinks when shared headroom / W - extra_private < working set
        let adj_single = adjust_batch_window_with_env(
            &[8, 4],
            &[2, 2],
            &[64, 4],
            100 * MIB,
            105 * MIB,
            1000 * MIB,
            500 * MIB_128,
            120 * MIB_128,
            false,
            None,
            Some(1),
            0,
            None,
        )
        .unwrap();
        assert_eq!(adj_single.action, "hold");

        let adj_multi = adjust_batch_window_with_env(
            &[8, 4],
            &[2, 2],
            &[64, 4],
            100 * MIB,
            105 * MIB,
            1000 * MIB,
            500 * MIB_128,
            120 * MIB_128,
            true,
            None,
            Some(4),
            100 * MIB,
            None,
        )
        .unwrap();
        // 70% * 1000 MiB / 4 - 100 MiB = 75 MiB < 120 MiB -> node pressure -> shrink!
        assert_eq!(adj_multi.action, "shrink");
        assert_eq!(adj_multi.effective_budget_bytes, 75 * MIB_128);
    }

    #[test]
    fn worker_pool_planner_handles_laptop_clamp_tail_balance_and_levels() {
        // 1. Low-RAM 16 GiB laptop clamped to num_workers=1 and safe vertical_chunk_levels >= 1
        let laptop_mem = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 12,
            compressed_bytes: None,
            physical_cpus: 12,
            numa_nodes: 1,
            probe_source: "macos_mach_vm".to_string(),
        };
        let laptop_plan = plan_worker_pool_with_env(
            Some(24),
            0,
            0,
            0,
            None,
            Some(8),
            None,
            Some(137),
            Some(512 * MIB),
            None,
            Some(&laptop_mem),
            None,
            None,
        )
        .unwrap();
        assert_eq!(laptop_plan.num_workers, 1);
        assert!(laptop_plan.low_ram_clamped);
        assert_eq!(laptop_plan.rayon_threads_per_worker, 12);
        assert_eq!(laptop_plan.waves, Some(24));
        // 50% of 8 GiB = 4 GiB -> 4 GiB / 512 MiB = 8 (budget-sized without hard 4-level clamp)
        assert_eq!(laptop_plan.vertical_chunk_levels, Some(8));

        // Extreme level bytes still clamp vertical_chunk_levels >= 1 on 8 GiB laptop
        let laptop_8g = SystemMemoryInfo {
            total_bytes: 8 * GIB,
            available_bytes: 2 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 8,
            compressed_bytes: None,
            physical_cpus: 8,
            numa_nodes: 1,
            probe_source: "macos_mach_vm".to_string(),
        };
        let tight_lvl = plan_worker_pool_with_env(
            Some(4),
            0,
            0,
            0,
            None,
            Some(4),
            None,
            Some(137),
            Some(4 * GIB),
            None,
            Some(&laptop_8g),
            None,
            None,
        )
        .unwrap();
        assert_eq!(tight_lvl.num_workers, 1);
        assert_eq!(tight_lvl.vertical_chunk_levels, Some(1));

        // 2. 64-core / 256 GiB HPC node: 24 tasks across max_workers=16 tail-balances to 12 workers (2 waves)
        let hpc_node = SystemMemoryInfo {
            total_bytes: 256 * GIB,
            available_bytes: 192 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 64,
            compressed_bytes: None,
            physical_cpus: 64,
            numa_nodes: 1,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let balanced = plan_worker_pool_with_env(
            Some(24),
            512 * MIB,
            256 * MIB,
            0,
            None,
            Some(16),
            None,
            Some(137),
            Some(256 * MIB),
            None,
            Some(&hpc_node),
            None,
            None,
        )
        .unwrap();
        assert_eq!(balanced.num_workers, 12);
        assert_eq!(balanced.waves, Some(2));
        assert_eq!(balanced.rayon_threads_per_worker, 5);
        assert!(!balanced.low_ram_clamped);
        assert!(!balanced.oversubscribed);
        assert_eq!(
            balanced
                .env_recommendations
                .get("RAYON_NUM_THREADS")
                .map(String::as_str),
            Some("5")
        );
        assert_eq!(
            balanced
                .env_recommendations
                .get("OMP_NUM_THREADS")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            balanced
                .env_recommendations
                .get("OPENBLAS_NUM_THREADS")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            balanced
                .env_recommendations
                .get("FULLPOS_NUM_WORKERS")
                .map(String::as_str),
            Some("12")
        );
        assert!(balanced.estimated_total_rss_bytes <= 96 * (GIB as u128));
        assert_eq!(balanced.vertical_chunk_levels, Some(29));

        // 3. Oversubscription detection when threads_per_worker or RAYON_NUM_THREADS exceeds CPUs
        let over = plan_worker_pool_with_env(
            Some(8),
            0,
            0,
            0,
            None,
            Some(4),
            Some(128),
            None,
            None,
            None,
            Some(&hpc_node),
            None,
            None,
        )
        .unwrap();
        assert!(over.oversubscribed);
        assert_eq!(over.rayon_threads_per_worker, 64);
        assert!(!over.warnings.is_empty());
    }

    #[test]
    fn planner_probes_schedulers_macos_windows_and_topology() {
        // Complex Slurm CPU strings
        assert_eq!(parse_slurm_cpu_count("16(x2)", 0), Some(16));
        assert_eq!(parse_slurm_cpu_count("16(x2)", 1), Some(16));
        assert_eq!(parse_slurm_cpu_count("16(x2),8", 2), Some(8));
        assert_eq!(parse_slurm_cpu_count("4,12", 1), Some(12));
        assert_eq!(
            allocation_parallelism_full(
                None,
                Some("16(x2),8"),
                Some("2"),
                None,
                None,
                None,
                None,
                None,
                64
            ),
            8
        );

        // LSF and SGE/UGE CPU and memory probes
        assert_eq!(
            parse_lsf_mcpu_hosts("node01.cluster 8 node02.cluster 16", Some("node02")),
            Some(16)
        );
        assert_eq!(
            allocation_parallelism_full(
                None,
                None,
                None,
                None,
                Some("12"),
                Some("node01 8 node02 16"),
                Some("node01"),
                None,
                64
            ),
            8
        );
        assert_eq!(
            allocation_parallelism_full(None, None, None, None, None, None, None, Some("24"), 64),
            24
        );
        assert_eq!(parse_lsf_memory_limit("4096", None), Some(4096 * 1024));
        assert_eq!(parse_lsf_memory_limit("4096", Some("MB")), Some(4096 * MIB));
        assert_eq!(parse_sge_h_vmem("16G,32G"), Some(16 * GIB));

        let lsf_mem = parse_hpc_memory_limit_full(
            None,
            Some("1G"),
            Some("8(x2)"),
            Some("0"),
            None,
            Some("4096"),
            Some("MB"),
            None,
            64,
        );
        assert_eq!(lsf_mem, Some((4096 * MIB, "linux_lsf")));

        let sge_mem =
            parse_hpc_memory_limit_full(None, None, None, None, None, None, None, Some("6G"), 64);
        assert_eq!(sge_mem, Some((6 * GIB, "linux_sge")));

        // macOS compressed memory pressure discount
        let (eff_low_comp, comp_lo) = macos_effective_available_bytes(
            16 * GIB,
            16384,
            (4 * GIB) / 16384,
            (2 * GIB) / 16384,
            0,
            (2 * GIB) / 16384,
            GIB / 16384,
        );
        assert_eq!(comp_lo, GIB);
        assert_eq!(eff_low_comp, 6 * GIB - 512 * MIB);

        let (eff_hi_comp, comp_hi) = macos_effective_available_bytes(
            16 * GIB,
            16384,
            (4 * GIB) / 16384,
            (2 * GIB) / 16384,
            0,
            (4 * GIB) / 16384,
            (5 * GIB) / 16384,
        );
        assert_eq!(comp_hi, 5 * GIB);
        assert_eq!(eff_hi_comp, GIB);

        // Windows Job Object limit clamping
        let (tot, av, lim, src) =
            apply_windows_job_limit(64 * GIB, 48 * GIB, GIB, Some(8 * GIB), None);
        assert_eq!(tot, 8 * GIB);
        assert_eq!(av, 7 * GIB);
        assert_eq!(lim, Some(8 * GIB));
        assert_eq!(src, "windows_job_object");

        // Linux /proc/cpuinfo physical cores + NUMA node parser
        assert_eq!(parse_linux_numa_online("0-1"), Some(2));
        assert_eq!(parse_linux_numa_online("0,2-3"), Some(3));
        let cpuinfo = "\
processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\n\
processor\t: 1\nphysical id\t: 0\ncore id\t\t: 0\n\n\
processor\t: 2\nphysical id\t: 1\ncore id\t\t: 0\n\n\
processor\t: 3\nphysical id\t: 1\ncore id\t\t: 0\n";
        assert_eq!(parse_linux_cpuinfo_physical_cores(cpuinfo), Some(2));
    }

    #[test]
    fn planner_shared_mmap_storage_align_prefetch_numa_and_vertical_governor() {
        let dual_socket = SystemMemoryInfo {
            total_bytes: 256 * GIB,
            available_bytes: 128 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 64,
            compressed_bytes: None,
            physical_cpus: 32,
            numa_nodes: 2,
            probe_source: "linux_proc_meminfo".to_string(),
        };

        // 1. shared_mmap_bytes deducted ONCE host-wide (not * W), plus storage alignment & prefetch=2
        let p_shared = plan_worker_pool_with_topology_env(
            Some(16),
            0,
            0,
            4 * GIB,
            0,
            None,
            Some(4),
            None,
            Some(137),
            Some(512 * MIB),
            Some(16),
            2,
            true,
            true,
            None,
            Some(&dual_socket),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p_shared.num_workers, 4);
        assert_eq!(p_shared.physical_cpus, 32);
        assert_eq!(p_shared.numa_nodes, 2);
        assert!(p_shared.numa_aligned);
        // prefer_physical_cores=True uses 32 physical cores across 4 workers -> 8 threads/worker
        assert_eq!(p_shared.rayon_threads_per_worker, 8);
        // safe_pool = 64 GiB - 4 GiB shared_mmap = 60 GiB -> 15 GiB/worker (- ~192 MiB base)
        assert!(p_shared.per_worker_budget_bytes > 14 * (GIB as u128));
        assert_eq!(p_shared.shared_mmap_bytes, 4 * GIB);
        // unit_bytes = 512 MiB * 2 prefetch = 1 GiB -> raw ~14 -> aligned to divisor of 16 => 8
        assert_eq!(p_shared.vertical_chunk_levels, Some(8));

        // 2. Streaming rechunk plan deducts shared_mmap_bytes once & aligns vertical_chunk_levels
        let sr = plan_streaming_rechunk_with_topology_env(
            &[12, 137],
            1024,
            &[32, 64],
            4,
            1,
            None,
            None,
            None,
            None,
            None,
            true,
            false,
            false,
            Some(&dual_socket),
            Some(4),
            512 * MIB,
            4 * GIB,
            Some(137),
            Some(1024 * MIB),
            Some(16),
            2,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(sr.shared_mmap_bytes, 4 * GIB);
        // avail_after_shared = 124 GiB -> 50% / 4 = 15.5 GiB - 512 MiB = 15 GiB; unit = 2 GiB -> raw 7 -> aligned to divisor of 16 => 4
        assert_eq!(sr.vertical_chunk_levels, Some(4));

        // 3. Runtime closed-loop vertical chunk governor shrinks cleanly on pressure and respects storage alignment
        let shrink = adjust_vertical_chunk_levels_with_env(
            16,
            137,
            Some(16),
            256 * MIB,
            4 * GIB + 512 * MIB,
            16 * GIB,
            4 * (GIB as u128),
            256 * MIB,
            2,
            false,
            Some(1),
            0,
            0,
            None,
        )
        .unwrap();
        assert_eq!(shrink.action, "shrink");
        assert_eq!(shrink.next_chunk_levels, 8);

        let min_clamp = adjust_vertical_chunk_levels_with_env(
            1,
            137,
            Some(16),
            256 * MIB,
            8 * GIB,
            512 * MIB,
            512 * (MIB_128),
            256 * MIB,
            2,
            false,
            Some(1),
            0,
            0,
            None,
        )
        .unwrap();
        assert_eq!(min_clamp.next_chunk_levels, 1);
    }

    #[test]
    fn planner_policy_overrides_headroom_and_ceilings() {
        let mut policy = PlannerPolicy::default();
        assert!(policy.validate().is_ok());

        // Headroom 0.70 triggers shrink at 800 MiB working set on 1000 MiB avail (raw=700 < 800),
        // whereas headroom 0.90 permits it (raw=900 >= 800).
        let shrunk = adjust_batch_window_with_policy_env(
            &[4, 4],
            &[2, 2],
            &[16, 16],
            100 * MIB,
            150 * MIB,
            1000 * MIB,
            1000 * MIB_128,
            800 * MIB_128,
            false,
            None,
            Some(1),
            0,
            0,
            None,
            &policy,
        )
        .unwrap();
        assert_eq!(shrunk.action, "shrink");

        policy.node_headroom_ratio = 0.90;
        let held = adjust_batch_window_with_policy_env(
            &[4, 4],
            &[2, 2],
            &[16, 16],
            100 * MIB,
            150 * MIB,
            1000 * MIB,
            1000 * MIB_128,
            800 * MIB_128,
            false,
            None,
            Some(1),
            0,
            0,
            None,
            &policy,
        )
        .unwrap();
        assert_eq!(held.action, "hold");

        // Overflow-safe u128 ratio scaling test.
        assert_eq!(
            scale_u128_by_ratio(u128::MAX, 0.70),
            (u128::MAX / 10_000) * 7_000 + ((u128::MAX % 10_000) * 7_000) / 10_000
        );

        // Low-RAM ceiling override unlocks multi-worker on 16 GiB node when lowered to 8 GiB.
        let mem16 = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 14 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 16,
            compressed_bytes: None,
            physical_cpus: 8,
            numa_nodes: 1,
            probe_source: "test".to_string(),
        };
        let p_def = plan_worker_pool_with_policy_env(
            Some(8),
            256 * MIB,
            0,
            0,
            0,
            None,
            Some(4),
            None,
            None,
            None,
            None,
            1,
            false,
            true,
            None,
            Some(&mem16),
            None,
            None,
            None,
            None,
            &PlannerPolicy::default(),
        )
        .unwrap();
        assert_eq!(p_def.num_workers, 1);

        let custom_low = PlannerPolicy {
            low_ram_ceiling_bytes: 8 * GIB,
            ..PlannerPolicy::default()
        };
        let p_multi = plan_worker_pool_with_policy_env(
            Some(8),
            256 * MIB,
            0,
            0,
            0,
            None,
            Some(4),
            None,
            None,
            None,
            None,
            1,
            false,
            true,
            None,
            Some(&mem16),
            None,
            None,
            None,
            None,
            &custom_low,
        )
        .unwrap();
        assert!(p_multi.num_workers > 1);
    }

    #[test]
    fn streaming_rechunk_accounts_for_state_and_tile_scratch_headroom() {
        let mid_8g = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 8,
            compressed_bytes: None,
            physical_cpus: 4,
            numa_nodes: 1,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let p_zero = plan_streaming_rechunk_with_streaming_policy_env(
            &[137, 8],
            1024,
            &[1024],
            4,
            1,
            None,
            None,
            None,
            None,
            Some(3 * (GIB as u128)),
            true,
            true,
            false,
            Some(&mid_8g),
            Some(1),
            0,
            0,
            Some(137),
            Some(320 * MIB),
            None,
            1,
            None,
            None,
            None,
            &PlannerPolicy::default(),
            0,
            0,
        )
        .unwrap();
        // 3 GiB / 320 MiB = 9 (budget-sized without hard 4-level low-RAM clamp)
        assert_eq!(p_zero.vertical_chunk_levels, Some(9));

        // state_bytes=1 GiB + finalization_headroom=1 GiB leaves 1 GiB -> 3 * 320 MiB <= 1 GiB
        let p_state = plan_streaming_rechunk_with_streaming_policy_env(
            &[137, 8],
            1024,
            &[1024],
            4,
            1,
            None,
            None,
            None,
            None,
            Some(3 * (GIB as u128)),
            true,
            true,
            false,
            Some(&mid_8g),
            Some(1),
            0,
            0,
            Some(137),
            Some(320 * MIB),
            None,
            1,
            None,
            None,
            None,
            &PlannerPolicy::default(),
            GIB,
            0,
        )
        .unwrap();
        assert_eq!(p_state.vertical_chunk_levels, Some(3));

        // Adding tile_scratch_bytes=128 MiB pushes 3 * 320 MiB + 128 MiB > 1 GiB -> shrinks to 2
        let p_tile = plan_streaming_rechunk_with_streaming_policy_env(
            &[137, 8],
            1024,
            &[1024],
            4,
            1,
            None,
            None,
            None,
            None,
            Some(3 * (GIB as u128)),
            true,
            true,
            false,
            Some(&mid_8g),
            Some(1),
            0,
            0,
            Some(137),
            Some(320 * MIB),
            None,
            1,
            None,
            None,
            None,
            &PlannerPolicy::default(),
            GIB,
            128 * MIB,
        )
        .unwrap();
        assert_eq!(p_tile.vertical_chunk_levels, Some(2));
    }

    #[test]
    fn low_ram_vertical_chunk_alignment_divides_storage_chunk_levels() {
        let low_ram = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 32 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 4,
            compressed_bytes: None,
            physical_cpus: 4,
            numa_nodes: 1,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        // With 1 MiB per level and 4 GiB budget, all 24 levels fit cleanly in a single pass.
        for sc in [6_usize, 9, 10, 12] {
            let plan_full = plan_worker_pool_with_policy_env(
                None,
                0,
                0,
                0,
                0,
                None,
                None,
                None,
                Some(24),
                Some(MIB),
                Some(sc),
                1,
                false,
                true,
                None,
                Some(&low_ram),
                None,
                None,
                None,
                None,
                &PlannerPolicy::default(),
            )
            .unwrap();
            assert_eq!(plan_full.vertical_chunk_levels, Some(24));

            // When budget allows at most 4 levels (4 GiB / 1 GiB = 4 < sc), pick largest divisor of sc.
            let plan = plan_worker_pool_with_policy_env(
                None,
                0,
                0,
                0,
                0,
                None,
                None,
                None,
                Some(24),
                Some(GIB),
                Some(sc),
                1,
                false,
                true,
                None,
                Some(&low_ram),
                None,
                None,
                None,
                None,
                &PlannerPolicy::default(),
            )
            .unwrap();
            let vcl = plan.vertical_chunk_levels.unwrap();
            assert!(
                vcl <= 4 && (sc % vcl == 0 || vcl % sc == 0),
                "budget-limited vertical_chunk_levels={vcl} straddles storage_chunk_levels={sc}"
            );
            assert_eq!(
                vcl,
                match sc {
                    6 => 3,
                    9 => 3,
                    10 => 2,
                    12 => 4,
                    _ => unreachable!(),
                }
            );
        }

        // Verify compute_vertical_chunk_levels with raw_max=3 and sc=6 picks 3 (not 2)
        let vcl_3 = compute_vertical_chunk_levels(
            Some(24),
            1024 * 1024,
            1,
            3 * 1024 * 1024,
            true,
            0,
            0,
            Some(6),
        )
        .unwrap();
        assert_eq!(vcl_3, 3);

        // Verify u128 -> usize saturates rather than wrapping on huge budget
        let vcl_sat =
            compute_vertical_chunk_levels(Some(24), 1, 1, u128::MAX, true, 0, 0, Some(6)).unwrap();
        assert_eq!(vcl_sat, 24);
    }

    #[test]
    fn budget_driven_vertical_chunk_sizing_across_4g_and_16g_hosts() {
        // 4 GiB container (4 GiB available) with 137 levels and 16-level Zarr storage chunks:
        // Previously hard-clamped to 1 (137 slab passes); now sized strictly from budget.
        let container_4g = SystemMemoryInfo {
            total_bytes: 4 * GIB,
            available_bytes: 4 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: Some(4 * GIB),
            cgroup_usage_bytes: Some(128 * MIB),
            scheduler_limit_bytes: None,
            logical_cpus: 4,
            compressed_bytes: None,
            physical_cpus: 4,
            numa_nodes: 1,
            probe_source: "linux_cgroup_v2".to_string(),
        };
        let state_bytes = 285 * MIB;
        let per_level_bytes = 30 * MIB;
        let tile_scratch_bytes = 8 * MIB;
        let sc = 16usize;
        let plan_4g = plan_worker_pool_with_policy_env(
            Some(4),
            0,
            0,
            0,
            0,
            None,
            None,
            None,
            Some(137),
            None,
            Some(sc),
            1,
            false,
            true,
            None,
            Some(&container_4g),
            None,
            None,
            None,
            Some(StreamingSizing {
                state_bytes,
                tile_scratch_bytes,
                per_level_input_bytes: per_level_bytes,
            }),
            &PlannerPolicy::default(),
        )
        .unwrap();
        assert_eq!(plan_4g.num_workers, 1);
        assert!(plan_4g.low_ram_clamped);
        let vcl_4g = plan_4g.vertical_chunk_levels.unwrap();
        // safe_pool = 2048 MiB; per_worker_budget = 1755 MiB; headroom = 2*285 + 8 = 578 MiB ->
        // 1177 / 30 = 39 levels, aligned to multiple of 16 -> 32 levels (5 slab passes vs 137).
        assert_eq!(vcl_4g, 32);
        assert_eq!(vcl_4g % sc, 0);
        let ws_4g = (state_bytes as u128) * 2
            + (tile_scratch_bytes as u128)
            + (vcl_4g as u128) * (per_level_bytes as u128);
        assert!(ws_4g <= plan_4g.per_worker_budget_bytes);
        let passes_4g = 137usize.div_ceil(vcl_4g);
        assert!((1..=18).contains(&passes_4g));

        // 16 GiB laptop (8 GiB available) with same 137-level F480 workload and sc=16:
        // Previously hard-clamped to 4 (35 slab passes); now fits 96 levels (2 slab passes).
        let laptop_16g = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 8,
            compressed_bytes: None,
            physical_cpus: 8,
            numa_nodes: 1,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let plan_16g = plan_worker_pool_with_policy_env(
            Some(4),
            0,
            0,
            0,
            0,
            None,
            None,
            None,
            Some(137),
            None,
            Some(sc),
            1,
            false,
            true,
            None,
            Some(&laptop_16g),
            None,
            None,
            None,
            Some(StreamingSizing {
                state_bytes,
                tile_scratch_bytes,
                per_level_input_bytes: per_level_bytes,
            }),
            &PlannerPolicy::default(),
        )
        .unwrap();
        assert_eq!(plan_16g.num_workers, 1);
        assert!(plan_16g.low_ram_clamped);
        let vcl_16g = plan_16g.vertical_chunk_levels.unwrap();
        assert_eq!(vcl_16g, 96);
        assert_eq!(vcl_16g % sc, 0);
        let ws_16g = (state_bytes as u128) * 2
            + (tile_scratch_bytes as u128)
            + (vcl_16g as u128) * (per_level_bytes as u128);
        assert!(ws_16g <= plan_16g.per_worker_budget_bytes);
        let passes_16g = 137usize.div_ceil(vcl_16g);
        assert!((1..=18).contains(&passes_16g));

        // Edge case: 1.5 GiB available with 285 MiB F480 state still floors at 1 via shrink loop.
        let tight_1_5g = SystemMemoryInfo {
            available_bytes: (3 * GIB) / 2,
            ..container_4g
        };
        let plan_tight = plan_worker_pool_with_policy_env(
            Some(4),
            0,
            0,
            0,
            0,
            None,
            None,
            None,
            Some(137),
            None,
            Some(sc),
            1,
            false,
            true,
            None,
            Some(&tight_1_5g),
            None,
            None,
            None,
            Some(StreamingSizing {
                state_bytes,
                tile_scratch_bytes,
                per_level_input_bytes: per_level_bytes,
            }),
            &PlannerPolicy::default(),
        )
        .unwrap();
        assert_eq!(plan_tight.vertical_chunk_levels, Some(1));
    }

    #[test]
    fn non_split_horiz_with_shrunk_outer_batch_selects_two_stage() {
        let mem = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 8,
            compressed_bytes: None,
            physical_cpus: 8,
            numa_nodes: 1,
            probe_source: "mock".to_string(),
        };
        // Per plane: (100*100 + 2*100*100) * 8 = 240,000 B; 64 planes = 15.36 MB > 1 MiB budget.
        for zarr_v3_sharding in [false, true] {
            let plan = plan_streaming_rechunk(
                &[64],
                100 * 100,
                &[100, 100],
                8,
                1,
                None,
                Some(&[64]),
                None,
                None,
                Some(MIB_128),
                zarr_v3_sharding,
                false,
                Some(&mem),
            )
            .unwrap();
            assert_eq!(plan.strategy, "two_stage_temp_store");
            assert!(plan.batch_sizes[0] < plan.write_chunks[0]);
            assert!(!plan.temp_stages.is_empty());
        }

        // When target outer chunks fit within budget, direct_single_pass is still selected.
        let plan_ok = plan_streaming_rechunk(
            &[64],
            100 * 100,
            &[100, 100],
            8,
            1,
            None,
            Some(&[2]),
            None,
            None,
            Some(MIB_128),
            true,
            false,
            Some(&mem),
        )
        .unwrap();
        assert_eq!(plan_ok.strategy, "direct_single_pass");
        assert!(plan_ok.batch_sizes[0] >= plan_ok.write_chunks[0]);
    }

    #[test]
    fn test_single_process_rayon_threads_and_prefetch_budgeting() {
        let mem = SystemMemoryInfo {
            total_bytes: 64 * GIB,
            available_bytes: 32 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 16,
            compressed_bytes: None,
            physical_cpus: 8,
            numa_nodes: 1,
            probe_source: "mock".to_string(),
        };
        // Unset RAYON_NUM_THREADS with 4 workers: per-worker is 4, single-process restores all 16.
        let p_multi = plan_streaming_rechunk_with_topology_env(
            &[32],
            1024,
            &[32, 64],
            8,
            1,
            None,
            None,
            None,
            None,
            None,
            true,
            false,
            false,
            Some(&mem),
            Some(4),
            0,
            0,
            None,
            None,
            None,
            1,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p_multi.num_workers, 4);
        assert_eq!(p_multi.rayon_threads_per_worker, 4);
        assert_eq!(p_multi.single_process_rayon_threads, 16);
        assert_eq!(p_multi.prefetch_buffers, 1);

        // Explicit RAYON_NUM_THREADS=6 is honored by single_process_rayon_threads.
        let p_env = plan_streaming_rechunk_with_topology_env(
            &[32],
            1024,
            &[32, 64],
            8,
            1,
            None,
            None,
            None,
            None,
            None,
            true,
            false,
            false,
            Some(&mem),
            Some(4),
            0,
            0,
            None,
            None,
            None,
            1,
            None,
            Some("6"),
            None,
        )
        .unwrap();
        assert_eq!(p_env.rayon_threads_per_worker, 4);
        assert_eq!(p_env.single_process_rayon_threads, 6);

        // prefetch_buffers=3 scales per_plane_bytes by 3x and constrains batch_sizes within budget.
        let p_pf1 = plan_streaming_rechunk_with_topology_env(
            &[64],
            100 * 100,
            &[100, 100],
            8,
            1,
            None,
            None,
            None,
            None,
            Some(2 * MIB_128),
            true,
            false,
            false,
            Some(&mem),
            Some(1),
            0,
            0,
            None,
            None,
            None,
            1,
            None,
            None,
            None,
        )
        .unwrap();
        let p_pf3 = plan_streaming_rechunk_with_topology_env(
            &[64],
            100 * 100,
            &[100, 100],
            8,
            1,
            None,
            None,
            None,
            None,
            Some(2 * MIB_128),
            true,
            false,
            false,
            Some(&mem),
            Some(1),
            0,
            0,
            None,
            None,
            None,
            3,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p_pf3.prefetch_buffers, 3);
        assert_eq!(p_pf3.per_plane_bytes, p_pf1.per_plane_bytes * 3);
        assert!(p_pf3.batch_sizes[0] < p_pf1.batch_sizes[0]);
        assert!(p_pf3.estimated_working_set_bytes <= p_pf3.budget_bytes);
    }
}

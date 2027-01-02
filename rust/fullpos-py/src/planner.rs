//! PyO3 bindings for [`fullpos_core::planner`]: cross-platform memory probe,
//! overflow-safe `u128` streaming/rechunking planner, closed-loop RSS governor,
//! and GIL-released parallel block tile repacker.

use fullpos_core::planner::{
    adjust_batch_window_with_policy_env as rs_adjust_batch_window_with_policy_env,
    adjust_vertical_chunk_levels_with_policy_env as rs_adjust_vertical_chunk_levels_with_policy_env,
    consolidate_chunks as rs_consolidate_chunks,
    multistage_rechunking_plan as rs_multistage_rechunking_plan,
    parse_max_mem_env as rs_parse_max_mem_env,
    plan_streaming_rechunk_with_streaming_policy_env as rs_plan_streaming_rechunk_with_streaming_policy_env,
    plan_worker_pool_with_policy_env as rs_plan_worker_pool_with_policy_env,
    probe_allocation_parallelism as rs_probe_allocation_parallelism,
    probe_system_memory as rs_probe_system_memory,
    repack_contiguous_tiles as rs_repack_contiguous_tiles, PlannerPolicy, RechunkStage,
    StreamingSizing, SystemMemoryInfo,
};

fn py_workers_env() -> Option<String> {
    std::env::var("FULLPOS_NUM_WORKERS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("SKYBORN_NUM_WORKERS")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
}

fn py_max_mem_env() -> Option<u128> {
    let raw = std::env::var("FULLPOS_MAX_MEM_BYTES").ok();
    rs_parse_max_mem_env(raw.as_deref())
}
use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::ffi::{
    extract_mapping_items, extract_opt_f64, extract_opt_mem_bytes, is_auto_str, unknown_key_err,
};
use crate::{detach_scoped, error_to_py};

const PLANNER_POLICY_FIELDS: [&str; 14] = [
    "node_headroom_ratio",
    "auto_budget_ratio",
    "high_watermark_ratio",
    "spike_multiplier",
    "spike_budget_ratio",
    "batch_coalesce_ratio",
    "vertical_grow_ratio",
    "low_ram_ceiling_bytes",
    "ultra_low_ram_ceiling_bytes",
    "worker_min_budget_bytes",
    "knee_cap_bytes",
    "knee_cap_per_cpu_bytes",
    "knee_cap_min_bytes",
    "knee_cap_max_bytes",
];

#[inline(never)]
fn policy_from_opt_dict(policy: Option<&Bound<'_, PyAny>>) -> PyResult<PlannerPolicy> {
    let def = PlannerPolicy::default();
    let Some(obj) = policy else {
        return Ok(def);
    };
    if obj.is_none() || is_auto_str(obj) {
        return Ok(def);
    }
    let items = extract_mapping_items(obj.py(), obj, "PlannerPolicy")?;
    let mut p = def;
    for (k, v) in items {
        match k.as_str() {
            "node_headroom_ratio" => {
                p.node_headroom_ratio = extract_opt_f64(Some(&v), "node_headroom_ratio")?
                    .unwrap_or(def.node_headroom_ratio);
            }
            "auto_budget_ratio" => {
                p.auto_budget_ratio = extract_opt_f64(Some(&v), "auto_budget_ratio")?
                    .unwrap_or(def.auto_budget_ratio);
            }
            "high_watermark_ratio" => {
                p.high_watermark_ratio = extract_opt_f64(Some(&v), "high_watermark_ratio")?
                    .unwrap_or(def.high_watermark_ratio);
            }
            "spike_multiplier" => {
                p.spike_multiplier =
                    extract_opt_f64(Some(&v), "spike_multiplier")?.unwrap_or(def.spike_multiplier);
            }
            "spike_budget_ratio" => {
                p.spike_budget_ratio = extract_opt_f64(Some(&v), "spike_budget_ratio")?
                    .unwrap_or(def.spike_budget_ratio);
            }
            "batch_coalesce_ratio" => {
                p.batch_coalesce_ratio = extract_opt_f64(Some(&v), "batch_coalesce_ratio")?
                    .unwrap_or(def.batch_coalesce_ratio);
            }
            "vertical_grow_ratio" => {
                p.vertical_grow_ratio = extract_opt_f64(Some(&v), "vertical_grow_ratio")?
                    .unwrap_or(def.vertical_grow_ratio);
            }
            "low_ram_ceiling_bytes" => {
                p.low_ram_ceiling_bytes = extract_opt_mem_bytes(Some(&v), "low_ram_ceiling_bytes")?
                    .unwrap_or(def.low_ram_ceiling_bytes);
            }
            "ultra_low_ram_ceiling_bytes" => {
                p.ultra_low_ram_ceiling_bytes =
                    extract_opt_mem_bytes(Some(&v), "ultra_low_ram_ceiling_bytes")?
                        .unwrap_or(def.ultra_low_ram_ceiling_bytes);
            }
            "worker_min_budget_bytes" => {
                p.worker_min_budget_bytes =
                    extract_opt_mem_bytes(Some(&v), "worker_min_budget_bytes")?
                        .unwrap_or(def.worker_min_budget_bytes);
            }
            "knee_cap_bytes" => {
                p.knee_cap_bytes = extract_opt_mem_bytes(Some(&v), "knee_cap_bytes")?;
            }
            "knee_cap_per_cpu_bytes" => {
                p.knee_cap_per_cpu_bytes =
                    extract_opt_mem_bytes(Some(&v), "knee_cap_per_cpu_bytes")?
                        .unwrap_or(def.knee_cap_per_cpu_bytes);
            }
            "knee_cap_min_bytes" => {
                p.knee_cap_min_bytes = extract_opt_mem_bytes(Some(&v), "knee_cap_min_bytes")?
                    .unwrap_or(def.knee_cap_min_bytes);
            }
            "knee_cap_max_bytes" => {
                p.knee_cap_max_bytes = extract_opt_mem_bytes(Some(&v), "knee_cap_max_bytes")?
                    .unwrap_or(def.knee_cap_max_bytes);
            }
            _ => {
                return Err(unknown_key_err("PlannerPolicy", &k, &PLANNER_POLICY_FIELDS));
            }
        }
    }
    p.validate().map_err(error_to_py)?;
    Ok(p)
}

fn mem_info_to_dict<'py>(py: Python<'py>, info: &SystemMemoryInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("total_bytes", info.total_bytes)?;
    d.set_item("available_bytes", info.available_bytes)?;
    d.set_item("process_rss_bytes", info.process_rss_bytes)?;
    d.set_item("cgroup_limit_bytes", info.cgroup_limit_bytes)?;
    d.set_item("cgroup_usage_bytes", info.cgroup_usage_bytes)?;
    d.set_item("scheduler_limit_bytes", info.scheduler_limit_bytes)?;
    d.set_item("logical_cpus", info.logical_cpus)?;
    d.set_item("allocation_cpus", rs_probe_allocation_parallelism())?;
    d.set_item("compressed_bytes", info.compressed_bytes)?;
    d.set_item("physical_cpus", info.physical_cpus)?;
    d.set_item("numa_nodes", info.numa_nodes)?;
    d.set_item("probe_source", &info.probe_source)?;
    Ok(d)
}

fn stages_to_py_list<'py>(
    py: Python<'py>,
    stages: &[RechunkStage],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for st in stages {
        let sd = PyDict::new(py);
        sd.set_item("read_chunks", st.read_chunks.clone())?;
        sd.set_item("write_chunks", st.write_chunks.clone())?;
        sd.set_item("working_set_bytes", st.working_set_bytes)?;
        sd.set_item("io_ops", st.io_ops)?;
        list.append(sd)?;
    }
    Ok(list)
}

/// Probe OS, cgroup v1/v2, HPC scheduler memory limits, and live process RSS.
#[pyfunction]
fn probe_system_memory(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = crate::detach_serial(py, rs_probe_system_memory);
    mem_info_to_dict(py, &info)
}

/// Consolidate integer multiples of `base_chunks` within `max_bytes`.
#[pyfunction]
#[pyo3(signature = (shape, base_chunks, itemsize, max_bytes, axis_priority=None, fixed_axes=None))]
fn consolidate_chunks(
    shape: Vec<crate::ffi::StrictU64>,
    base_chunks: Vec<crate::ffi::StrictU64>,
    itemsize: crate::ffi::StrictU64,
    max_bytes: crate::ffi::StrictU128,
    axis_priority: Option<Vec<crate::ffi::StrictUsize>>,
    fixed_axes: Option<Vec<bool>>,
) -> PyResult<Vec<u64>> {
    let shape: Vec<u64> = shape.into_iter().map(|v| v.0).collect();
    let base_chunks: Vec<u64> = base_chunks.into_iter().map(|v| v.0).collect();
    let itemsize = itemsize.0;
    let max_bytes = max_bytes.0;
    let axis_priority: Option<Vec<usize>> =
        axis_priority.map(|vec| vec.into_iter().map(|v| v.0).collect());
    rs_consolidate_chunks(
        &shape,
        &base_chunks,
        itemsize,
        max_bytes,
        axis_priority.as_deref(),
        fixed_axes.as_deref(),
    )
    .map_err(error_to_py)
}

/// Solve for a minimal-I/O single- or multi-stage out-of-core rechunking plan.
#[pyfunction]
fn multistage_rechunking_plan(
    py: Python<'_>,
    shape: Vec<crate::ffi::StrictU64>,
    source_chunks: Vec<crate::ffi::StrictU64>,
    target_chunks: Vec<crate::ffi::StrictU64>,
    itemsize: crate::ffi::StrictU64,
    max_mem_bytes: crate::ffi::StrictU128,
) -> PyResult<Bound<'_, PyDict>> {
    let shape: Vec<u64> = shape.into_iter().map(|v| v.0).collect();
    let source_chunks: Vec<u64> = source_chunks.into_iter().map(|v| v.0).collect();
    let target_chunks: Vec<u64> = target_chunks.into_iter().map(|v| v.0).collect();
    let itemsize = itemsize.0;
    let max_mem_bytes = max_mem_bytes.0;
    let plan = rs_multistage_rechunking_plan(
        &shape,
        &source_chunks,
        &target_chunks,
        itemsize,
        max_mem_bytes,
    )
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    d.set_item("stages", stages_to_py_list(py, &plan.stages)?)?;
    d.set_item("total_io_ops", plan.total_io_ops)?;
    d.set_item("peak_working_set_bytes", plan.peak_working_set_bytes)?;
    Ok(d)
}

fn mem_info_from_dict(d: &Bound<'_, PyDict>) -> PyResult<(SystemMemoryInfo, Option<usize>)> {
    let mut total_bytes: Option<u64> = None;
    let mut available_bytes: Option<u64> = None;
    let mut process_rss_bytes: u64 = 0;
    let mut cgroup_limit_bytes: Option<u64> = None;
    let mut cgroup_usage_bytes: Option<u64> = None;
    let mut scheduler_limit_bytes: Option<u64> = None;
    let mut logical_cpus: usize = 1;
    let mut allocation_cpus: Option<usize> = None;
    let mut compressed_bytes: Option<u64> = None;
    let mut physical_cpus: Option<usize> = None;
    let mut numa_nodes: usize = 1;
    let mut probe_source: Option<String> = None;

    for (k, v) in d.iter() {
        if let Ok(key) = k.extract::<&str>() {
            match key {
                "total_bytes" => total_bytes = Some(v.extract::<crate::ffi::StrictU64>()?.0),
                "available_bytes" => {
                    available_bytes = Some(v.extract::<crate::ffi::StrictU64>()?.0)
                }
                "process_rss_bytes" => process_rss_bytes = v.extract::<crate::ffi::StrictU64>()?.0,
                "cgroup_limit_bytes" => {
                    cgroup_limit_bytes = v.extract::<Option<crate::ffi::StrictU64>>()?.map(|x| x.0)
                }
                "cgroup_usage_bytes" => {
                    cgroup_usage_bytes = v.extract::<Option<crate::ffi::StrictU64>>()?.map(|x| x.0)
                }
                "scheduler_limit_bytes" => {
                    scheduler_limit_bytes =
                        v.extract::<Option<crate::ffi::StrictU64>>()?.map(|x| x.0)
                }
                "logical_cpus" => logical_cpus = v.extract::<crate::ffi::StrictUsize>()?.0,
                "allocation_cpus" => {
                    allocation_cpus = v.extract::<Option<crate::ffi::StrictUsize>>()?.map(|x| x.0)
                }
                "compressed_bytes" => {
                    compressed_bytes = v.extract::<Option<crate::ffi::StrictU64>>()?.map(|x| x.0)
                }
                "physical_cpus" => {
                    physical_cpus = v.extract::<Option<crate::ffi::StrictUsize>>()?.map(|x| x.0)
                }
                "numa_nodes" => numa_nodes = v.extract::<crate::ffi::StrictUsize>()?.0,
                "probe_source" => probe_source = Some(v.extract()?),
                _ => {}
            }
        }
    }
    let total_bytes =
        total_bytes.ok_or_else(|| PyValueError::new_err("mem_info missing total_bytes"))?;
    let available_bytes =
        available_bytes.ok_or_else(|| PyValueError::new_err("mem_info missing available_bytes"))?;
    let logical_cpus = logical_cpus.max(1);
    Ok((
        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes,
            cgroup_usage_bytes,
            scheduler_limit_bytes,
            logical_cpus,
            compressed_bytes,
            physical_cpus: physical_cpus.unwrap_or(logical_cpus).max(1),
            numa_nodes: numa_nodes.max(1),
            probe_source: probe_source.unwrap_or_else(|| "override".to_string()),
        },
        allocation_cpus.map(|c| c.max(1)),
    ))
}

fn resolve_mem_override(
    mem_info_override: Option<&Bound<'_, PyDict>>,
) -> PyResult<(Option<SystemMemoryInfo>, Option<usize>)> {
    match mem_info_override {
        Some(d) => {
            let (info, alloc_opt) = mem_info_from_dict(d)?;
            Ok((Some(info), alloc_opt))
        }
        None => Ok((None, Some(rs_probe_allocation_parallelism()))),
    }
}

/// Compute a dynamic streaming & Zarr v3 sharding / two-stage spill plan.
#[pyfunction]
#[pyo3(signature = (
    outer_shape,
    horiz_src_elements,
    horiz_tgt_shape,
    itemsize,
    num_concurrent_vars=1,
    source_outer_chunks=None,
    target_outer_chunks=None,
    target_horiz_chunks=None,
    explicit_batch_size=None,
    explicit_max_mem_bytes=None,
    zarr_v3_sharding_available=true,
    has_vertical_fn=false,
    dim0_inherited_batch=false,
    mem_info_override=None,
    num_workers=None,
    extra_private_bytes=0,
    total_levels=None,
    per_level_bytes=None,
    shared_mmap_bytes=0,
    storage_chunk_levels=None,
    prefetch_buffers=1,
    policy=None,
    state_bytes=0,
    tile_scratch_bytes=0,
))]
#[allow(clippy::too_many_arguments)]
fn plan_streaming_rechunk<'py>(
    py: Python<'py>,
    outer_shape: Vec<crate::ffi::StrictU64>,
    horiz_src_elements: crate::ffi::StrictU64,
    horiz_tgt_shape: Vec<crate::ffi::StrictU64>,
    itemsize: crate::ffi::StrictU64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] num_concurrent_vars: u64,
    source_outer_chunks: Option<Vec<crate::ffi::StrictU64>>,
    target_outer_chunks: Option<Vec<crate::ffi::StrictU64>>,
    target_horiz_chunks: Option<Vec<crate::ffi::StrictU64>>,
    explicit_batch_size: Option<crate::ffi::StrictU64>,
    explicit_max_mem_bytes: Option<crate::ffi::StrictU128>,
    zarr_v3_sharding_available: bool,
    has_vertical_fn: bool,
    dim0_inherited_batch: bool,
    mem_info_override: Option<&Bound<'py, PyDict>>,
    num_workers: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] extra_private_bytes: u64,
    total_levels: Option<crate::ffi::StrictUsize>,
    per_level_bytes: Option<crate::ffi::StrictU64>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] shared_mmap_bytes: u64,
    storage_chunk_levels: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] prefetch_buffers: usize,
    policy: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] state_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] tile_scratch_bytes: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let outer_shape: Vec<u64> = outer_shape.into_iter().map(|v| v.0).collect();
    let horiz_src_elements = horiz_src_elements.0;
    let horiz_tgt_shape: Vec<u64> = horiz_tgt_shape.into_iter().map(|v| v.0).collect();
    let itemsize = itemsize.0;
    let source_outer_chunks: Option<Vec<u64>> =
        source_outer_chunks.map(|vec| vec.into_iter().map(|v| v.0).collect());
    let target_outer_chunks: Option<Vec<u64>> =
        target_outer_chunks.map(|vec| vec.into_iter().map(|v| v.0).collect());
    let target_horiz_chunks: Option<Vec<u64>> =
        target_horiz_chunks.map(|vec| vec.into_iter().map(|v| v.0).collect());
    let explicit_batch_size = explicit_batch_size.map(|v| v.0);
    let explicit_max_mem_bytes = explicit_max_mem_bytes.map(|v| v.0);
    let num_workers = num_workers.map(|v| v.0);
    let total_levels = total_levels.map(|v| v.0);
    let per_level_bytes = per_level_bytes.map(|v| v.0);
    let storage_chunk_levels = storage_chunk_levels.map(|v| v.0);
    let policy_cfg = policy_from_opt_dict(policy)?;
    let (mem_override, alloc_cpus_override) = resolve_mem_override(mem_info_override)?;
    let fullpos_workers_env = py_workers_env();
    let eff_max_mem = explicit_max_mem_bytes.or_else(py_max_mem_env);
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let run = || {
        rs_plan_streaming_rechunk_with_streaming_policy_env(
            &outer_shape,
            horiz_src_elements,
            &horiz_tgt_shape,
            itemsize,
            num_concurrent_vars,
            source_outer_chunks.as_deref(),
            target_outer_chunks.as_deref(),
            target_horiz_chunks.as_deref(),
            explicit_batch_size,
            eff_max_mem,
            zarr_v3_sharding_available,
            has_vertical_fn,
            dim0_inherited_batch,
            mem_override.as_ref(),
            num_workers,
            extra_private_bytes,
            shared_mmap_bytes,
            total_levels,
            per_level_bytes,
            storage_chunk_levels,
            prefetch_buffers,
            fullpos_workers_env.as_deref(),
            rayon_threads_env.as_deref(),
            alloc_cpus_override,
            &policy_cfg,
            state_bytes,
            tile_scratch_bytes,
        )
    };
    let plan = if mem_override.is_some() {
        run()
    } else {
        crate::detach_serial(py, run)
    }
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    d.set_item("probe_source", &plan.probe_source)?;
    d.set_item("total_bytes", plan.total_bytes)?;
    d.set_item("available_bytes", plan.available_bytes)?;
    d.set_item("process_rss_bytes", plan.process_rss_bytes)?;
    d.set_item("budget_bytes", plan.budget_bytes)?;
    d.set_item("pareto_cap_bytes", plan.pareto_cap_bytes)?;
    d.set_item("per_plane_bytes", plan.per_plane_bytes)?;
    d.set_item("logical_cpus", plan.logical_cpus)?;
    d.set_item("strategy", &plan.strategy)?;
    d.set_item("batch_sizes", plan.batch_sizes)?;
    d.set_item("read_chunks", plan.read_chunks)?;
    d.set_item("write_chunks", plan.write_chunks)?;
    d.set_item("shard_chunks", plan.shard_chunks)?;
    d.set_item("temp_stages", stages_to_py_list(py, &plan.temp_stages)?)?;
    d.set_item(
        "estimated_working_set_bytes",
        plan.estimated_working_set_bytes,
    )?;
    d.set_item("total_io_ops", plan.total_io_ops)?;
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("rayon_threads_per_worker", plan.rayon_threads_per_worker)?;
    d.set_item(
        "single_process_rayon_threads",
        plan.single_process_rayon_threads,
    )?;
    d.set_item("prefetch_buffers", plan.prefetch_buffers)?;
    d.set_item("extra_private_bytes", plan.extra_private_bytes)?;
    d.set_item("shared_mmap_bytes", plan.shared_mmap_bytes)?;
    d.set_item("vertical_chunk_levels", plan.vertical_chunk_levels)?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("warnings", plan.warnings)?;
    Ok(d)
}

/// Closed-loop runtime RSS governor adjusting the next outer batch window.
#[pyfunction]
#[pyo3(signature = (
    current_batch,
    align_chunks,
    outer_shape,
    baseline_rss_bytes,
    current_rss_bytes,
    available_bytes,
    budget_bytes,
    estimated_working_set_bytes,
    allow_coalesce=true,
    pareto_cap_bytes=None,
    num_workers=None,
    extra_private_bytes=0,
    shared_mmap_bytes=0,
    policy=None,
))]
#[allow(clippy::too_many_arguments)]
fn adjust_batch_window<'py>(
    py: Python<'py>,
    current_batch: Vec<crate::ffi::StrictU64>,
    align_chunks: Vec<crate::ffi::StrictU64>,
    outer_shape: Vec<crate::ffi::StrictU64>,
    baseline_rss_bytes: crate::ffi::StrictU64,
    current_rss_bytes: crate::ffi::StrictU64,
    available_bytes: crate::ffi::StrictU64,
    budget_bytes: crate::ffi::StrictU128,
    estimated_working_set_bytes: crate::ffi::StrictU128,
    allow_coalesce: bool,
    pareto_cap_bytes: Option<crate::ffi::StrictU128>,
    num_workers: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] extra_private_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] shared_mmap_bytes: u64,
    policy: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let current_batch: Vec<u64> = current_batch.into_iter().map(|v| v.0).collect();
    let align_chunks: Vec<u64> = align_chunks.into_iter().map(|v| v.0).collect();
    let outer_shape: Vec<u64> = outer_shape.into_iter().map(|v| v.0).collect();
    let baseline_rss_bytes = baseline_rss_bytes.0;
    let current_rss_bytes = current_rss_bytes.0;
    let available_bytes = available_bytes.0;
    let budget_bytes = budget_bytes.0;
    let estimated_working_set_bytes = estimated_working_set_bytes.0;
    let pareto_cap_bytes = pareto_cap_bytes.map(|v| v.0);
    let num_workers = num_workers.map(|v| v.0);
    let policy_cfg = policy_from_opt_dict(policy)?;
    let fullpos_workers_env = py_workers_env();
    let adj = rs_adjust_batch_window_with_policy_env(
        &current_batch,
        &align_chunks,
        &outer_shape,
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
        fullpos_workers_env.as_deref(),
        &policy_cfg,
    )
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    d.set_item("next_batch", adj.next_batch)?;
    d.set_item("action", &adj.action)?;
    d.set_item("rss_delta_bytes", adj.rss_delta_bytes)?;
    d.set_item("effective_budget_bytes", adj.effective_budget_bytes)?;
    Ok(d)
}

/// Closed-loop vertical chunk governor adjusting `chunk_levels` under live RSS pressure.
#[pyfunction]
#[pyo3(signature = (
    current_chunk_levels,
    total_levels,
    storage_chunk_levels=None,
    baseline_rss_bytes=0,
    current_rss_bytes=0,
    available_bytes=0,
    budget_bytes=1,
    per_level_bytes=1,
    prefetch_buffers=1,
    allow_grow=false,
    num_workers=None,
    extra_private_bytes=0,
    shared_mmap_bytes=0,
    policy=None,
))]
#[allow(clippy::too_many_arguments)]
fn adjust_vertical_chunk_levels<'py>(
    py: Python<'py>,
    current_chunk_levels: crate::ffi::StrictUsize,
    total_levels: crate::ffi::StrictUsize,
    storage_chunk_levels: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] baseline_rss_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] current_rss_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] available_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u128)] budget_bytes: u128,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] per_level_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] prefetch_buffers: usize,
    allow_grow: bool,
    num_workers: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] extra_private_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] shared_mmap_bytes: u64,
    policy: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let current_chunk_levels = current_chunk_levels.0;
    let total_levels = total_levels.0;
    let storage_chunk_levels = storage_chunk_levels.map(|v| v.0);
    let num_workers = num_workers.map(|v| v.0);
    let policy_cfg = policy_from_opt_dict(policy)?;
    let fullpos_workers_env = py_workers_env();
    let adj = rs_adjust_vertical_chunk_levels_with_policy_env(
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
        fullpos_workers_env.as_deref(),
        &policy_cfg,
    )
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    d.set_item("next_chunk_levels", adj.next_chunk_levels)?;
    d.set_item("action", &adj.action)?;
    d.set_item("rss_delta_bytes", adj.rss_delta_bytes)?;
    d.set_item("effective_budget_bytes", adj.effective_budget_bytes)?;
    Ok(d)
}

/// Plan a safe multi-worker process and Rayon thread pool configuration.
#[pyfunction]
#[pyo3(signature = (
    task_count=None,
    per_worker_base_bytes=0,
    extra_private_bytes=0,
    per_task_bytes=0,
    min_worker_budget_bytes=None,
    max_workers=None,
    threads_per_worker=None,
    total_levels=None,
    per_level_bytes=None,
    explicit_max_mem_bytes=None,
    mem_info_override=None,
    shared_mmap_bytes=0,
    storage_chunk_levels=None,
    prefetch_buffers=1,
    prefer_physical_cores=false,
    clamp_low_ram=true,
    state_bytes=None,
    per_level_input_bytes=None,
    tile_scratch_bytes=None,
    policy=None,
))]
#[allow(clippy::too_many_arguments)]
fn plan_worker_pool<'py>(
    py: Python<'py>,
    task_count: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] per_worker_base_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] extra_private_bytes: u64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] per_task_bytes: u64,
    min_worker_budget_bytes: Option<crate::ffi::StrictU64>,
    max_workers: Option<crate::ffi::StrictUsize>,
    threads_per_worker: Option<crate::ffi::StrictUsize>,
    total_levels: Option<crate::ffi::StrictUsize>,
    per_level_bytes: Option<crate::ffi::StrictU64>,
    explicit_max_mem_bytes: Option<crate::ffi::StrictU128>,
    mem_info_override: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u64)] shared_mmap_bytes: u64,
    storage_chunk_levels: Option<crate::ffi::StrictUsize>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] prefetch_buffers: usize,
    prefer_physical_cores: bool,
    clamp_low_ram: bool,
    state_bytes: Option<crate::ffi::StrictU64>,
    per_level_input_bytes: Option<crate::ffi::StrictU64>,
    tile_scratch_bytes: Option<crate::ffi::StrictU64>,
    policy: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let task_count = task_count.map(|v| v.0);
    let min_worker_budget_bytes = min_worker_budget_bytes.map(|v| v.0);
    let max_workers = max_workers.map(|v| v.0);
    let threads_per_worker = threads_per_worker.map(|v| v.0);
    let total_levels = total_levels.map(|v| v.0);
    let per_level_bytes = per_level_bytes.map(|v| v.0);
    let explicit_max_mem_bytes = explicit_max_mem_bytes.map(|v| v.0);
    let storage_chunk_levels = storage_chunk_levels.map(|v| v.0);
    let state_bytes = state_bytes.map(|v| v.0);
    let per_level_input_bytes = per_level_input_bytes.map(|v| v.0);
    let tile_scratch_bytes = tile_scratch_bytes.map(|v| v.0);
    let policy_cfg = policy_from_opt_dict(policy)?;
    let (mem_override, alloc_cpus_override) = resolve_mem_override(mem_info_override)?;
    let fullpos_workers_env = py_workers_env();
    let eff_max_mem = explicit_max_mem_bytes.or_else(py_max_mem_env);
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let streaming_sizing =
        if state_bytes.is_some() || per_level_input_bytes.is_some() || tile_scratch_bytes.is_some()
        {
            Some(StreamingSizing {
                state_bytes: state_bytes.unwrap_or(0),
                per_level_input_bytes: per_level_input_bytes.unwrap_or(0),
                tile_scratch_bytes: tile_scratch_bytes.unwrap_or(0),
            })
        } else {
            None
        };
    let run = || {
        rs_plan_worker_pool_with_policy_env(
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
            mem_override.as_ref(),
            fullpos_workers_env.as_deref(),
            rayon_threads_env.as_deref(),
            alloc_cpus_override,
            streaming_sizing,
            &policy_cfg,
        )
    };
    let plan = if mem_override.is_some() {
        run()
    } else {
        crate::detach_serial(py, run)
    }
    .map_err(error_to_py)?;

    let env_dict = PyDict::new(py);
    for (k, v) in &plan.env_recommendations {
        env_dict.set_item(k, v)?;
    }

    let d = PyDict::new(py);
    d.set_item("probe_source", &plan.probe_source)?;
    d.set_item("total_bytes", plan.total_bytes)?;
    d.set_item("available_bytes", plan.available_bytes)?;
    d.set_item("logical_cpus", plan.logical_cpus)?;
    d.set_item("physical_cpus", plan.physical_cpus)?;
    d.set_item("numa_nodes", plan.numa_nodes)?;
    d.set_item("numa_aligned", plan.numa_aligned)?;
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("rayon_threads_per_worker", plan.rayon_threads_per_worker)?;
    d.set_item("per_worker_budget_bytes", plan.per_worker_budget_bytes)?;
    d.set_item("estimated_total_rss_bytes", plan.estimated_total_rss_bytes)?;
    d.set_item("shared_mmap_bytes", plan.shared_mmap_bytes)?;
    d.set_item("prefetch_buffers", plan.prefetch_buffers)?;
    d.set_item("storage_chunk_levels", plan.storage_chunk_levels)?;
    d.set_item("vertical_chunk_levels", plan.vertical_chunk_levels)?;
    d.set_item("task_count", plan.task_count)?;
    d.set_item("waves", plan.waves)?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("low_ram_clamped", plan.low_ram_clamped)?;
    d.set_item("env_recommendations", env_dict)?;
    d.set_item("warnings", plan.warnings)?;
    Ok(d)
}

/// GIL-released Rayon parallel tile repacker for contiguous POD NumPy arrays.
#[pyfunction]
fn repack_contiguous_tiles<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyUntypedArray>,
    tile_shape: Vec<crate::ffi::StrictUsize>,
) -> PyResult<Bound<'py, PyList>> {
    let tile_shape: Vec<usize> = tile_shape.into_iter().map(|v| v.0).collect();
    if arr.dtype().has_object() {
        return Err(PyValueError::new_err(
            "repack_contiguous_tiles does not support object dtypes",
        ));
    }
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "repack_contiguous_tiles requires a C-contiguous NumPy array",
        ));
    }
    let shape = arr.shape().to_vec();
    let itemsize = arr.dtype().itemsize();
    let nelem = arr.len();
    let nbytes = nelem
        .checked_mul(itemsize)
        .ok_or_else(|| PyValueError::new_err("array byte length overflow"))?;

    let src_bytes: &[u8] = if nbytes == 0 {
        &[]
    } else {
        // SAFETY: `arr` is a valid non-empty NumPy array; reading `fields.data` is valid.
        let data_ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
        if data_ptr.is_null() {
            return Err(PyValueError::new_err("array data buffer pointer is null"));
        }
        // SAFETY: `arr` is C-contiguous, non-null, and alive for the lifetime of this function.
        unsafe { core::slice::from_raw_parts(data_ptr, nbytes) }
    };
    let tiles = detach_scoped(py, || {
        rs_repack_contiguous_tiles(src_bytes, &shape, &tile_shape, itemsize)
    })
    .map_err(error_to_py)?;

    let out = PyList::empty(py);
    for (starts, buf) in tiles {
        let sub_shape: Vec<usize> = starts
            .iter()
            .zip(shape.iter())
            .zip(tile_shape.iter())
            .map(|((&st, &sh), &ts)| (sh - st).min(ts.max(1)))
            .collect();
        let py_bytes = PyBytes::new(py, &buf);
        out.append((starts, sub_shape, py_bytes))?;
    }
    Ok(out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe_system_memory, m)?)?;
    m.add_function(wrap_pyfunction!(consolidate_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(multistage_rechunking_plan, m)?)?;
    m.add_function(wrap_pyfunction!(plan_streaming_rechunk, m)?)?;
    m.add_function(wrap_pyfunction!(adjust_batch_window, m)?)?;
    m.add_function(wrap_pyfunction!(adjust_vertical_chunk_levels, m)?)?;
    m.add_function(wrap_pyfunction!(plan_worker_pool, m)?)?;
    m.add_function(wrap_pyfunction!(repack_contiguous_tiles, m)?)?;
    Ok(())
}

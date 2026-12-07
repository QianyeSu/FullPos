//! PyO3 bindings for [`fullpos_core::planner`]: cross-platform memory probe,
//! overflow-safe `u128` streaming/rechunking planner, closed-loop RSS governor,
//! and GIL-released parallel block tile repacker.

use fullpos_core::planner::{
    adjust_batch_window_multiprocess as rs_adjust_batch_window_multiprocess,
    consolidate_chunks as rs_consolidate_chunks,
    multistage_rechunking_plan as rs_multistage_rechunking_plan,
    plan_streaming_rechunk_with_vertical_env as rs_plan_streaming_rechunk_with_vertical_env,
    plan_worker_pool_with_full_env as rs_plan_worker_pool_with_full_env,
    probe_allocation_parallelism as rs_probe_allocation_parallelism,
    probe_system_memory as rs_probe_system_memory,
    repack_contiguous_tiles as rs_repack_contiguous_tiles, RechunkStage, SystemMemoryInfo,
};
use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::error_to_py;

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
    let info = py.detach(rs_probe_system_memory);
    mem_info_to_dict(py, &info)
}

/// Consolidate integer multiples of `base_chunks` within `max_bytes`.
#[pyfunction]
#[pyo3(signature = (shape, base_chunks, itemsize, max_bytes, axis_priority=None, fixed_axes=None))]
fn consolidate_chunks(
    shape: Vec<u64>,
    base_chunks: Vec<u64>,
    itemsize: u64,
    max_bytes: u128,
    axis_priority: Option<Vec<usize>>,
    fixed_axes: Option<Vec<bool>>,
) -> PyResult<Vec<u64>> {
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
    shape: Vec<u64>,
    source_chunks: Vec<u64>,
    target_chunks: Vec<u64>,
    itemsize: u64,
    max_mem_bytes: u128,
) -> PyResult<Bound<'_, PyDict>> {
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
    let total_bytes: u64 = d
        .get_item("total_bytes")?
        .ok_or_else(|| PyValueError::new_err("mem_info missing total_bytes"))?
        .extract()?;
    let available_bytes: u64 = d
        .get_item("available_bytes")?
        .ok_or_else(|| PyValueError::new_err("mem_info missing available_bytes"))?
        .extract()?;
    let process_rss_bytes: u64 = d
        .get_item("process_rss_bytes")?
        .map_or(Ok(0), |v| v.extract())?;
    let cgroup_limit_bytes: Option<u64> = d
        .get_item("cgroup_limit_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let cgroup_usage_bytes: Option<u64> = d
        .get_item("cgroup_usage_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let scheduler_limit_bytes: Option<u64> = d
        .get_item("scheduler_limit_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let logical_cpus: usize = d.get_item("logical_cpus")?.map_or(Ok(1), |v| v.extract())?;
    let allocation_cpus: Option<usize> = d
        .get_item("allocation_cpus")?
        .map_or(Ok(None), |v| v.extract())?;
    let probe_source: String = d
        .get_item("probe_source")?
        .map_or(Ok("override".to_string()), |v| v.extract())?;
    Ok((
        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes,
            cgroup_usage_bytes,
            scheduler_limit_bytes,
            logical_cpus: logical_cpus.max(1),
            probe_source,
        },
        allocation_cpus.map(|c| c.max(1)),
    ))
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
))]
#[allow(clippy::too_many_arguments)]
fn plan_streaming_rechunk<'py>(
    py: Python<'py>,
    outer_shape: Vec<u64>,
    horiz_src_elements: u64,
    horiz_tgt_shape: Vec<u64>,
    itemsize: u64,
    num_concurrent_vars: u64,
    source_outer_chunks: Option<Vec<u64>>,
    target_outer_chunks: Option<Vec<u64>>,
    target_horiz_chunks: Option<Vec<u64>>,
    explicit_batch_size: Option<u64>,
    explicit_max_mem_bytes: Option<u128>,
    zarr_v3_sharding_available: bool,
    has_vertical_fn: bool,
    dim0_inherited_batch: bool,
    mem_info_override: Option<&Bound<'py, PyDict>>,
    num_workers: Option<usize>,
    extra_private_bytes: u64,
    total_levels: Option<usize>,
    per_level_bytes: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_override = mem_info_override.map(mem_info_from_dict).transpose()?;
    let (mem_override, alloc_cpus_override) = match parsed_override {
        Some((info, alloc_opt)) => (Some(info), alloc_opt),
        None => (None, Some(rs_probe_allocation_parallelism())),
    };
    let fullpos_workers_env = std::env::var("FULLPOS_NUM_WORKERS").ok();
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let plan = py
        .detach(|| {
            rs_plan_streaming_rechunk_with_vertical_env(
                &outer_shape,
                horiz_src_elements,
                &horiz_tgt_shape,
                itemsize,
                num_concurrent_vars,
                source_outer_chunks.as_deref(),
                target_outer_chunks.as_deref(),
                target_horiz_chunks.as_deref(),
                explicit_batch_size,
                explicit_max_mem_bytes,
                zarr_v3_sharding_available,
                has_vertical_fn,
                dim0_inherited_batch,
                mem_override.as_ref(),
                num_workers,
                extra_private_bytes,
                total_levels,
                per_level_bytes,
                fullpos_workers_env.as_deref(),
                rayon_threads_env.as_deref(),
                alloc_cpus_override,
            )
        })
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
    d.set_item("extra_private_bytes", plan.extra_private_bytes)?;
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
))]
#[allow(clippy::too_many_arguments)]
fn adjust_batch_window(
    py: Python<'_>,
    current_batch: Vec<u64>,
    align_chunks: Vec<u64>,
    outer_shape: Vec<u64>,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    estimated_working_set_bytes: u128,
    allow_coalesce: bool,
    pareto_cap_bytes: Option<u128>,
    num_workers: Option<usize>,
    extra_private_bytes: u64,
) -> PyResult<Bound<'_, PyDict>> {
    let adj = rs_adjust_batch_window_multiprocess(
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
    )
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    d.set_item("next_batch", adj.next_batch)?;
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
))]
#[allow(clippy::too_many_arguments)]
fn plan_worker_pool<'py>(
    py: Python<'py>,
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
    mem_info_override: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_override = mem_info_override.map(mem_info_from_dict).transpose()?;
    let (mem_override, alloc_cpus_override) = match parsed_override {
        Some((info, alloc_opt)) => (Some(info), alloc_opt),
        None => (None, Some(rs_probe_allocation_parallelism())),
    };
    let fullpos_workers_env = std::env::var("FULLPOS_NUM_WORKERS").ok();
    let rayon_threads_env = std::env::var("RAYON_NUM_THREADS").ok();
    let plan = py
        .detach(|| {
            rs_plan_worker_pool_with_full_env(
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
                mem_override.as_ref(),
                fullpos_workers_env.as_deref(),
                rayon_threads_env.as_deref(),
                alloc_cpus_override,
            )
        })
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
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("rayon_threads_per_worker", plan.rayon_threads_per_worker)?;
    d.set_item("per_worker_budget_bytes", plan.per_worker_budget_bytes)?;
    d.set_item("estimated_total_rss_bytes", plan.estimated_total_rss_bytes)?;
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
    tile_shape: Vec<usize>,
) -> PyResult<Bound<'py, PyList>> {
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

    // Safety: array is C-contiguous, alive for the lifetime of this function, and read-only.
    let src_bytes: &[u8] = if nbytes == 0 {
        &[]
    } else {
        let data_ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
        if data_ptr.is_null() {
            return Err(PyValueError::new_err("array data buffer pointer is null"));
        }
        unsafe { core::slice::from_raw_parts(data_ptr, nbytes) }
    };
    let tiles = py
        .detach(|| rs_repack_contiguous_tiles(src_bytes, &shape, &tile_shape, itemsize))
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
    m.add_function(wrap_pyfunction!(plan_worker_pool, m)?)?;
    m.add_function(wrap_pyfunction!(repack_contiguous_tiles, m)?)?;
    Ok(())
}

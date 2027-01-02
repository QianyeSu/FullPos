from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from fullpos import Regridder, plan_stream_regrid, stream_regrid
from fullpos._resource_budget import active_rayon_threads, scoped_threads
from fullpos.grids import gaussian_latitudes, regular_longitudes
from fullpos.interpolation import zarr_io

MIB = 1024 * 1024
GIB = 1024 * MIB


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _mock_mem(
    *,
    total_gib: int = 128,
    avail_gib: int = 64,
    cpus: int = 8,
    rss_mib: int = 128,
) -> dict[str, Any]:
    return {
        "total_bytes": total_gib * GIB,
        "available_bytes": avail_gib * GIB,
        "process_rss_bytes": rss_mib * MIB,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": cpus,
        "physical_cpus": max(1, cpus // 2),
        "numa_nodes": 1,
        "compressed_bytes": None,
        "probe_source": "mock",
    }


def _sample_f64_dataset(
    *, nt: int = 8, nl: int = 4, include_nan: bool = False
) -> xr.Dataset:
    rng = np.random.default_rng(42)
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    grid_attrs = {
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": 16,
        "GRIB_Nj": 8,
        "GRIB_numberOfPoints": 128,
    }
    t_vals = (250.0 + 30.0 * rng.standard_normal((nt, nl, 8, 16))).astype(np.float64)
    u_vals = (10.0 * rng.standard_normal((nt, nl, 8, 16))).astype(np.float64)
    v_vals = (10.0 * rng.standard_normal((nt, nl, 8, 16))).astype(np.float64)
    if include_nan:
        t_vals[1, 0, 2, 3] = np.nan
        t_vals[nt - 1, nl - 1, 5, 7] = np.nan
    return xr.Dataset(
        data_vars={
            "t": (("time", "level", "latitude", "longitude"), t_vals, dict(grid_attrs)),
            "u": (("time", "level", "latitude", "longitude"), u_vals, dict(grid_attrs)),
            "v": (("time", "level", "latitude", "longitude"), v_vals, dict(grid_attrs)),
        },
        coords={
            "time": np.arange(nt),
            "level": np.arange(nl),
            "latitude": ("latitude", lats),
            "longitude": ("longitude", lons),
        },
    )


def _active_pipeline_threads() -> list[str]:
    return [
        t.name
        for t in threading.enumerate()
        if t.is_alive()
        and (
            t.name.startswith("fullpos-zarr-read")
            or t.name.startswith("fullpos-zarr-write")
        )
    ]


def test_f64_pipeline_numerical_parity_direct_sharded_and_two_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=8, nl=4, include_nan=False)
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))

    # Sequential reference (in-memory)
    ref_direct = stream_regrid(
        ds, regridder=rg, vector_pairs=[("u", "v")], output_store=None
    )

    # 1. Direct single-pass multi-slab pipeline (scalar + vector_pairs)
    out_direct = stream_regrid(
        ds,
        regridder=rg,
        vector_pairs=[("u", "v")],
        chunks={"time": 2, "level": 2},
        batch_size=2,
        max_mem="1GiB",
        output_store=tmp_path / "direct_f64.zarr",
        zarr_format=zfmt,
    ).load()
    for name in ("t", "u", "v"):
        np.testing.assert_allclose(
            out_direct[name].values,
            ref_direct[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # 2. Zarr v3 sharded multi-slab pipeline
    if zfmt == 3:
        plan_shard = plan_stream_regrid(
            ds,
            regridder=rg,
            vector_pairs=[("u", "v")],
            chunks={"time": 2, "level": 2, "latitude": 3, "longitude": 6},
            max_mem="1GiB",
            output_store=tmp_path / "sharded_f64.zarr",
            zarr_format=3,
        )
        assert plan_shard.strategy == "zarr_v3_sharded"
        out_shard = stream_regrid(
            ds,
            regridder=rg,
            vector_pairs=[("u", "v")],
            chunks={"time": 2, "level": 2, "latitude": 3, "longitude": 6},
            max_mem="1GiB",
            output_store=tmp_path / "sharded_f64.zarr",
            zarr_format=3,
        ).load()
        for name in ("t", "u", "v"):
            np.testing.assert_allclose(
                out_shard[name].values,
                ref_direct[name].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

    # 3. Two-stage temp store pipeline
    plan_two = plan_stream_regrid(
        ds,
        regridder=rg,
        vector_pairs=[("u", "v")],
        chunks={"time": 8, "level": 4, "latitude": 3, "longitude": 6},
        max_mem="48KiB",
        output_store=tmp_path / "two_stage_f64.zarr",
        zarr_format=zfmt,
    )
    assert plan_two.strategy == "two_stage_temp_store"
    out_two = stream_regrid(
        ds,
        regridder=rg,
        vector_pairs=[("u", "v")],
        chunks={"time": 8, "level": 4, "latitude": 3, "longitude": 6},
        max_mem="48KiB",
        output_store=tmp_path / "two_stage_f64.zarr",
        zarr_format=zfmt,
    ).load()
    for name in ("t", "u", "v"):
        np.testing.assert_allclose(
            out_two[name].values,
            ref_direct[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # 4. vertical_fn f64 parity (including NaN preservation with equal_nan=True)
    ds_nan = _sample_f64_dataset(nt=8, nl=4, include_nan=True)[["t"]]
    rg_nan = Regridder(
        "F4", "LL30.0", method="bilinear", missing_policy="missing_if_any_missing"
    )

    def _vfn(chunk: xr.Dataset) -> xr.Dataset:
        return xr.Dataset(
            {"t_mean": chunk["t"].mean(dim="level", skipna=False) * 1.25 - 10.0}
        )

    ref_vfn = stream_regrid(
        ds_nan,
        regridder=rg_nan,
        chunks={"time": 2},
        batch_size=2,
        vertical_fn=_vfn,
        output_store=None,
    )
    out_vfn = stream_regrid(
        ds_nan,
        regridder=rg_nan,
        chunks={"time": 2},
        batch_size=2,
        max_mem="1GiB",
        vertical_fn=_vfn,
        output_store=tmp_path / "vfn_f64.zarr",
        zarr_format=zfmt,
    ).load()
    np.testing.assert_allclose(
        out_vfn["t_mean"].values,
        ref_vfn["t_mean"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    assert np.isnan(out_vfn["t_mean"].values).any()


def test_single_process_thread_restoration_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=6, nl=2)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)

    # Multi-worker plan (4 workers on 8 CPUs -> rayon_threads_per_worker=2,
    # single_process_rayon_threads=8).
    plan = plan_stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 2},
        batch_size=2,
        max_mem="1GiB",
        num_workers=4,
        output_store=tmp_path / "threads_direct.zarr",
        zarr_format=zfmt,
    )
    assert plan.num_workers == 4
    assert plan.rayon_threads_per_worker == 2
    assert plan.single_process_rayon_threads == 8

    observed_threads: list[int] = []
    orig_regrid_chunk = zarr_io._regrid_one_dataset_chunk

    def _spy_regrid_chunk(*args: Any, **kwargs: Any) -> xr.Dataset:
        observed_threads.append(active_rayon_threads())
        return orig_regrid_chunk(*args, **kwargs)

    monkeypatch.setattr(zarr_io, "_regrid_one_dataset_chunk", _spy_regrid_chunk)
    out = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 2},
        batch_size=2,
        max_mem="1GiB",
        num_workers=4,
        output_store=tmp_path / "threads_direct.zarr",
        zarr_format=zfmt,
    ).load()
    ref = rg.regrid_dataset(ds)
    np.testing.assert_allclose(
        out["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    # Regression guard: fails if single-process Rayon threads revert to alloc_cpus / eff_workers (=2).
    assert observed_threads
    assert all(t == 8 for t in observed_threads), (
        f"Expected full single-process Rayon threads (8), got {observed_threads}"
    )

    # Explicit num_threads, outer scoped_threads, and RAYON_NUM_THREADS are honored.
    observed_threads.clear()
    with scoped_threads(3):
        stream_regrid(
            ds,
            regridder=rg,
            chunks={"time": 2},
            batch_size=2,
            max_mem="1GiB",
            num_workers=4,
            output_store=tmp_path / "threads_scoped.zarr",
            zarr_format=zfmt,
        )
    assert observed_threads and all(t == 3 for t in observed_threads)

    observed_threads.clear()
    monkeypatch.setenv("RAYON_NUM_THREADS", "5")
    stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 2},
        batch_size=2,
        max_mem="1GiB",
        num_workers=4,
        output_store=tmp_path / "threads_env.zarr",
        zarr_format=zfmt,
    )
    assert observed_threads and all(t == 5 for t in observed_threads)


@pytest.mark.parametrize("with_vfn", [False, True])
def test_pipeline_read_ahead_and_write_behind_overlap_and_strict_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_vfn: bool,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=8, nl=2)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))

    state_lock = threading.Lock()
    in_compute = False
    in_write = 0
    max_concurrent_writes = 0
    read_overlapped_compute = False
    write_overlapped_compute = False
    write_order: list[int] = []
    init_done = False
    write_before_init = False

    orig_slice_mask = zarr_io._slice_src_mask_for_region
    orig_regrid = zarr_io._regrid_one_dataset_chunk
    orig_write = zarr_io._write_zarr_region_chunk
    orig_init = zarr_io._initialize_zarr_store

    def _tracked_init(*args: Any, **kwargs: Any) -> None:
        nonlocal init_done
        orig_init(*args, **kwargs)
        with state_lock:
            init_done = True

    def _tracked_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal read_overlapped_compute
        time.sleep(0.025)
        with state_lock:
            if in_compute:
                read_overlapped_compute = True
        return orig_slice_mask(*args, **kwargs)

    def _tracked_compute(*args: Any, **kwargs: Any) -> xr.Dataset:
        nonlocal in_compute
        with state_lock:
            in_compute = True
        try:
            time.sleep(0.03)
            return orig_regrid(*args, **kwargs)
        finally:
            with state_lock:
                in_compute = False

    def _tracked_write(
        chunk_out: xr.Dataset, region_dict: dict[str, slice], target_info: Any
    ) -> None:
        nonlocal in_write, max_concurrent_writes, write_overlapped_compute
        nonlocal write_before_init
        with state_lock:
            if not init_done:
                write_before_init = True
            in_write += 1
            max_concurrent_writes = max(max_concurrent_writes, in_write)
            write_order.append(int(region_dict["time"].start))
        try:
            time.sleep(0.025)
            with state_lock:
                if in_compute:
                    write_overlapped_compute = True
            orig_write(chunk_out, region_dict, target_info)
        finally:
            with state_lock:
                in_write -= 1

    monkeypatch.setattr(zarr_io, "_initialize_zarr_store", _tracked_init)
    monkeypatch.setattr(zarr_io, "_slice_src_mask_for_region", _tracked_read)
    monkeypatch.setattr(zarr_io, "_regrid_one_dataset_chunk", _tracked_compute)
    monkeypatch.setattr(zarr_io, "_write_zarr_region_chunk", _tracked_write)

    vfn = (lambda c: c * 2.0) if with_vfn else None
    out = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 2},
        batch_size=2,
        max_mem="1GiB",
        vertical_fn=vfn,
        output_store=tmp_path / f"overlap_{with_vfn}.zarr",
        zarr_format=zfmt,
    ).load()

    ref = rg.regrid_dataset(ds)
    if with_vfn:
        ref = ref * 2.0
    np.testing.assert_allclose(
        out["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    assert not write_before_init, "Zarr write dispatched before template initialization"
    assert max_concurrent_writes == 1, "Concurrent Zarr writes must never overlap"
    expected_order = [0, 2, 4, 6] if with_vfn else [0, 1, 2, 3, 4, 5, 6, 7]
    assert write_order == expected_order, (
        f"Expected strict slab order {expected_order}, got {write_order}"
    )
    assert read_overlapped_compute, "Read-ahead did not overlap with compute"
    assert write_overlapped_compute, "Write-behind did not overlap with compute"
    assert not _active_pipeline_threads()


def test_pipeline_synchronous_fallback_single_slab_and_memory_pressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=4, nl=2)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))

    exec_created = 0
    orig_tpe = zarr_io.ThreadPoolExecutor

    def _counting_tpe(*args: Any, **kwargs: Any) -> Any:
        nonlocal exec_created
        exec_created += 1
        return orig_tpe(*args, **kwargs)

    monkeypatch.setattr(zarr_io, "ThreadPoolExecutor", _counting_tpe)

    ref = rg.regrid_dataset(ds)

    # 1. Single-slab fallback: batch_size covers all outer dims -> zero executors spawned.
    out_single = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 4, "level": 2},
        batch_size=8,
        max_mem="1GiB",
        output_store=tmp_path / "sync_single.zarr",
        zarr_format=zfmt,
    ).load()
    assert exec_created == 0
    np.testing.assert_allclose(
        out_single["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2. Memory-pressure fallback with prefetch_buffers=1: tight budget disables pipelining.
    out_tight = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 1, "level": 2},
        batch_size=2,
        max_mem="8KiB",
        prefetch_buffers=1,
        output_store=tmp_path / "sync_pressure.zarr",
        zarr_format=zfmt,
    ).load()
    assert exec_created == 0
    np.testing.assert_allclose(
        out_tight["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_prefetch_buffers_memory_budget_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=16, nl=2)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))

    plan_1 = plan_stream_regrid(
        ds,
        regridder=rg,
        max_mem="64KiB",
        prefetch_buffers=1,
        output_store=tmp_path / "pf1.zarr",
        zarr_format=zfmt,
    )
    plan_3 = plan_stream_regrid(
        ds,
        regridder=rg,
        max_mem="64KiB",
        prefetch_buffers=3,
        output_store=tmp_path / "pf3.zarr",
        zarr_format=zfmt,
    )
    assert plan_1.prefetch_buffers == 1
    assert plan_3.prefetch_buffers == 3
    assert plan_3.per_plane_bytes == plan_1.per_plane_bytes * 3
    assert plan_3.estimated_working_set_bytes <= plan_3.budget_bytes
    assert (
        plan_3.batch_sizes["time"] * plan_3.batch_sizes["level"]
        <= plan_1.batch_sizes["time"] * plan_1.batch_sizes["level"]
    )

    out_pf3 = stream_regrid(
        ds,
        regridder=rg,
        max_mem="64KiB",
        prefetch_buffers=3,
        output_store=tmp_path / "pf3_run.zarr",
        zarr_format=zfmt,
    ).load()
    ref = rg.regrid_dataset(ds)
    np.testing.assert_allclose(
        out_pf3["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("fail_stage", ["read", "compute", "write"])
@pytest.mark.parametrize("with_vfn", [False, True])
def test_pipeline_exception_propagation_and_clean_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_stage: str,
    with_vfn: bool,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=8, nl=2)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))

    calls = {"read": 0, "compute": 0, "write": 0}
    orig_slice_mask = zarr_io._slice_src_mask_for_region
    orig_regrid = zarr_io._regrid_one_dataset_chunk
    orig_write = zarr_io._write_zarr_region_chunk

    if fail_stage == "read":

        def _failing_read(*args: Any, **kwargs: Any) -> Any:
            calls["read"] += 1
            if calls["read"] == 2:
                raise RuntimeError("injected read failure")
            return orig_slice_mask(*args, **kwargs)

        monkeypatch.setattr(zarr_io, "_slice_src_mask_for_region", _failing_read)
    elif fail_stage == "compute":

        def _failing_compute(*args: Any, **kwargs: Any) -> xr.Dataset:
            calls["compute"] += 1
            if calls["compute"] == 2:
                raise RuntimeError("injected compute failure")
            return orig_regrid(*args, **kwargs)

        monkeypatch.setattr(zarr_io, "_regrid_one_dataset_chunk", _failing_compute)
    else:

        def _failing_write(*args: Any, **kwargs: Any) -> None:
            calls["write"] += 1
            if calls["write"] == 2:
                raise RuntimeError("injected write failure")
            orig_write(*args, **kwargs)

        monkeypatch.setattr(zarr_io, "_write_zarr_region_chunk", _failing_write)

    vfn = (lambda c: c + 1.0) if with_vfn else None
    with pytest.raises(RuntimeError, match=f"injected {fail_stage} failure"):
        stream_regrid(
            ds,
            regridder=rg,
            chunks={"time": 2},
            batch_size=2,
            max_mem="1GiB",
            vertical_fn=vfn,
            output_store=tmp_path / f"fail_{fail_stage}_{with_vfn}.zarr",
            zarr_format=zfmt,
        )

    assert not _active_pipeline_threads(), (
        f"Leaked pipeline threads after {fail_stage} failure: {_active_pipeline_threads()}"
    )

    # Confirm subsequent normal run succeeds cleanly with exact values.
    monkeypatch.undo()
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))
    out_ok = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 2},
        batch_size=2,
        max_mem="1GiB",
        vertical_fn=vfn,
        output_store=tmp_path / f"recover_{fail_stage}_{with_vfn}.zarr",
        zarr_format=zfmt,
    ).load()
    ref = rg.regrid_dataset(ds)
    if with_vfn:
        ref = ref + 1.0
    np.testing.assert_allclose(
        out_ok["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_pipeline_drains_futures_before_governor_batch_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    ds = _sample_f64_dataset(nt=8, nl=2)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: _mock_mem(cpus=8))

    gov_calls = 0

    def _mock_governor(
        rs_planner: Any,
        plan: Any,
        *,
        cur_batch: list[int],
        step_start: int,
        **kwargs: Any,
    ) -> list[int] | None:
        nonlocal gov_calls
        gov_calls += 1
        if gov_calls == 1 and cur_batch[0] > 1:
            shrunk = [max(1, cur_batch[0] // 2), *cur_batch[1:]]
            plan.governor_history.append(
                {"step_start": step_start, "action": "shrink", "next_batch": shrunk}
            )
            return shrunk
        return None

    monkeypatch.setattr(zarr_io, "_step_rss_governor", _mock_governor)
    out = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 2, "level": 2},
        batch_size=4,
        max_mem="1GiB",
        output_store=tmp_path / "governor_drain.zarr",
        zarr_format=zfmt,
    ).load()
    ref = rg.regrid_dataset(ds)
    np.testing.assert_allclose(
        out["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert gov_calls >= 1
    assert not _active_pipeline_threads()

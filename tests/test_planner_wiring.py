from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import Regridder, plan_stream_regrid, stream_regrid
from fullpos._resource_budget import (
    active_rayon_threads,
    get_active_resource_budget,
    resource_budget,
    scoped_threads,
)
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


def _sample_ds(*, nt: int = 6, nl: int = 4, dtype: np.dtype = np.float32) -> xr.Dataset:
    rng = np.random.default_rng(98)
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    grid_attrs = {
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": 16,
        "GRIB_Nj": 8,
        "GRIB_numberOfPoints": 128,
    }
    return xr.Dataset(
        data_vars={
            "t": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(280.0, 5.0, size=(nt, nl, 8, 16)).astype(dtype),
                {"units": "K", **grid_attrs},
            ),
            "u": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(4.0, 2.0, size=(nt, nl, 8, 16)).astype(dtype),
                {"units": "m s-1", **grid_attrs},
            ),
            "v": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(-1.0, 2.0, size=(nt, nl, 8, 16)).astype(dtype),
                {"units": "m s-1", **grid_attrs},
            ),
            "orog": (
                ("latitude", "longitude"),
                rng.uniform(0.0, 500.0, size=(8, 16)).astype(dtype),
                {"units": "m", **grid_attrs},
            ),
            "global_mean": (
                ("time",),
                np.linspace(280.0, 285.0, nt, dtype=np.float64),
                {"units": "K"},
            ),
        },
        coords={
            "time": np.arange(nt, dtype=np.int64),
            "level": np.arange(nl, dtype=np.float64),
            "latitude": lats,
            "longitude": lons,
        },
        attrs={"Conventions": "CF-1.8", **grid_attrs},
    )


def _mock_mem(
    *, total_gib: int = 16, avail_gib: int = 8, cpus: int = 8
) -> dict[str, Any]:
    return {
        "total_bytes": total_gib * GIB,
        "available_bytes": avail_gib * GIB,
        "process_rss_bytes": 128 * MIB,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": cpus,
        "physical_cpus": max(1, cpus // 2),
        "numa_nodes": 1,
        "probe_source": "mock_issue98",
    }


def test_state_bytes_and_tile_scratch_finalization_headroom() -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    from fullpos import _fullpos_rs as rs

    mem = _mock_mem(total_gib=16, avail_gib=8, cpus=8)
    common = (
        [137, 8],
        1024,
        [1024],
        4,
        1,
        None,
        None,
        None,
        None,
        3 * GIB,
        True,
        True,
        False,
        mem,
        1,
        0,
        137,
        320 * MIB,
    )
    p_zero = rs.plan_streaming_rechunk(*common)
    # 3 GiB / 320 MiB = 9 (budget-sized without hard 4-level low-RAM clamp)
    assert p_zero["vertical_chunk_levels"] == 9

    # state_bytes=1 GiB + finalization_headroom=1 GiB leaves 1 GiB -> 3 * 320 MiB <= 1 GiB
    p_state = rs.plan_streaming_rechunk(
        *common, state_bytes=1 * GIB, tile_scratch_bytes=0
    )
    assert p_state["vertical_chunk_levels"] == 3

    # Adding 128 MiB tile_scratch_bytes forces vertical_chunk_levels down to 2
    p_tile = rs.plan_streaming_rechunk(
        *common, state_bytes=1 * GIB, tile_scratch_bytes=128 * MIB
    )
    assert p_tile["vertical_chunk_levels"] == 2


def test_compute_stream_plan_forwards_state_and_tile_scratch_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    ds = _sample_ds(nt=2, nl=4, dtype=np.float32)
    rg = Regridder("F4", "LL30.0", method="bilinear")
    captured: list[tuple[int, int]] = []

    rs_planner = zarr_io._import_rs_planner()
    orig_plan = rs_planner.plan_streaming_rechunk

    def _spy_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.append(
            (
                int(kwargs.get("state_bytes", -1)),
                int(kwargs.get("tile_scratch_bytes", -1)),
            )
        )
        return orig_plan(*args, **kwargs)

    monkeypatch.setattr(rs_planner, "plan_streaming_rechunk", _spy_plan)
    mem_est = {
        "state_bytes": 64 * MIB,
        "tile_scratch_bytes": 16 * MIB,
        "nlev": 4,
        "per_level_input_bytes": 8 * MIB,
    }
    plan = plan_stream_regrid(
        ds,
        regridder=rg,
        memory_estimate=mem_est,
        max_mem="512MiB",
    )
    assert captured == [(64 * MIB, 16 * MIB)]
    assert plan.extra_private_bytes == 80 * MIB
    assert plan.vertical_chunk_levels is not None


def test_repack_contiguous_tiles_parity_and_two_stage_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")
    from fullpos import _fullpos_rs as rs

    # 1. Edge shapes and multiple POD dtypes parity
    for dt in (np.float32, np.float64, np.int32, np.bool_):
        raw = np.arange(3 * 5 * 7)
        arr = (raw % 2 == 0 if dt is np.bool_ else raw).astype(dt).reshape(3, 5, 7)
        tiles = rs.repack_contiguous_tiles(arr, [2, 2, 4])
        reconstructed = np.empty_like(arr)
        for starts, sub_shape, buf in tiles:
            sl = tuple(slice(s, s + n) for s, n in zip(starts, sub_shape, strict=False))
            reconstructed[sl] = np.frombuffer(buf, dtype=dt).reshape(sub_shape)
        np.testing.assert_array_equal(reconstructed, arr)

    # Non-C-contiguous and object dtypes are rejected cleanly
    with pytest.raises(ValueError, match="C-contiguous"):
        rs.repack_contiguous_tiles(
            np.arange(12, dtype=np.float32).reshape(3, 4).T, [2, 2]
        )
    with pytest.raises(ValueError, match="object"):
        rs.repack_contiguous_tiles(np.array(["a", "b"], dtype=object), [1])

    # 2. Wire into _execute_two_stage_rechunk and verify parity
    ds = _sample_ds(nt=6, nl=2, dtype=np.float32)
    rg = Regridder("F4", "LL30.0", method="bilinear")
    ref = rg.apply_chunked(ds, batch_size=3, vector_pairs=[("u", "v")])

    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2
    dst = tmp_path / "two_stage_repack.zarr"
    ortho_chunks = {"time": 6, "level": 1, "latitude": 2, "longitude": 4}
    plan = plan_stream_regrid(
        ds,
        regridder=rg,
        chunks=ortho_chunks,
        max_mem="8KiB",
        vector_pairs=[("u", "v")],
        output_store=dst,
        zarr_format=zfmt,
    )
    assert plan.strategy == "two_stage_temp_store"

    repack_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    rs_planner = zarr_io._import_rs_planner()
    orig_repack = rs_planner.repack_contiguous_tiles

    def _spy_repack(arr: np.ndarray, tile_shape: list[int]) -> Any:
        repack_calls.append((tuple(arr.shape), tuple(int(x) for x in tile_shape)))
        return orig_repack(arr, tile_shape)

    monkeypatch.setattr(rs_planner, "repack_contiguous_tiles", _spy_repack)
    out = plan.execute()
    assert len(repack_calls) == 0
    for name in ("t", "u", "v", "orog", "global_mean"):
        np.testing.assert_array_equal(out[name].values, ref[name].values)


def test_write_rechunk_block_edge_fallbacks() -> None:
    class _DummyGroup(dict):
        def __setitem__(self, key: str, val: Any) -> None:
            super().__setitem__(key, val)

    class _DummyArr:
        def __init__(self) -> None:
            self.writes: list[tuple[tuple[slice, ...], np.ndarray]] = []

        def __setitem__(self, key: tuple[slice, ...], val: np.ndarray) -> None:
            self.writes.append((key, val.copy()))

    class _RaisingRs:
        @staticmethod
        def repack_contiguous_tiles(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("repack_contiguous_tiles must not be called")

    arr_target = _DummyArr()
    grp = _DummyGroup({"x": arr_target})

    # Object dtype and multi-tile POD blocks both issue one batched whole-box write
    block_obj = np.array([["a", "b"], ["c", "d"]], dtype=object)
    zarr_io._write_rechunk_block(
        _RaisingRs(),
        None,
        block=block_obj,
        box_slices=(slice(0, 2), slice(0, 2)),
        var_chunks=(1, 1),
        var_dims=("y", "x"),
        name_s="x",
        direct_ok=True,
        write_grp=grp,
        dst_info={},
    )
    block_f = np.arange(4, dtype=np.float32).reshape(2, 2)
    zarr_io._write_rechunk_block(
        _RaisingRs(),
        None,
        block=block_f,
        box_slices=(slice(0, 2), slice(0, 2)),
        var_chunks=(1, 1),
        var_dims=("y", "x"),
        name_s="x",
        direct_ok=True,
        write_grp=grp,
        dst_info={},
    )
    assert len(arr_target.writes) == 2
    assert arr_target.writes[0][0] == (slice(0, 2), slice(0, 2))
    assert arr_target.writes[1][0] == (slice(0, 2), slice(0, 2))
    np.testing.assert_array_equal(arr_target.writes[1][1], block_f)


def test_write_rechunk_block_single_batched_slice_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SpyArr:
        def __init__(self) -> None:
            self.writes: list[tuple[tuple[slice, ...], np.ndarray]] = []

        def __setitem__(self, key: tuple[slice, ...], val: np.ndarray) -> None:
            self.writes.append((key, np.array(val, copy=True)))

    class _ForbiddenRs:
        @staticmethod
        def repack_contiguous_tiles(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("repack_contiguous_tiles must not be called")

    def _forbidden_ascontiguousarray(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("np.ascontiguousarray must not be called")

    monkeypatch.setattr(np, "ascontiguousarray", _forbidden_ascontiguousarray)

    # Multi-tile box (4x6 spanning 6 chunks of size 2x2) -> exactly one __setitem__ call
    box_slices = (slice(2, 6), slice(4, 10))
    block_c = np.arange(24, dtype=np.float32).reshape(4, 6)
    spy_c = _SpyArr()
    zarr_io._write_rechunk_block(
        _ForbiddenRs(),
        xr,
        block=block_c,
        box_slices=box_slices,
        var_chunks=(2, 2),
        var_dims=("y", "x"),
        name_s="t",
        direct_ok=True,
        write_grp={"t": spy_c},
        dst_info={},
    )
    assert len(spy_c.writes) == 1
    assert spy_c.writes[0][0] == box_slices
    np.testing.assert_array_equal(spy_c.writes[0][1], block_c)

    # Non-contiguous view also writes in one batched call without np.ascontiguousarray
    block_nc = np.arange(24, dtype=np.float64).reshape(6, 4).T
    assert not block_nc.flags.c_contiguous
    spy_nc = _SpyArr()
    zarr_io._write_rechunk_block(
        _ForbiddenRs(),
        xr,
        block=block_nc,
        box_slices=box_slices,
        var_chunks=(2, 2),
        var_dims=("y", "x"),
        name_s="t",
        direct_ok=True,
        write_grp={"t": spy_nc},
        dst_info={},
    )
    assert len(spy_nc.writes) == 1
    assert spy_nc.writes[0][0] == box_slices
    np.testing.assert_array_equal(spy_nc.writes[0][1], block_nc)

    # direct_ok=False preserves the _zarr_write_payload region write path
    payload_calls: list[tuple[xr.Dataset, Any, Any]] = []

    def _spy_write_payload(
        payload: xr.Dataset, dst_info: Any, *, region: Any = None
    ) -> None:
        payload_calls.append((payload, dst_info, region))

    monkeypatch.setattr(zarr_io, "_zarr_write_payload", _spy_write_payload)
    dst_info = {"store": str(tmp_path / "dummy.zarr")}
    zarr_io._write_rechunk_block(
        _ForbiddenRs(),
        xr,
        block=block_c,
        box_slices=box_slices,
        var_chunks=(2, 2),
        var_dims=("y", "x"),
        name_s="t",
        direct_ok=False,
        write_grp=None,
        dst_info=dst_info,
    )
    assert len(payload_calls) == 1
    ds_written, got_dst_info, got_region = payload_calls[0]
    assert got_dst_info is dst_info
    assert got_region == {"y": slice(2, 6), "x": slice(4, 10)}
    np.testing.assert_array_equal(ds_written["t"].values, block_c)

    # End-to-end parity against a real Zarr store with non-contiguous multi-tile block
    zarr = pytest.importorskip("zarr")
    zarr_major = zarr_io._zarr_major_version(zarr)
    open_kw: dict[str, Any] = {"zarr_format": 3} if zarr_major >= 3 else {}
    grp = zarr.open_group(str(tmp_path / "batched.zarr"), mode="w", **open_kw)
    if zarr_major >= 3:
        z_arr = grp.create_array("t", shape=(8, 12), chunks=(2, 2), dtype=np.float64)
    else:
        z_arr = grp.create_dataset("t", shape=(8, 12), chunks=(2, 2), dtype=np.float64)
    monkeypatch.undo()
    zarr_io._write_rechunk_block(
        _ForbiddenRs(),
        xr,
        block=block_nc,
        box_slices=box_slices,
        var_chunks=(2, 2),
        var_dims=("y", "x"),
        name_s="t",
        direct_ok=True,
        write_grp=grp,
        dst_info={},
    )
    np.testing.assert_array_equal(np.asarray(z_arr[box_slices]), block_nc)


def test_vertical_fn_receives_resource_budget_and_scoped_threads_across_all_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    zarr = pytest.importorskip("zarr")

    ds = _sample_ds(nt=4, nl=6, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    hpc_mem = _mock_mem(total_gib=128, avail_gib=64, cpus=8)
    monkeypatch.setattr(zarr_io, "_probe_live_memory", lambda: dict(hpc_mem))
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)

    # Single-process execution restores full single_process_rayon_threads=8 when uncapped,
    # even when num_workers=2 > 1 (where rayon_threads_per_worker=4 for multi-process pools).
    base_threads = active_rayon_threads()
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    def _run_case(output_store: Any, chunks: Any, max_mem: str) -> None:
        observed: list[tuple[int | None, int | None, int]] = []

        def _vfn(chunk: xr.DataArray) -> xr.DataArray:
            b = get_active_resource_budget()
            observed.append(
                (
                    None if b is None else b.vertical_chunk_levels,
                    None if b is None else b.threads_per_worker,
                    active_rayon_threads(),
                )
            )
            return chunk

        plan = plan_stream_regrid(
            ds,
            regridder=rg,
            chunks=chunks,
            max_mem=max_mem,
            num_workers=2,
            total_levels=6,
            per_level_bytes=64 * MIB,
            vertical_fn=_vfn,
            output_store=output_store,
            zarr_format=zfmt,
        )
        assert plan.num_workers == 2
        assert plan.rayon_threads_per_worker == 4
        assert plan.single_process_rayon_threads == 8
        assert plan.vertical_chunk_levels is not None

        stream_regrid(
            ds,
            regridder=rg,
            chunks=chunks,
            max_mem=max_mem,
            num_workers=2,
            total_levels=6,
            per_level_bytes=64 * MIB,
            vertical_fn=_vfn,
            output_store=output_store,
            zarr_format=zfmt,
        )
        assert observed
        for v_lvl, t_per_w, live_threads in observed:
            assert v_lvl == plan.vertical_chunk_levels
            assert t_per_w == 8
            assert live_threads == 8
        assert get_active_resource_budget() is None
        assert active_rayon_threads() == base_threads

    # 1. In-memory path
    _run_case(None, None, "4GiB")
    # 2. Direct / Zarr v3 sharded path
    _run_case(tmp_path / "direct_vfn.zarr", None, "4GiB")
    # 3. Two-stage temp store path
    _run_case(
        tmp_path / "two_stage_vfn.zarr",
        {"time": 4, "level": 2, "latitude": 2, "longitude": 4},
        "12KiB",
    )

    # Explicit num_threads, outer scoped_threads, and RAYON_NUM_THREADS caps are honored.
    cap_observed: list[int] = []

    def _cap_vfn(chunk: xr.DataArray) -> xr.DataArray:
        cap_observed.append(active_rayon_threads())
        return chunk

    stream_regrid(
        ds,
        regridder=rg,
        max_mem="4GiB",
        num_workers=2,
        num_threads=3,
        vertical_fn=_cap_vfn,
        output_store=tmp_path / "cap_explicit.zarr",
        zarr_format=zfmt,
    )
    assert cap_observed and all(t == 3 for t in cap_observed)

    cap_observed.clear()
    with scoped_threads(2):
        stream_regrid(
            ds,
            regridder=rg,
            max_mem="4GiB",
            num_workers=2,
            vertical_fn=_cap_vfn,
            output_store=tmp_path / "cap_scoped.zarr",
            zarr_format=zfmt,
        )
    assert cap_observed and all(t == 2 for t in cap_observed)

    cap_observed.clear()
    monkeypatch.setenv("RAYON_NUM_THREADS", "4")
    stream_regrid(
        ds,
        regridder=rg,
        max_mem="4GiB",
        num_workers=2,
        vertical_fn=_cap_vfn,
        output_store=tmp_path / "cap_env.zarr",
        zarr_format=zfmt,
    )
    assert cap_observed and all(t == 4 for t in cap_observed)
    assert active_rayon_threads() == base_threads


def test_shared_mmap_bytes_counts_rust_cache_rss_without_fpw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    ds = _sample_ds(nt=2, nl=2, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    assert getattr(rg, "_fpw", None) is None

    # Mocked cache RSS check (records rust_cache_bytes without double-subtracting shared_mmap_bytes)
    monkeypatch.setattr(zarr_io, "_probe_rust_cache_bytes", lambda: 192 * MIB)
    plan_mock = plan_stream_regrid(ds, regridder=rg, max_mem="1GiB")
    assert plan_mock.rust_cache_bytes == 192 * MIB
    assert plan_mock.shared_mmap_bytes == 0
    assert plan_mock.budget_bytes >= 512 * MIB
    # Explicit shared_mmap_bytes=0 overrides default probe
    plan_zero = plan_stream_regrid(
        ds, regridder=rg, max_mem="1GiB", shared_mmap_bytes=0
    )
    assert plan_zero.shared_mmap_bytes == 0

    # Live native cached_memory_bytes() check when compiled
    monkeypatch.undo()
    rs_planner = zarr_io._import_rs_planner()
    cached_fn = getattr(rs_planner, "cached_memory_bytes", None)
    assert cached_fn is not None, "cached_memory_bytes missing from _fullpos_rs"
    # Warm horizontal cache with regrid_values
    _ = rg.regrid_values(ds["t"].values)
    live_cache = cached_fn()
    assert live_cache["total_bytes"] > 0
    assert (
        live_cache["total_bytes"]
        == live_cache["spectral_bytes"] + live_cache["horizontal_bytes"]
    )
    plan_live = plan_stream_regrid(ds, regridder=rg, max_mem="1GiB")
    assert plan_live.rust_cache_bytes >= live_cache["total_bytes"]
    assert plan_live.shared_mmap_bytes == 0


def test_stream_in_memory_rss_governor_runs_without_vertical_fn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    ds = _sample_ds(nt=6, nl=2, dtype=np.float32)
    rg = Regridder("F4", "LL30.0", method="bilinear")
    ref = rg.apply_chunked(ds, batch_size=2, vector_pairs=[("u", "v")])

    # Simulate initial plan choosing step=2, then RSS spike after batch 1 forcing shrink -> 1
    probe_seq = iter(
        [
            {
                **_mock_mem(total_gib=16, avail_gib=4, cpus=4),
                "process_rss_bytes": 100 * MIB,
            },
            {
                **_mock_mem(total_gib=16, avail_gib=1, cpus=4),
                "process_rss_bytes": 900 * MIB,
            },
            {
                **_mock_mem(total_gib=16, avail_gib=1, cpus=4),
                "process_rss_bytes": 950 * MIB,
            },
            {
                **_mock_mem(total_gib=16, avail_gib=1, cpus=4),
                "process_rss_bytes": 950 * MIB,
            },
            {
                **_mock_mem(total_gib=16, avail_gib=1, cpus=4),
                "process_rss_bytes": 950 * MIB,
            },
        ]
    )
    fallback_mem = {
        **_mock_mem(total_gib=16, avail_gib=1, cpus=4),
        "process_rss_bytes": 950 * MIB,
    }
    monkeypatch.setattr(
        zarr_io, "_probe_live_memory", lambda: next(probe_seq, dict(fallback_mem))
    )

    rs_planner = zarr_io._import_rs_planner()
    orig_adj = rs_planner.adjust_batch_window
    adj_calls: list[dict[str, Any]] = []

    def _spy_adj(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_adj(*args, **kwargs)
        adj_calls.append(dict(res))
        return res

    monkeypatch.setattr(rs_planner, "adjust_batch_window", _spy_adj)

    # Pre-plan with step=2 via tight max_mem / plan override, then execute _stream_in_memory directly
    # so we verify the governor path inside _stream_in_memory with vertical_fn=None
    plan, _, _, explicit_batch_size, _ = zarr_io._compute_stream_plan(
        ds,
        ds,
        rg,
        scalar_vars=["t", "orog"],
        vector_pairs=[("u", "v")],
        horiz_specs={
            "t": (("latitude", "longitude"), ["time", "level"]),
            "u": (("latitude", "longitude"), ["time", "level"]),
            "v": (("latitude", "longitude"), ["time", "level"]),
            "orog": (("latitude", "longitude"), []),
        },
        candidate_vars=["t", "u", "v", "orog", "global_mean"],
        chunks=None,
        batch_size="auto",
        max_mem="64MiB",
        vertical_fn=None,
        zarr_format=None,
        zarr_v3_sharding_available=False,
    )
    assert explicit_batch_size is None
    plan.batch_sizes["time"] = 2

    out = zarr_io._stream_in_memory(
        ds,
        rg,
        was_dataarray=False,
        opened_from_store=False,
        variables=None,
        skip_non_horizontal=True,
        scalar_vars=["t", "orog"],
        vector_pairs=[("u", "v")],
        non_horiz_vars=["global_mean"],
        horiz_specs={
            "t": (("latitude", "longitude"), ["time", "level"]),
            "u": (("latitude", "longitude"), ["time", "level"]),
            "v": (("latitude", "longitude"), ["time", "level"]),
            "orog": (("latitude", "longitude"), []),
        },
        chunks=None,
        batch_size=None,
        vertical_fn=None,
        keep_attrs=True,
        rotate_from_grid=False,
        rotate_to_grid=False,
        src_mask=None,
        chunk_size="auto",
        plan=plan,
        explicit_batch_size=None,
    )
    assert len(adj_calls) >= 1
    assert any(c["action"] == "shrink" for c in adj_calls)
    assert any(h["action"] == "shrink" for h in plan.governor_history)
    for name in ("t", "u", "v", "orog", "global_mean"):
        np.testing.assert_array_equal(out[name].values, ref[name].values)


def test_cached_memory_bytes_and_byte_budget_lru_eviction() -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")
    from fullpos import _fullpos_rs as rs
    from fullpos._runtime_config import cached_memory_bytes, clear_caches

    assert hasattr(rs, "cached_memory_bytes"), (
        "cached_memory_bytes missing from _fullpos_rs"
    )
    assert hasattr(fp, "runtime_config") and hasattr(fp, "get_runtime_config")

    clear_caches()
    empty_stats = rs.cached_memory_bytes()
    assert empty_stats == {"spectral_bytes": 0, "horizontal_bytes": 0, "total_bytes": 0}
    assert cached_memory_bytes() == empty_stats

    try:
        # Verify runtime_config exposes byte-budget cache knobs and cached_memory_bytes bounds RSS
        with fp.runtime_config(
            spectral_cache_max_bytes=1024,
            horizontal_cache_max_bytes=1024,
        ):
            cfg = fp.get_runtime_config()
            assert cfg.spectral_cache_max_bytes == 1024
            assert cfg.horizontal_cache_max_bytes == 1024

            # Measure horizontal plan sizes; 1 KiB cap must evict older entries leaving only latest
            seen_horiz: list[int] = []
            for n_src, n_tgt in ((16, 20), (20, 24), (24, 32), (32, 40)):
                rg = Regridder(f"F{n_src}", f"F{n_tgt}", method="bilinear")
                _ = rg.regrid_values(
                    np.zeros((1, n_src * 2, n_src * 4), dtype=np.float64)
                )
                stats = rs.cached_memory_bytes()
                assert set(stats.keys()) >= {
                    "spectral_bytes",
                    "horizontal_bytes",
                    "total_bytes",
                }
                assert (
                    stats["total_bytes"]
                    == stats["spectral_bytes"] + stats["horizontal_bytes"]
                )
                seen_horiz.append(stats["horizontal_bytes"])

            clear_caches()
            rg_last = Regridder("F32", "F40", method="bilinear")
            _ = rg_last.regrid_values(np.zeros((1, 64, 128), dtype=np.float64))
            last_only_horiz = rs.cached_memory_bytes()["horizontal_bytes"]
            assert seen_horiz[-1] > 1024
            assert sum(seen_horiz) > last_only_horiz
            assert seen_horiz[-1] == last_only_horiz

            clear_caches()
            seen_spec: list[int] = []
            for n_lat in (16, 24, 32, 48):
                ntrunc = n_lat - 1
                nspec2 = (ntrunc + 1) * (ntrunc + 2)
                coeffs = np.zeros((1, nspec2), dtype=np.float64)
                _ = fp.spectral_synthesis(coeffs, grid=f"F{n_lat}", ntrunc=ntrunc)
                seen_spec.append(rs.cached_memory_bytes()["spectral_bytes"])

            clear_caches()
            ntrunc_last = 47
            nspec2_last = (ntrunc_last + 1) * (ntrunc_last + 2)
            _ = fp.spectral_synthesis(
                np.zeros((1, nspec2_last), dtype=np.float64),
                grid="F48",
                ntrunc=ntrunc_last,
            )
            last_only_spec = rs.cached_memory_bytes()["spectral_bytes"]
            assert seen_spec[-1] > 1024
            assert sum(seen_spec) > last_only_spec
            assert seen_spec[-1] == last_only_spec

        # Outside context manager, byte budgets revert
        restored = fp.get_runtime_config()
        assert restored.spectral_cache_max_bytes > 1024
        assert restored.horizontal_cache_max_bytes > 1024
    finally:
        clear_caches()


def test_resource_budget_restores_on_vertical_fn_exception() -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    ds = _sample_ds(nt=2, nl=2, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    base_threads = active_rayon_threads()

    def _boom(_chunk: xr.DataArray) -> xr.DataArray:
        raise RuntimeError("boom")

    with resource_budget(max_mem="256MiB", threads_per_worker=2):
        assert active_rayon_threads() == 2
        with pytest.raises(RuntimeError, match="boom"):
            stream_regrid(ds, regridder=rg, vertical_fn=_boom)
        assert active_rayon_threads() == 2

    assert get_active_resource_budget() is None
    assert active_rayon_threads() == base_threads


def test_explicit_prefetch_and_extra_private_override_active_resource_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    fp.register_xarray_accessor()
    ds = _sample_ds(nt=4, nl=2, dtype=np.float64)[["t"]]
    da = ds["t"]
    rg = Regridder("F4", "LL30.0", method="bilinear")

    # Without an active budget, omitting parameters falls back to (1, 0).
    p_default = plan_stream_regrid(ds, regridder=rg, max_mem="1GiB")
    assert p_default.prefetch_buffers == 1
    assert p_default.extra_private_bytes == 0

    observed_plans: list[Any] = []
    orig_compute_plan = zarr_io._compute_stream_plan

    def _spy_compute_plan(*args: Any, **kwargs: Any) -> Any:
        res = orig_compute_plan(*args, **kwargs)
        observed_plans.append(res[0])
        return res

    with resource_budget(prefetch_buffers=3, extra_private_bytes=4096):
        # 1. Omitted parameters inherit from active resource_budget.
        for candidate in (
            plan_stream_regrid(ds, regridder=rg, max_mem="1GiB"),
            ds.fp.plan_stream_regrid(regridder=rg, max_mem="1GiB"),
            da.fp.plan_stream_regrid(regridder=rg, max_mem="1GiB"),
        ):
            assert candidate.prefetch_buffers == 3
            assert candidate.extra_private_bytes == 4096

        # 2. Explicit prefetch_buffers=1 and extra_private_bytes=0 override active budget.
        for overridden in (
            plan_stream_regrid(
                ds,
                regridder=rg,
                max_mem="1GiB",
                prefetch_buffers=1,
                extra_private_bytes=0,
            ),
            ds.fp.plan_stream_regrid(
                regridder=rg,
                max_mem="1GiB",
                prefetch_buffers=1,
                extra_private_bytes=0,
            ),
            da.fp.plan_stream_regrid(
                regridder=rg,
                max_mem="1GiB",
                prefetch_buffers=1,
                extra_private_bytes=0,
            ),
        ):
            assert overridden.prefetch_buffers == 1
            assert overridden.extra_private_bytes == 0

        # 3. Verify stream_regrid, regrid_zarr, and .fp execution paths forward overrides.
        monkeypatch.setattr(zarr_io, "_compute_stream_plan", _spy_compute_plan)
        zarr = pytest.importorskip("zarr")
        zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2
        ref = rg.regrid_dataset(ds)

        out_stream = stream_regrid(
            ds,
            regridder=rg,
            max_mem="1GiB",
            prefetch_buffers=1,
            extra_private_bytes=0,
        )
        np.testing.assert_allclose(
            out_stream["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12
        )

        out_da_stream = da.fp.stream_regrid(
            regridder=rg,
            max_mem="1GiB",
            prefetch_buffers=1,
            extra_private_bytes=0,
        )
        np.testing.assert_allclose(
            out_da_stream.values, ref["t"].values, rtol=1e-11, atol=1e-12
        )

        out_zarr = fp.regrid_zarr(
            ds,
            tmp_path / "override_fn.zarr",
            regridder=rg,
            max_mem="1GiB",
            zarr_format=zfmt,
            prefetch_buffers=1,
            extra_private_bytes=0,
        ).load()
        np.testing.assert_allclose(
            out_zarr["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12
        )

        out_ds_zarr = ds.fp.regrid_zarr(
            tmp_path / "override_ds.zarr",
            regridder=rg,
            max_mem="1GiB",
            zarr_format=zfmt,
            prefetch_buffers=1,
            extra_private_bytes=0,
        ).load()
        np.testing.assert_allclose(
            out_ds_zarr["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12
        )

        out_da_zarr = da.fp.regrid_zarr(
            tmp_path / "override_da.zarr",
            regridder=rg,
            max_mem="1GiB",
            zarr_format=zfmt,
            prefetch_buffers=1,
            extra_private_bytes=0,
        ).load()
        np.testing.assert_allclose(
            out_da_zarr["t"].values, ref["t"].values, rtol=1e-11, atol=1e-12
        )

        assert len(observed_plans) == 5
        for p_obs in observed_plans:
            assert p_obs.prefetch_buffers == 1
            assert p_obs.extra_private_bytes == 0


@pytest.mark.parametrize("bad_bool", [True, False])
def test_planner_entry_points_reject_boolean_byte_and_prefetch_args(
    tmp_path: Path,
    bad_bool: bool,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    from fullpos._vertical.streaming import (
        AdaptiveVerticalChunker,
        StreamingBudgetAccumulator,
        plan_vertical_chunk_levels,
    )

    fp.register_xarray_accessor()
    ds = _sample_ds(nt=2, nl=2, dtype=np.float64)[["t"]]
    da = ds["t"]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    zarr = pytest.importorskip("zarr")
    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    acc = StreamingBudgetAccumulator.hybrid(
        np.array([0.0, 50000.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.5, 1.0], dtype=np.float64),
        np.full((4,), 101325.0, dtype=np.float64),
    )
    contexts: list[Any] = [
        None,
        resource_budget(prefetch_buffers=3, extra_private_bytes=4096),
    ]
    for ctx in contexts:
        cm = ctx if ctx is not None else contextlib.nullcontext()
        with cm:
            for kw in (
                {"prefetch_buffers": bad_bool},
                {"extra_private_bytes": bad_bool},
            ):
                with pytest.raises(ValueError):
                    plan_stream_regrid(ds, regridder=rg, max_mem="1GiB", **kw)
                with pytest.raises(ValueError):
                    ds.fp.plan_stream_regrid(regridder=rg, max_mem="1GiB", **kw)
                with pytest.raises(ValueError):
                    da.fp.plan_stream_regrid(regridder=rg, max_mem="1GiB", **kw)
                with pytest.raises(ValueError):
                    stream_regrid(ds, regridder=rg, max_mem="1GiB", **kw)
                with pytest.raises(ValueError):
                    ds.fp.stream_regrid(regridder=rg, max_mem="1GiB", **kw)
                with pytest.raises(ValueError):
                    da.fp.stream_regrid(regridder=rg, max_mem="1GiB", **kw)
                with pytest.raises(ValueError):
                    fp.regrid_zarr(
                        ds,
                        tmp_path / "bad_fn.zarr",
                        regridder=rg,
                        max_mem="1GiB",
                        zarr_format=zfmt,
                        overwrite=True,
                        **kw,
                    )
                with pytest.raises(ValueError):
                    ds.fp.regrid_zarr(
                        tmp_path / "bad_ds.zarr",
                        regridder=rg,
                        max_mem="1GiB",
                        zarr_format=zfmt,
                        overwrite=True,
                        **kw,
                    )
                with pytest.raises(ValueError):
                    da.fp.regrid_zarr(
                        tmp_path / "bad_da.zarr",
                        regridder=rg,
                        max_mem="1GiB",
                        zarr_format=zfmt,
                        overwrite=True,
                        **kw,
                    )

            for kw in (
                {"per_worker_base_bytes": bad_bool},
                {"extra_private_bytes": bad_bool},
                {"shared_mmap_bytes": bad_bool},
                {"per_task_bytes": bad_bool},
                {"prefetch_buffers": bad_bool},
            ):
                with pytest.raises(ValueError):
                    fp.plan_worker_pool(**kw)
                with pytest.raises(ValueError):
                    ds.fp.plan_worker_pool(**kw)

            for kw in (
                {"extra_private_bytes": bad_bool},
                {"shared_mmap_bytes": bad_bool},
                {"prefetch_buffers": bad_bool},
            ):
                with pytest.raises(ValueError):
                    AdaptiveVerticalChunker.from_accumulator(acc, **kw)
                with pytest.raises(ValueError):
                    plan_vertical_chunk_levels(acc, **kw)
            with pytest.raises(ValueError):
                plan_vertical_chunk_levels(acc, per_worker_base_bytes=bad_bool)

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    CooperativeHostLease,
    Regridder,
    StreamRegridPlan,
    WorkerPoolPlan,
    load_weights,
    plan_stream_regrid,
    plan_worker_pool,
    probe_system_memory,
    read_cooperative_ledger,
    regrid_zarr,
    resource_budget,
    stream_regrid,
)
from fullpos.grids import gaussian_latitudes, regular_longitudes


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _sample_dataset(
    nt: int = 8, nl: int = 3, dtype: np.dtype = np.float32
) -> xr.Dataset:
    rng = np.random.default_rng(2026)
    return xr.Dataset(
        {
            "t": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(280.0, 8.0, size=(nt, nl, 8, 16)).astype(dtype),
                {"units": "K"},
            ),
            "u": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(4.0, 2.0, size=(nt, nl, 8, 16)).astype(dtype),
                {"units": "m s-1"},
            ),
            "v": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(-1.5, 2.0, size=(nt, nl, 8, 16)).astype(dtype),
                {"units": "m s-1"},
            ),
            "orog": (
                ("latitude", "longitude"),
                rng.uniform(0.0, 1200.0, size=(8, 16)).astype(dtype),
                {"units": "m"},
            ),
        },
        coords={
            "time": np.arange(nt, dtype=np.int64),
            "level": np.linspace(1000.0, 200.0, nl, dtype=np.float64),
            "latitude": gaussian_latitudes(8),
            "longitude": regular_longitudes(16),
        },
    )


def test_pep562_lazy_exports_keep_heavy_modules_unloaded() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "scipy", "dask", "zarr", "icechunk", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports on import fullpos: {blocked}"

for sym in ("plan_stream_regrid", "StreamRegridPlan", "plan_worker_pool", "WorkerPoolPlan", "probe_system_memory", "regrid_zarr", "stream_regrid"):
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
    assert sym in fullpos.interpolation.__all__
    assert getattr(fullpos, sym) is getattr(fullpos.api, sym)
    assert getattr(fullpos, sym) is getattr(fullpos.interpolation, sym)

blocked_after = sorted(
    {"xarray", "pandas", "scipy", "dask", "zarr", "icechunk", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_after, f"unexpected eager imports after resolving planner symbols: {blocked_after}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_live_probe_system_memory_is_cross_platform_and_sane() -> None:
    info = probe_system_memory()
    assert info["total_bytes"] > 0
    assert info["available_bytes"] > 0
    assert info["total_bytes"] >= info["available_bytes"]
    assert info["process_rss_bytes"] > 0
    assert info["logical_cpus"] >= 1
    if (
        sys.platform.startswith("linux")
        or sys.platform == "darwin"
        or sys.platform.startswith("win")
    ):
        assert info["probe_source"] != "fallback_conservative"


def test_rust_u128_planner_multistage_and_tile_repack_from_python() -> None:
    import fullpos._fullpos_rs as rs

    # Overflow-safe u128 consolidation on huge virtual shape
    huge_shape = [10_000_000_000, 100_000, 180, 360]
    consolidated = rs.consolidate_chunks(
        huge_shape, [4, 2, 180, 360], 4, 256 * 1024 * 1024
    )
    assert consolidated[2:] == [180, 360]
    assert consolidated[0] % 4 == 0
    assert consolidated[1] % 2 == 0
    assert consolidated[0] * consolidated[1] * 180 * 360 * 4 <= 256 * 1024 * 1024

    # Orthogonal transpose picks 2-stage minimal-I/O plan under tight budget
    ms = rs.multistage_rechunking_plan(
        [256, 8, 128, 256],
        [1, 1, 128, 256],
        [256, 8, 1, 1],
        4,
        4 * 1024 * 1024,
    )
    assert len(ms["stages"]) == 2
    assert ms["peak_working_set_bytes"] <= 4 * 1024 * 1024
    assert ms["stages"][1]["write_chunks"] == [256, 8, 1, 1]

    # Parallel GIL-released tile repacking parity
    arr = np.arange(2 * 5 * 7, dtype=np.float32).reshape(2, 5, 7)
    tiles = rs.repack_contiguous_tiles(arr, [1, 2, 4])
    reconstructed = np.empty_like(arr)
    for starts, sub_shape, raw in tiles:
        sl = tuple(slice(s, s + n) for s, n in zip(starts, sub_shape, strict=False))
        reconstructed[sl] = np.frombuffer(raw, dtype=np.float32).reshape(sub_shape)
    np.testing.assert_array_equal(reconstructed, arr)


def test_plan_stream_regrid_inspectable_fields_repr_and_execute(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation.zarr_io import _zarr_major_version

    zfmt = 3 if _zarr_major_version(zarr) >= 3 else 2
    ds = _sample_dataset(nt=6, nl=2, dtype=np.float32)
    rg = Regridder("F4", "LL30.0", method="bilinear")

    dst = tmp_path / "planned_direct.zarr"
    plan = plan_stream_regrid(
        ds,
        regridder=rg,
        vector_pairs=[("u", "v")],
        output_store=dst,
        zarr_format=zfmt,
    )
    assert isinstance(plan, StreamRegridPlan)
    assert plan.strategy == "direct_single_pass"
    assert plan.probe_source
    assert plan.available_bytes > 0
    assert plan.budget_bytes > 0
    assert plan.shard_chunks is None
    assert plan.temp_stages == []
    assert plan.estimated_working_set_bytes > 0
    assert plan.total_io_ops > 0
    assert "time" in plan.batch_sizes
    assert "latitude" in plan.write_chunks
    assert "StreamRegridPlan" in repr(plan)
    html_repr = plan._repr_html_()
    assert "FullPos StreamRegridPlan" in html_repr
    assert "direct_single_pass" in html_repr
    assert not dst.exists()  # dry-run plan does not create output_store

    out = plan.execute()
    ref = rg.apply_chunked(ds, batch_size=2, vector_pairs=[("u", "v")])
    for name in ("t", "u", "v", "orog"):
        np.testing.assert_array_equal(out[name].values, ref[name].values)


def test_zarr_v3_sharded_and_two_stage_orthogonal_bit_exact_parity(
    tmp_path: Path,
) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation.zarr_io import _zarr_major_version

    zarr_major = _zarr_major_version(zarr)
    ds = _sample_dataset(nt=8, nl=2, dtype=np.float32)
    rg = Regridder("F4", "LL30.0", method="conservative")
    ref = rg.apply_chunked(ds, batch_size=4, vector_pairs=[("u", "v")])

    # Target orthogonal timeseries chunks: full time=8, small spatial (2, 4)
    ortho_chunks = {"time": 8, "level": 1, "latitude": 2, "longitude": 4}

    if zarr_major >= 3:
        # Mode 2: budget allows (8, 1, 6, 12) in single pass -> Zarr v3 native ShardingCodec (0 temp disk)
        dst_sharded = tmp_path / "ortho_sharded_v3.zarr"
        plan_shard = plan_stream_regrid(
            ds,
            regridder=rg,
            chunks=ortho_chunks,
            max_mem="16MiB",
            vector_pairs=[("u", "v")],
            output_store=dst_sharded,
            zarr_format=3,
        )
        assert plan_shard.strategy == "zarr_v3_sharded"
        assert plan_shard.temp_stages == []
        assert plan_shard.shard_chunks is not None

        out_shard = plan_shard.execute()
        grp = zarr.open_group(dst_sharded, mode="r")
        assert grp["t"].chunks == (8, 1, 2, 4)
        assert grp["t"].shards is not None
        assert grp["t"].shards[0] == 8
        assert grp["t"].shards[2] >= 6
        assert grp["t"].shards[3] >= 12
        for name in ("t", "u", "v", "orog"):
            np.testing.assert_array_equal(out_shard[name].values, ref[name].values)

    # Mode 3: tight budget forces automatic two-stage temp_store spill + cleanup
    # 1 plane working set: ~(128 + 2*72)*4*3 vars = 3264 B; 8 planes exceed 8192 B budget
    dst_spill = tmp_path / "ortho_two_stage.zarr"
    zfmt = 3 if zarr_major >= 3 else 2
    plan_spill = plan_stream_regrid(
        ds,
        regridder=rg,
        chunks=ortho_chunks,
        max_mem="8KiB",
        vector_pairs=[("u", "v")],
        output_store=dst_spill,
        zarr_format=zfmt,
    )
    assert plan_spill.strategy == "two_stage_temp_store"
    assert len(plan_spill.temp_stages) >= 2

    out_spill = plan_spill.execute()
    grp_spill = zarr.open_group(dst_spill, mode="r")
    assert grp_spill["t"].chunks == (8, 1, 2, 4)
    for name in ("t", "u", "v", "orog"):
        np.testing.assert_array_equal(out_spill[name].values, ref[name].values)
    # Verify auto-created temp store directory was cleaned up
    leftover = [p for p in tmp_path.iterdir() if p.name.startswith(".fullpos_tmp_")]
    assert not leftover

    # Explicit Zarr v2 / zarr<3 fallback parity when horizontal chunks are split
    dst_v2 = tmp_path / "ortho_v2.zarr"
    out_v2 = stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 8, "level": 1, "latitude": 2, "longitude": 4},
        max_mem="8KiB",
        vector_pairs=[("u", "v")],
        output_store=dst_v2,
        zarr_format=2,
    )
    assert zarr.open_group(dst_v2, mode="r")["t"].chunks == (8, 1, 2, 4)
    for name in ("t", "u", "v", "orog"):
        np.testing.assert_array_equal(out_v2[name].values, ref[name].values)


def test_closed_loop_rss_governor_contracts_on_pressure_and_preserves_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("zarr")
    import fullpos._fullpos_rs as rs
    from fullpos.interpolation import zarr_io

    # Direct Rust governor unit assertion with chunk alignment
    adj = rs.adjust_batch_window(
        [8, 2],
        [2, 2],
        [24, 2],
        100 * 1024 * 1024,
        118 * 1024 * 1024,
        64 * 1024 * 1024,
        16 * 1024 * 1024,
        4 * 1024 * 1024,
        True,
    )
    assert adj["action"] == "shrink"
    assert adj["next_batch"][0] == 4
    assert adj["next_batch"][0] % 2 == 0

    # End-to-end closed-loop contraction triggered by simulated vertical_fn RSS spike
    ds = _sample_dataset(nt=12, nl=2, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    dst = tmp_path / "governor_shrink.zarr"

    probe_state = {"calls": 0, "rss": 128 * 1024 * 1024}
    observed_steps: list[int] = []

    def _fake_probe():
        probe_state["calls"] += 1
        return {
            "total_bytes": 4 * 1024**3,
            "available_bytes": 4 * 1024 if probe_state["calls"] >= 2 else 1024**3,
            "process_rss_bytes": probe_state["rss"],
            "cgroup_limit_bytes": None,
            "cgroup_usage_bytes": None,
            "scheduler_limit_bytes": None,
            "logical_cpus": 4,
            "probe_source": "mock_pressure",
        }

    def _heavy_vertical_fn(chunk_ds: xr.Dataset) -> xr.Dataset:
        observed_steps.append(int(chunk_ds.sizes["time"]))
        # Simulate unexpected vertical_fn RSS spike after first batch
        probe_state["rss"] += 12 * 1024
        return chunk_ds

    monkeypatch.setattr(zarr_io, "_probe_live_memory", _fake_probe)
    out = stream_regrid(
        ds,
        regridder=rg,
        max_mem="12KiB",
        vertical_fn=_heavy_vertical_fn,
        output_store=dst,
    )
    ref = rg.regrid_data_array(ds["t"])
    np.testing.assert_array_equal(out["t"].values, ref.values)
    # Must have shrunk batch size dynamically after the initial batch
    assert len(observed_steps) >= 2
    assert observed_steps[-1] < observed_steps[0] or min(observed_steps) < max(
        observed_steps
    )


def test_backward_compat_explicit_batch_size_and_max_mem_validation(
    tmp_path: Path,
) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation.zarr_io import _zarr_major_version

    zfmt = 3 if _zarr_major_version(zarr) >= 3 else 2
    ds = _sample_dataset(nt=6, nl=2, dtype=np.float32)
    rg = Regridder("F4", "LL30.0", method="bilinear")

    dst = tmp_path / "compat_explicit.zarr"
    out = regrid_zarr(
        ds,
        dst,
        regridder=rg,
        batch_size=2,
        vector_pairs=[("u", "v")],
        zarr_format=zfmt,
    )
    grp = zarr.open_group(dst, mode="r")
    assert grp["t"].chunks == (1, 2, 6, 12) or grp["t"].chunks == (2, 1, 6, 12)
    ref = rg.apply_chunked(ds, batch_size=2, vector_pairs=[("u", "v")])
    np.testing.assert_array_equal(out["t"].values, ref["t"].values)

    with pytest.raises(ValueError, match="max_mem"):
        plan_stream_regrid(ds, regridder=rg, max_mem="0MB")
    with pytest.raises(ValueError, match="max_mem"):
        plan_stream_regrid(ds, regridder=rg, max_mem=-5)
    with pytest.raises(ValueError, match="batch_size"):
        plan_stream_regrid(ds, regridder=rg, batch_size="invalid")


def test_planner_coalesce_cap_shard_div_chunks_compat_cf_and_multistage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr = pytest.importorskip("zarr")
    import fullpos._fullpos_rs as rs
    from fullpos.interpolation import zarr_io

    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2

    # 1. Coalesce strictly bounded by budget & pareto_cap (never grows unboundedly)
    cur_batch = [8]
    mib = 1024 * 1024
    for _ in range(30):
        adj = rs.adjust_batch_window(
            cur_batch,
            [2],
            [1000],
            100 * mib,
            110 * mib,
            4096 * mib,
            256 * mib,
            cur_batch[0] * 8 * mib,
            True,
        )
        cur_batch = adj["next_batch"]
        assert cur_batch[0] * 8 * mib <= 256 * mib
    assert cur_batch == [32]

    # With pareto_cap=128 MiB, coalesce stops at 16 planes (128 MiB) even with 2 GiB budget
    adj_p = rs.adjust_batch_window(
        [16],
        [2],
        [1000],
        100 * mib,
        110 * mib,
        4096 * mib,
        2048 * mib,
        16 * 8 * mib,
        True,
        128 * mib,
    )
    assert adj_p["action"] == "hold"
    assert adj_p["next_batch"] == [16]

    # 2. shard_chunks divisibility invariant even when outer_shape % req_outer != 0
    raw_shard = rs.plan_streaming_rechunk(
        [10, 2],
        128,
        [6, 12],
        4,
        1,
        None,
        [6, 1],
        [2, 4],
        None,
        16 * mib,
        True,
        False,
    )
    assert raw_shard["strategy"] == "zarr_v3_sharded"
    for s, w in zip(raw_shard["shard_chunks"], raw_shard["write_chunks"], strict=False):
        assert s % w == 0

    # End-to-end non-divisible sharded regrid parity
    if zfmt == 3:
        ds10 = _sample_dataset(nt=10, nl=2, dtype=np.float32)[["t"]]
        rg = Regridder("F4", "LL30.0", method="bilinear")
        dst_s10 = tmp_path / "sharded_10.zarr"
        out_s10 = stream_regrid(
            ds10,
            regridder=rg,
            chunks={"time": 6, "level": 1, "latitude": 2, "longitude": 4},
            max_mem="16MiB",
            output_store=dst_s10,
            zarr_format=3,
        )
        ref10 = rg.regrid_data_array(ds10["t"])
        np.testing.assert_array_equal(out_s10["t"].values, ref10.values)

    # 3. Explicit batch_size preserved when chunks mapping is also provided
    ds_compat = _sample_dataset(nt=10, nl=4, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    p_a = plan_stream_regrid(ds_compat, regridder=rg, chunks={"level": 2}, batch_size=3)
    assert p_a.batch_sizes["time"] == 3
    assert p_a.write_chunks["level"] == 2

    p_b = plan_stream_regrid(
        ds_compat,
        regridder=rg,
        chunks={"time": 10, "latitude": 2, "longitude": 4},
        batch_size=2,
    )
    assert p_b.batch_sizes["time"] * p_b.batch_sizes["level"] <= 2
    assert p_b.write_chunks["time"] == 10

    # 4. CF encoding (scale_factor / add_offset / dtype cast) in two-stage spill
    ds8 = _sample_dataset(nt=8, nl=2, dtype=np.float32)[["t"]]
    dst_cf = tmp_path / "ortho_cf_int16.zarr"
    out_cf = stream_regrid(
        ds8,
        regridder=rg,
        chunks={"time": 8, "level": 1, "latitude": 2, "longitude": 4},
        max_mem="8KiB",
        encoding={"t": {"dtype": "int16", "scale_factor": 0.1, "add_offset": 0.0}},
        output_store=dst_cf,
        zarr_format=zfmt,
    )
    assert zarr.open_group(dst_cf, mode="r")["t"].dtype == np.int16
    ref8 = rg.regrid_data_array(ds8["t"])
    np.testing.assert_allclose(out_cf["t"].values, ref8.values, rtol=0.0, atol=0.1)

    # 5. Multi-stage (>= 3 stages) execution with intermediate temp store & cleanup
    ds16 = _sample_dataset(nt=16, nl=3, dtype=np.float32)[["t"]]
    rg_f4 = Regridder("F4", "F4", method="bilinear")
    dst_ms = tmp_path / "multistage_3.zarr"
    plan_ms = plan_stream_regrid(
        ds16,
        regridder=rg_f4,
        chunks={"time": 16, "level": 3, "latitude": 2, "longitude": 4},
        max_mem="4KiB",
        output_store=dst_ms,
        zarr_format=zfmt,
    )
    assert plan_ms.strategy == "two_stage_temp_store"
    assert len(plan_ms.temp_stages) >= 3
    out_ms = plan_ms.execute()
    ref16 = rg_f4.regrid_data_array(ds16["t"])
    np.testing.assert_array_equal(out_ms["t"].values, ref16.values)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".fullpos_tmp_")]

    # 6. Single live memory probe honored by plan_stream_regrid & object-dtype rejection
    probe_calls = {"n": 0}

    def _mock_64m():
        probe_calls["n"] += 1
        return {
            "total_bytes": 128 * mib,
            "available_bytes": 64 * mib,
            "process_rss_bytes": 16 * mib,
            "cgroup_limit_bytes": None,
            "cgroup_usage_bytes": None,
            "scheduler_limit_bytes": None,
            "logical_cpus": 4,
            "probe_source": "mock_64m",
        }

    with monkeypatch.context() as mp:
        mp.setattr(zarr_io, "_probe_live_memory", _mock_64m)
        p_mock = plan_stream_regrid(ds8, regridder=rg)
        assert probe_calls["n"] == 1
        assert p_mock.probe_source == "mock_64m"
        assert p_mock.available_bytes == 64 * mib

    with pytest.raises(ValueError, match="object"):
        rs.repack_contiguous_tiles(np.array(["a", "b"], dtype=object), [1])


def _spawn_worker_task(
    task_idx: int,
) -> tuple[int, dict[str, str], int, int, np.ndarray]:
    ds = _sample_dataset(nt=2, nl=2, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")
    plan = plan_stream_regrid(ds, regridder=rg, max_mem="8MiB")
    out = stream_regrid(ds, regridder=rg, max_mem="8MiB")
    env_snapshot = {
        k: os.environ.get(k, "")
        for k in (
            "FULLPOS_NUM_WORKERS",
            "RAYON_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    }
    return (
        task_idx,
        env_snapshot,
        plan.num_workers,
        plan.budget_bytes,
        np.asarray(out["t"].values),
    )


def test_multiprocess_budget_env_guard_and_oversubscription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._fullpos_rs as rs
    from fullpos.interpolation import zarr_io

    mib = 1024 * 1024
    gib = 1024 * mib
    hpc_mem = {
        "total_bytes": 256 * gib,
        "available_bytes": 16 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": 16 * gib,
        "logical_cpus": 16,
        "probe_source": "linux_slurm",
    }

    ds = _sample_dataset(nt=8, nl=2, dtype=np.float32)[["t"]]
    rg = Regridder("F4", "LL30.0", method="bilinear")

    # 1. Explicit num_workers + extra_private_bytes partitions budget & warns when RAYON_NUM_THREADS unset
    monkeypatch.delenv("FULLPOS_NUM_WORKERS", raising=False)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(zarr_io, "_probe_live_memory", lambda: dict(hpc_mem))
        with pytest.warns(UserWarning, match="RAYON_NUM_THREADS"):
            p_over = plan_stream_regrid(
                ds,
                regridder=rg,
                num_workers=4,
                extra_private_bytes=512 * mib,
            )
        assert p_over.num_workers == 4
        assert p_over.rayon_threads_per_worker == 4
        assert p_over.extra_private_bytes == 512 * mib
        assert p_over.oversubscribed is True
        assert p_over.budget_bytes == (2 * gib) - (512 * mib)

    # 2. Opt-in FULLPOS_NUM_WORKERS + pinned RAYON_NUM_THREADS=4 clears oversubscription warning
    monkeypatch.setenv("FULLPOS_NUM_WORKERS", "4")
    monkeypatch.setenv("RAYON_NUM_THREADS", "4")
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(zarr_io, "_probe_live_memory", lambda: dict(hpc_mem))
        p_env = plan_stream_regrid(ds, regridder=rg)
        assert p_env.num_workers == 4
        assert p_env.rayon_threads_per_worker == 4
        assert p_env.oversubscribed is False
        assert p_env.warnings == []
        assert p_env.budget_bytes == 2 * gib

        # Explicit num_workers=2 overrides FULLPOS_NUM_WORKERS=4
        p_override = plan_stream_regrid(ds, regridder=rg, num_workers=2)
        assert p_override.num_workers == 2
        assert p_override.budget_bytes == 4 * gib

    # 3. adjust_batch_window honors FULLPOS_NUM_WORKERS and extra_private_bytes
    adj_env = rs.adjust_batch_window(
        [8, 4],
        [2, 2],
        [64, 4],
        100 * mib,
        105 * mib,
        1000 * mib,
        500 * mib,
        120 * mib,
        True,
        None,
        None,
        100 * mib,
    )
    assert adj_env["action"] == "shrink"
    assert adj_env["effective_budget_bytes"] == 75 * mib

    # Validation checks
    with pytest.raises(ValueError, match="num_workers"):
        plan_stream_regrid(ds, regridder=rg, num_workers=0)
    with pytest.raises(ValueError, match="extra_private_bytes"):
        plan_stream_regrid(ds, regridder=rg, extra_private_bytes=-1)
    monkeypatch.setenv("FULLPOS_NUM_WORKERS", "invalid")
    with pytest.raises(ValueError, match="FULLPOS_NUM_WORKERS"):
        plan_stream_regrid(ds, regridder=rg)


def test_plan_worker_pool_clamping_tail_balance_and_spawn_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = 1024 * 1024
    gib = 1024 * mib

    monkeypatch.delenv("FULLPOS_NUM_WORKERS", raising=False)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)

    # 1. Low-RAM 8-32 GiB laptops clamped to num_workers=1 and safe vertical_chunk_levels >= 1
    for ram_gib in (8, 16, 32):
        laptop = {
            "total_bytes": ram_gib * gib,
            "available_bytes": (ram_gib // 2) * gib,
            "process_rss_bytes": 256 * mib,
            "cgroup_limit_bytes": None,
            "cgroup_usage_bytes": None,
            "scheduler_limit_bytes": None,
            "logical_cpus": 12,
            "probe_source": "macos_mach_vm",
        }
        lp = plan_worker_pool(
            task_count=24,
            max_workers=8,
            total_levels=137,
            per_level_bytes=4 * gib,
            mem_info_override=laptop,
        )
        assert isinstance(lp, WorkerPoolPlan)
        assert lp.num_workers == 1
        assert lp.low_ram_clamped is True
        assert lp.rayon_threads_per_worker == 12
        assert lp.vertical_chunk_levels is not None
        assert lp.vertical_chunk_levels >= 1
        if ram_gib <= 16:
            assert lp.vertical_chunk_levels == 1
        else:
            assert lp.vertical_chunk_levels == 2
        assert lp.waves == 24
        assert "WorkerPoolPlan" in repr(lp)
        assert "FullPos WorkerPoolPlan" in lp._repr_html_()

    # 2. High-RAM node: task_count=24 with max_workers=16 tail-balances to 12 workers (2 waves)
    hpc = {
        "total_bytes": 256 * gib,
        "available_bytes": 192 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 64,
        "probe_source": "linux_proc_meminfo",
    }
    hp = plan_worker_pool(
        task_count=24,
        per_worker_base_bytes=512 * mib,
        extra_private_bytes=256 * mib,
        max_workers=16,
        total_levels=137,
        per_level_bytes=256 * mib,
        mem_info_override=hpc,
    )
    assert hp.num_workers == 12
    assert hp.waves == 2
    assert hp.rayon_threads_per_worker == 5
    assert hp.low_ram_clamped is False
    assert hp.oversubscribed is False
    assert hp.env_recommendations == {
        "FULLPOS_NUM_WORKERS": "12",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "5",
    }
    assert hp.vertical_chunk_levels == 29
    assert hp.estimated_total_rss_bytes <= 96 * gib

    # 3. Oversubscription warning when requested threads_per_worker exceeds logical CPUs
    with pytest.warns(UserWarning, match="Oversubscription"):
        over_p = plan_worker_pool(
            task_count=8,
            max_workers=4,
            threads_per_worker=128,
            mem_info_override=hpc,
        )
    assert over_p.oversubscribed is True
    assert over_p.rayon_threads_per_worker == 64

    # 4. Real multiprocessing ('spawn') enforcement test with executor_kwargs()
    spawn_pool = plan_worker_pool(
        task_count=4,
        max_workers=2,
        mem_info_override={**hpc, "logical_cpus": 4},
    )
    assert spawn_pool.num_workers == 2
    assert spawn_pool.env_recommendations["FULLPOS_NUM_WORKERS"] == "2"
    assert spawn_pool.env_recommendations["RAYON_NUM_THREADS"] == "2"

    ref_ds = _sample_dataset(nt=2, nl=2, dtype=np.float32)[["t"]]
    ref_out = Regridder("F4", "LL30.0", method="bilinear").regrid_data_array(
        ref_ds["t"]
    )

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        **spawn_pool.executor_kwargs(mp_context=ctx)
    ) as executor:
        results = list(executor.map(_spawn_worker_task, range(2)))

    for _, env_snap, seen_workers, seen_budget, arr in results:
        assert env_snap == {
            "FULLPOS_NUM_WORKERS": "2",
            "RAYON_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        assert seen_workers == 2
        assert seen_budget == 4 * mib
        np.testing.assert_array_equal(arr, ref_out.values)


def test_planner_shared_mmap_storage_align_prefetch_numa_and_physical_cores() -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    mem = probe_system_memory()
    assert mem["physical_cpus"] >= 1
    assert mem["numa_nodes"] >= 1
    assert "compressed_bytes" in mem

    gib = 1024**3
    mib = 1024**2
    dual_socket = {
        "total_bytes": 256 * gib,
        "available_bytes": 128 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 64,
        "physical_cpus": 32,
        "numa_nodes": 2,
        "probe_source": "linux_proc_meminfo",
    }

    # shared_mmap_bytes deducted ONCE host-wide (never multiplied by W), plus SMT suppression & NUMA align
    p_shared = plan_worker_pool(
        task_count=16,
        max_workers=4,
        total_levels=137,
        per_level_bytes=512 * mib,
        shared_mmap_bytes=4 * gib,
        storage_chunk_levels=16,
        prefetch_buffers=2,
        prefer_physical_cores=True,
        mem_info_override=dual_socket,
    )
    assert p_shared.num_workers == 4
    assert p_shared.physical_cpus == 32
    assert p_shared.numa_nodes == 2
    assert p_shared.numa_aligned is True
    assert p_shared.rayon_threads_per_worker == 8
    assert p_shared.shared_mmap_bytes == 4 * gib
    assert p_shared.prefetch_buffers == 2
    assert p_shared.storage_chunk_levels == 16
    assert p_shared.per_worker_budget_bytes > 14 * gib
    assert p_shared.vertical_chunk_levels == 8

    # Compare against extra_private_bytes=4 GiB (multiplied by W): shared_mmap leaves far more budget!
    p_priv = plan_worker_pool(
        task_count=16,
        max_workers=4,
        extra_private_bytes=4 * gib,
        total_levels=137,
        per_level_bytes=512 * mib,
        mem_info_override=dual_socket,
    )
    assert p_shared.per_worker_budget_bytes > p_priv.per_worker_budget_bytes


def test_cooperative_host_ledger_and_crash_cleanup(tmp_path: Path) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    gib = 1024**3
    mib = 1024**2
    host_mem = {
        "total_bytes": 128 * gib,
        "available_bytes": 64 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 32,
        "physical_cpus": 16,
        "numa_nodes": 2,
        "probe_source": "linux_proc_meminfo",
    }

    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir(mode=0o700)
    if sys.platform != "win32":
        os.chmod(ledger_dir, 0o700)

    with CooperativeHostLease(
        reserved_bytes=48 * gib,
        workers=4,
        threads_per_worker=4,
        ledger_dir=ledger_dir,
    ) as lease:
        assert lease.active
        snap = read_cooperative_ledger(ledger_dir)
        assert snap.active_leases == 1
        assert snap.reserved_bytes == 48 * gib
        assert snap.reserved_cpus == 16

        constrained = plan_worker_pool(
            max_workers=16,
            mem_info_override=host_mem,
            cooperative_ledger=ledger_dir,
        )
        assert constrained.ledger_reserved_bytes == 48 * gib
        assert constrained.ledger_reserved_cpus == 16
        assert constrained.available_bytes == 16 * gib
        assert constrained.logical_cpus == 16

    # Clean release removes lock file automatically
    assert read_cooperative_ledger(ledger_dir).active_leases == 0

    # Spawn a subprocess that acquires a lease and is terminated abnormally (SIGKILL / kill)
    code = (
        "import time, sys; "
        "from fullpos import CooperativeHostLease; "
        "lease = CooperativeHostLease(reserved_bytes=8*(1024**3), workers=2, threads_per_worker=2, ledger_dir=sys.argv[1]); "
        "print('READY', flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", code, str(ledger_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready == "READY"
        live_snap = read_cooperative_ledger(ledger_dir)
        assert live_snap.active_leases == 1
        assert live_snap.reserved_bytes == 8 * gib
        proc.kill()
        proc.wait(timeout=5)
        after_snap = read_cooperative_ledger(ledger_dir)
        assert after_snap.active_leases == 0
        assert after_snap.cleaned_stale == 1
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_quadratic12_monotonic_fpw_mmap_persistence(tmp_path: Path) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    rg_ref = Regridder("O8", "LL10.0", method="quadratic12", shape_preserving=True)
    with pytest.raises(ValueError, match="static CSR"):
        rg_ref.to_csr_buffers()

    fpw_path = tmp_path / "quad12_mono.fpw"
    rg_ref.save_weights(fpw_path)
    rg_fpw = load_weights(fpw_path, mmap=True)
    try:
        assert rg_fpw._fpw is not None
        assert rg_fpw._fpw.is_stencil_monotonic is True
        assert rg_fpw._fpw.flags == 1
        assert rg_fpw._fpw.mmap_nbytes > 0

        with pytest.raises(ValueError, match="static CSR"):
            rg_fpw.to_csr_buffers()

        npts = rg_ref.source_grid.size
        rng = np.random.default_rng(70)
        field_64 = np.sin(np.linspace(0.0, 12.0, npts)) + 0.1 * rng.standard_normal(
            npts
        )
        field_32 = np.stack(
            [field_64.astype(np.float32), (2.0 * field_64 + 1.0).astype(np.float32)],
            axis=0,
        )

        np.testing.assert_allclose(
            rg_fpw.regrid_values(field_64),
            rg_ref.regrid_values(field_64),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rg_fpw.regrid_values(field_32),
            rg_ref.regrid_values(field_32),
            rtol=1e-5,
            atol=1e-5,
        )

        # Vector regridding works cleanly via 3D Cartesian scalar stencil path
        u = np.cos(np.linspace(0.0, 6.0, npts))
        v = np.sin(np.linspace(0.0, 6.0, npts))
        ru_ref, rv_ref = rg_ref.apply_vector(u, v)
        ru_fpw, rv_fpw = rg_fpw.apply_vector(u, v)
        np.testing.assert_allclose(ru_fpw, ru_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rv_fpw, rv_ref, rtol=1e-12, atol=1e-12)

        # plan_stream_regrid automatically counts mmap_nbytes into shared_mmap_bytes
        da = xr.DataArray(
            np.broadcast_to(field_32, (2, 2, npts)).copy(),
            dims=("time", "member", "values"),
        )
        sp = plan_stream_regrid(da, regridder=rg_fpw, max_mem="64MiB")
        assert sp.shared_mmap_bytes == rg_fpw._fpw.mmap_nbytes
    finally:
        rg_fpw.close()


def test_resource_budget_env_precedence_and_clamp_escape_hatch(
    tmp_path: Path, monkeypatch
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    gib = 1024**3
    mib = 1024**2
    laptop_16g = {
        "total_bytes": 16 * gib,
        "available_bytes": 12 * gib,
        "process_rss_bytes": 128 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 12,
        "physical_cpus": 8,
        "numa_nodes": 1,
        "probe_source": "macos_mach_vm",
    }

    # 1. clamp_low_ram=True clamps to 1 worker and sizes vertical_chunk_levels from budget (32 * 64 MiB <= 4 GiB);
    #    clamp_low_ram=False honors max_workers=4
    clamped = plan_worker_pool(
        max_workers=4,
        total_levels=32,
        per_level_bytes=64 * mib,
        mem_info_override=laptop_16g,
    )
    assert clamped.low_ram_clamped is True
    assert clamped.num_workers == 1
    assert clamped.vertical_chunk_levels == 32

    unclamped = plan_worker_pool(
        max_workers=4,
        total_levels=32,
        per_level_bytes=64 * mib,
        clamp_low_ram=False,
        mem_info_override=laptop_16g,
    )
    assert unclamped.low_ram_clamped is False
    assert unclamped.num_workers == 4
    assert (
        unclamped.vertical_chunk_levels is not None
        and unclamped.vertical_chunk_levels > 4
    )

    # 2. Cross-package env fallback SKYBORN_NUM_WORKERS + FULLPOS_MAX_MEM_BYTES + strict opt-in ledger
    ledger_dir = tmp_path / "optin_ledger"
    with CooperativeHostLease(reserved_bytes=8 * gib, workers=2, ledger_dir=ledger_dir):
        monkeypatch.setenv("FULLPOS_HOST_LEDGER_DIR", str(ledger_dir))
        monkeypatch.delenv("FULLPOS_COOPERATIVE_LEASES", raising=False)
        monkeypatch.delenv("SKYBORN_COOPERATIVE_LEASES", raising=False)
        # Default OFF: zero ledger reads unless env or cooperative_ledger=True
        off_plan = plan_worker_pool(max_workers=4, mem_info_override=laptop_16g)
        assert off_plan.ledger_reserved_bytes == 0
        assert off_plan.available_bytes == 12 * gib

        # Opt-in via SKYBORN_COOPERATIVE_LEASES=1
        monkeypatch.setenv("SKYBORN_COOPERATIVE_LEASES", "1")
        on_plan = plan_worker_pool(max_workers=4, mem_info_override=laptop_16g)
        assert on_plan.ledger_reserved_bytes == 8 * gib
        assert on_plan.available_bytes == 4 * gib
        # Explicit False still disables even when env var is set
        force_off = plan_worker_pool(
            max_workers=4, cooperative_ledger=False, mem_info_override=laptop_16g
        )
        assert force_off.ledger_reserved_bytes == 0

    # Clean env vars
    monkeypatch.delenv("SKYBORN_COOPERATIVE_LEASES", raising=False)
    monkeypatch.delenv("FULLPOS_HOST_LEDGER_DIR", raising=False)

    hpc_64g = {
        **laptop_16g,
        "total_bytes": 128 * gib,
        "available_bytes": 64 * gib,
        "logical_cpus": 32,
    }
    monkeypatch.setenv("SKYBORN_NUM_WORKERS", "6")
    monkeypatch.setenv("FULLPOS_MAX_MEM_BYTES", str(8 * gib))
    env_plan = plan_worker_pool(mem_info_override=hpc_64g)
    assert env_plan.num_workers == 6
    assert env_plan.estimated_total_rss_bytes <= 8 * gib

    # 3. Nestable resource_budget precedence: explicit > active resource_budget > env vars
    with resource_budget(
        num_workers=4, max_mem="16GiB", clamp_low_ram=False
    ) as outer_b:
        assert outer_b.num_workers == 4
        b_plan = plan_worker_pool(mem_info_override=hpc_64g)
        assert b_plan.num_workers == 4
        assert b_plan.estimated_total_rss_bytes <= 16 * gib

        with resource_budget(num_workers=2):
            nested_plan = plan_worker_pool(mem_info_override=hpc_64g)
            assert nested_plan.num_workers == 2
            assert nested_plan.estimated_total_rss_bytes <= 16 * gib

            # Explicit per-call override beats active resource_budget
            explicit_plan = plan_worker_pool(
                max_workers=3, max_mem="4GiB", mem_info_override=hpc_64g
            )
            assert explicit_plan.num_workers == 3
            assert explicit_plan.estimated_total_rss_bytes <= 4 * gib

        # Restored back to outer_b cleanly
        assert plan_worker_pool(mem_info_override=hpc_64g).num_workers == 4

    # Duck-typed plan reuse inside resource_budget
    with resource_budget(unclamped):
        reused = plan_worker_pool(
            total_levels=32, per_level_bytes=64 * mib, mem_info_override=laptop_16g
        )
        assert reused.num_workers == 4
        assert reused.low_ram_clamped is False


def test_two_stage_rechunk_zarr_group_temp_store_and_oversized_outer_chunks(
    tmp_path: Path,
) -> None:
    zarr = pytest.importorskip("zarr")
    import fullpos
    from fullpos.interpolation import zarr_io

    zarr_major = zarr_io._zarr_major_version(zarr)
    src_g = fullpos.regular_latlon_grid(
        latitudes=np.linspace(-40, 40, 8),
        longitudes=np.linspace(0, 337.5, 16),
    )
    tgt_g = fullpos.regular_latlon_grid(
        latitudes=np.linspace(-40, 40, 10),
        longitudes=np.linspace(0, 342.0, 20),
    )
    ds = xr.Dataset(
        {
            "t": (
                ("time", "latitude", "longitude"),
                np.arange(16 * 8 * 16, dtype=np.float64).reshape(16, 8, 16),
            )
        },
        coords={
            "time": np.arange(16),
            "latitude": np.array(src_g.latitudes),
            "longitude": np.array(src_g.longitudes),
        },
    )
    rg = Regridder(src_g, tgt_g, method="bilinear")
    ref = rg.regrid_data_array(ds["t"])

    # 1. Non-split horizontal with oversized outer chunks + tight budget selects two_stage_temp_store.
    plan_outer = plan_stream_regrid(
        ds,
        regridder=rg,
        chunks={"time": 16},
        max_mem="8KiB",
        zarr_format=3 if zarr_major >= 3 else 2,
    )
    assert plan_outer.strategy == "two_stage_temp_store"
    assert plan_outer.batch_sizes["time"] < plan_outer.write_chunks["time"]

    # 2. Subgroup zarr.Group as temp_store works across Zarr v2 and v3.
    formats = (2, 3) if zarr_major >= 3 else (2,)
    for zfmt in formats:
        tmp_ms = (
            zarr.storage.MemoryStore()
            if hasattr(zarr.storage, "MemoryStore")
            else zarr.MemoryStore()
        )
        out_ms = (
            zarr.storage.MemoryStore()
            if hasattr(zarr.storage, "MemoryStore")
            else zarr.MemoryStore()
        )
        open_kw = {"zarr_format": zfmt} if zarr_major >= 3 else {}
        tmp_grp = zarr.open_group(tmp_ms, mode="w", path="stage_tmp", **open_kw)

        out_ds = stream_regrid(
            ds,
            regridder=rg,
            output_store=out_ms,
            temp_store=tmp_grp,
            chunks={"time": 16, "latitude": 5, "longitude": 10},
            batch_size=2,
            max_mem="64KiB",
            zarr_format=zfmt,
        )
        np.testing.assert_allclose(out_ds["t"].values, ref.values)
        assert "t" in zarr.open_group(tmp_ms, mode="r", path="stage_tmp")
        assert "t" not in zarr.open_group(tmp_ms, mode="r")
        out_ds.close()

        # Shared MemoryStore with distinct subgroups (mode="a" preserves sibling tmp subgroup).
        shared_ms = (
            zarr.storage.MemoryStore()
            if hasattr(zarr.storage, "MemoryStore")
            else zarr.MemoryStore()
        )
        shared_tmp = zarr.open_group(shared_ms, mode="w", path="stage_tmp", **open_kw)
        shared_out = zarr.open_group(shared_ms, mode="a", path="out_grp", **open_kw)
        out_shared = stream_regrid(
            ds,
            regridder=rg,
            output_store=shared_out,
            temp_store=shared_tmp,
            chunks={"time": 16, "latitude": 5, "longitude": 10},
            batch_size=2,
            max_mem="64KiB",
            mode="a",
            zarr_format=zfmt,
        )
        np.testing.assert_allclose(out_shared["t"].values, ref.values)
        assert "t" in zarr.open_group(shared_ms, mode="r", path="stage_tmp")
        assert "t" in zarr.open_group(shared_ms, mode="r", path="out_grp")
        assert "t" not in zarr.open_group(shared_ms, mode="r")
        out_shared.close()

        # Also test non-split horizontal oversized outer chunks with disk-backed zarr.Group temp_store.
        disk_tmp_grp = zarr.open_group(
            str(tmp_path / f"tmp_v{zfmt}.zarr"), mode="w", path="nested/tmp", **open_kw
        )
        disk_out_path = tmp_path / f"out_v{zfmt}.zarr"
        out_ds2 = stream_regrid(
            ds,
            regridder=rg,
            output_store=disk_out_path,
            temp_store=disk_tmp_grp,
            chunks={"time": 16},
            max_mem="8KiB",
            zarr_format=zfmt,
        )
        np.testing.assert_allclose(out_ds2["t"].values, ref.values)
        assert zarr.open_group(disk_out_path, mode="r")["t"].chunks == (16, 10, 20)
        out_ds2.close()

    # 3. Duck-typed Icechunk Session and Repository as temp_store in two-stage rechunking.
    class _DuckSession:
        def __init__(self, st):
            self.store = st
            self.read_only = False
            self.commits: list[str] = []

        def commit(self, msg: str) -> str:
            self.commits.append(msg)
            return f"snap-{len(self.commits)}"

    class _DuckRepo:
        def __init__(self, st):
            self._store = st
            self.commits: list[str] = []

        def writable_session(self, branch: str = "main"):
            sess = _DuckSession(self._store)
            sess.commits = self.commits
            return sess

        def readonly_session(self, branch: str = "main"):
            sess = _DuckSession(self._store)
            sess.read_only = True
            return sess

    zfmt_ic = 3 if zarr_major >= 3 else 2
    mem_sess = (
        zarr.storage.MemoryStore()
        if hasattr(zarr.storage, "MemoryStore")
        else zarr.MemoryStore()
    )
    out_ic1 = tmp_path / "out_ic_sess.zarr"
    res_ic1 = stream_regrid(
        ds,
        regridder=rg,
        output_store=out_ic1,
        temp_store=_DuckSession(mem_sess),
        chunks={"time": 16, "latitude": 5, "longitude": 10},
        batch_size=2,
        max_mem="64KiB",
        zarr_format=zfmt_ic,
    )
    np.testing.assert_allclose(res_ic1["t"].values, ref.values)
    res_ic1.close()

    mem_repo = (
        zarr.storage.MemoryStore()
        if hasattr(zarr.storage, "MemoryStore")
        else zarr.MemoryStore()
    )
    repo_tmp = _DuckRepo(mem_repo)
    out_ic2 = tmp_path / "out_ic_repo.zarr"
    res_ic2 = stream_regrid(
        ds,
        regridder=rg,
        output_store=out_ic2,
        temp_store=repo_tmp,
        chunks={"time": 16, "latitude": 5, "longitude": 10},
        batch_size=2,
        max_mem="64KiB",
        zarr_format=zfmt_ic,
    )
    assert len(repo_tmp.commits) == 1
    np.testing.assert_allclose(res_ic2["t"].values, ref.values)
    res_ic2.close()


def test_cooperative_ledger_cross_platform_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fullpos.interpolation import zarr_io
    from fullpos.interpolation.zarr_io import default_cooperative_ledger_dir

    # 1. Default ledger directory resolution and explicit overrides
    monkeypatch.delenv("FULLPOS_HOST_LEDGER_DIR", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    default_dir = default_cooperative_ledger_dir()
    if sys.platform == "win32":
        assert default_dir.name == "fullpos_host_ledger"
    else:
        assert default_dir.name == f"fullpos_host_ledger_{os.geteuid()}"

    explicit_dir = tmp_path / "explicit_ledger"
    monkeypatch.setenv("FULLPOS_HOST_LEDGER_DIR", str(explicit_dir))
    assert default_cooperative_ledger_dir() == explicit_dir
    other_dir = tmp_path / "other_ledger"
    assert default_cooperative_ledger_dir(other_dir) == other_dir
    monkeypatch.delenv("FULLPOS_HOST_LEDGER_DIR", raising=False)

    # 2. CooperativeHostLease creates lease files using O_EXCL
    created_dir = tmp_path / "fresh_cross_platform_ledger"
    observed_lease_flags: list[int] = []
    real_open = os.open

    def _spy_open(path, flags, *args, **kwargs):
        path_name = Path(path).name
        if path_name.startswith("lease.") and path_name.endswith(".lock"):
            observed_lease_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(zarr_io.os, "open", _spy_open)
    with CooperativeHostLease(
        reserved_bytes=1024 * 1024, workers=1, ledger_dir=created_dir
    ) as lease:
        assert lease.active
        assert observed_lease_flags
        assert observed_lease_flags[0] & os.O_EXCL
    monkeypatch.setattr(zarr_io.os, "open", real_open)

    # 3. Oversized and malformed reservation filenames are safely ignored
    bounds_dir = tmp_path / "bounds_ledger"
    bounds_dir.mkdir(mode=0o700)
    if sys.platform != "win32":
        os.chmod(bounds_dir, 0o700)
    huge_digits_lease = (
        bounds_dir / f"lease.3.{'9' * 30}.999999999999.aabbccddeeff.lock"
    )
    huge_digits_lease.write_text("bogus", encoding="utf-8")
    over_cap_lease = (
        bounds_dir
        / f"lease.4.{zarr_io._MAX_LEASE_RESERVED_BYTES + 1}.1.ffeeddccbbaa.lock"
    )
    over_cap_lease.write_text("bogus", encoding="utf-8")
    over_cpu_lease = (
        bounds_dir
        / f"lease.5.1024.{zarr_io._MAX_LEASE_RESERVED_CPUS + 1}.1122aabbccdd.lock"
    )
    over_cpu_lease.write_text("bogus", encoding="utf-8")
    snap_bounds = read_cooperative_ledger(bounds_dir)
    assert snap_bounds.active_leases == 0
    assert snap_bounds.reserved_bytes == 0
    assert snap_bounds.reserved_cpus == 0

    # 4. Non-directory ledger_dir (regular file) is rejected
    file_ledger = tmp_path / "not_a_directory"
    file_ledger.write_text("occupied", encoding="utf-8")
    with pytest.raises(PermissionError, match="real directory"):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=file_ledger)
    with pytest.warns(UserWarning, match="real directory"):
        assert read_cooperative_ledger(file_ledger).active_leases == 0

    # 5. Concurrent mkdir FileExistsError race raises PermissionError instead of raw FileExistsError
    raced_dir = tmp_path / "raced_mkdir_ledger"
    real_mkdir = Path.mkdir

    def _raced_mkdir(self: Path, *args, **kwargs):
        if self == raced_dir:
            raise FileExistsError(f"File exists: {self}")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _raced_mkdir)
    with pytest.raises(
        PermissionError, match="Cannot create or open|Cannot create or inspect"
    ):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=raced_dir)
    monkeypatch.setattr(Path, "mkdir", real_mkdir)

    # 6. Windows NTFS junction check rejects junctions even when S_ISLNK is False
    junction_dir = tmp_path / "junction_ledger"
    junction_dir.mkdir(mode=0o700)
    if sys.platform != "win32":
        os.chmod(junction_dir, 0o700)
    monkeypatch.setattr(
        zarr_io.os.path,
        "isjunction",
        lambda p: Path(p) == junction_dir,
        raising=False,
    )
    with pytest.raises(PermissionError, match="junction"):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=junction_dir)
    with pytest.warns(UserWarning, match="junction"):
        assert read_cooperative_ledger(junction_dir).active_leases == 0


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX UID, permissions, dir_fd, and O_NOFOLLOW semantics",
)
def test_cooperative_ledger_uid_scoping_and_symlink_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl
    import grp
    import pwd
    import stat
    from types import SimpleNamespace

    from fullpos.interpolation import zarr_io
    from fullpos.interpolation.zarr_io import default_cooperative_ledger_dir

    uid = os.geteuid()

    # 1. Default ledger directory is UID-scoped and respects safe 0o700 XDG_RUNTIME_DIR
    monkeypatch.delenv("FULLPOS_HOST_LEDGER_DIR", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    default_dir = default_cooperative_ledger_dir()
    assert str(uid) in str(default_dir)
    assert default_dir.name == f"fullpos_host_ledger_{uid}"

    safe_xdg = tmp_path / "xdg_safe"
    safe_xdg.mkdir(mode=0o700)
    os.chmod(safe_xdg, 0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(safe_xdg))
    xdg_resolved = default_cooperative_ledger_dir()
    assert xdg_resolved == safe_xdg / f"fullpos_host_ledger_{uid}"

    # Unsafe (world-writable or symlinked) XDG_RUNTIME_DIR must not be trusted
    unsafe_xdg = tmp_path / "xdg_unsafe"
    unsafe_xdg.mkdir()
    os.chmod(unsafe_xdg, 0o777)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(unsafe_xdg))
    assert default_cooperative_ledger_dir().parent != unsafe_xdg

    symlink_xdg = tmp_path / "xdg_symlink"
    os.symlink(safe_xdg, symlink_xdg)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(symlink_xdg))
    assert default_cooperative_ledger_dir().parent != symlink_xdg
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)

    # 2. CooperativeHostLease creates directory with 0o700 and lease file with 0o600,
    #    using O_EXCL | O_NOFOLLOW and dir_fd on POSIX
    created_dir = tmp_path / "fresh_ledger"
    observed_calls: list[tuple[int, int | None]] = []
    real_open = os.open

    def _spy_open(path, flags, *args, **kwargs):
        path_name = Path(path).name
        if path_name.startswith("lease.") and path_name.endswith(".lock"):
            observed_calls.append((flags, kwargs.get("dir_fd")))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(zarr_io.os, "open", _spy_open)
    with CooperativeHostLease(
        reserved_bytes=1024 * 1024, workers=1, ledger_dir=created_dir
    ) as lease:
        assert stat.S_IMODE(os.lstat(created_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(lease.path).st_mode) == 0o600
        assert observed_calls
        lease_flags, lease_dir_fd = observed_calls[0]
        assert lease_flags & os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            assert lease_flags & os.O_NOFOLLOW
        if zarr_io._supports_posix_dir_fd():
            assert lease_dir_fd is not None
    monkeypatch.setattr(zarr_io.os, "open", real_open)

    # 3. Symlinked lease file inside ledger_dir is ignored (never opened/locked/unlinked)
    ledger_dir = tmp_path / "symlink_test_ledger"
    ledger_dir.mkdir(mode=0o700)
    os.chmod(ledger_dir, 0o700)
    canary_target = tmp_path / "canary_secret.txt"
    canary_target.write_text("do-not-touch", encoding="utf-8")
    canary_fd = os.open(canary_target, os.O_RDWR)
    try:
        fcntl.flock(canary_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        symlink_lease = ledger_dir / "lease.1.1048576.2.abcdef012345.lock"
        os.symlink(canary_target, symlink_lease)

        snap = read_cooperative_ledger(ledger_dir)
        assert snap.active_leases == 0
        assert snap.reserved_bytes == 0
        assert snap.reserved_cpus == 0
        assert canary_target.exists()
        assert symlink_lease.is_symlink()

        # Verify O_NOFOLLOW still rejects symlink even if stat race occurs
        if hasattr(os, "O_NOFOLLOW"):
            real_stat = os.stat
            raced_stat_hits = 0

            def _raced_stat(path, *args, **kwargs):
                nonlocal raced_stat_hits
                if (
                    isinstance(path, (str, os.PathLike))
                    and Path(path).name == symlink_lease.name
                ):
                    raced_stat_hits += 1
                    return real_stat(canary_target)
                return real_stat(path, *args, **kwargs)

            monkeypatch.setattr(zarr_io.os, "stat", _raced_stat)
            raced_snap = read_cooperative_ledger(ledger_dir)
            monkeypatch.setattr(zarr_io.os, "stat", real_stat)
            if zarr_io._supports_posix_dir_fd():
                assert raced_stat_hits >= 1
            assert raced_snap.active_leases == 0
            assert raced_snap.reserved_bytes == 0
            assert canary_target.exists()
    finally:
        fcntl.flock(canary_fd, fcntl.LOCK_UN)
        os.close(canary_fd)

    # 4. Non-regular file (FIFO) is safely ignored without blocking
    fifo_lease = ledger_dir / "lease.2.2048.1.112233445566.lock"
    os.mkfifo(fifo_lease)
    snap_fifo = read_cooperative_ledger(ledger_dir)
    assert snap_fifo.active_leases == 0
    assert snap_fifo.reserved_bytes == 0
    assert snap_fifo.reserved_cpus == 0
    assert fifo_lease.exists()

    # 5. World-writable, shared-group-writable, symlinked, and wrong-UID ledger directories are rejected;
    #    sole-member user private group (umask 0002 -> 0o775) is permitted
    world_dir = tmp_path / "world_writable_ledger"
    world_dir.mkdir()
    os.chmod(world_dir, 0o777)
    with pytest.raises(PermissionError, match="group/world-writable"):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=world_dir)
    with pytest.warns(UserWarning, match="group/world-writable"):
        assert read_cooperative_ledger(world_dir).active_leases == 0

    group_dir = tmp_path / "group_writable_ledger"
    group_dir.mkdir()
    os.chmod(group_dir, 0o775)
    dir_gid = os.lstat(group_dir).st_gid

    # Shared group (extra member in gr_mem) must be rejected
    monkeypatch.setattr(
        pwd,
        "getpwuid",
        lambda _u: SimpleNamespace(pw_name="alice", pw_gid=dir_gid),
    )
    monkeypatch.setattr(
        grp,
        "getgrgid",
        lambda _g: SimpleNamespace(gr_name="alice", gr_mem=["alice", "bob"]),
    )
    with pytest.raises(PermissionError, match="group/world-writable"):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=group_dir)
    with pytest.warns(UserWarning, match="group/world-writable"):
        assert read_cooperative_ledger(group_dir).active_leases == 0

    # Sole-member user private group (umask 0002 -> 0o775) is accepted
    monkeypatch.setattr(
        grp,
        "getgrgid",
        lambda _g: SimpleNamespace(gr_name="alice", gr_mem=[]),
    )
    with CooperativeHostLease(
        reserved_bytes=2048, workers=1, ledger_dir=group_dir
    ) as upg_lease:
        assert upg_lease.active
        upg_snap = read_cooperative_ledger(group_dir)
        assert upg_snap.active_leases == 1
        assert upg_snap.reserved_bytes == 2048

    symlink_dir = tmp_path / "symlink_ledger_dir"
    os.symlink(ledger_dir, symlink_dir)
    with pytest.raises(PermissionError, match="symlink"):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=symlink_dir)
    with pytest.warns(UserWarning, match="symlink"):
        assert read_cooperative_ledger(symlink_dir).active_leases == 0

    # Wrong-UID directory (simulated via mocked os.fstat / os.lstat)
    other_uid_dir = tmp_path / "wrong_uid_ledger"
    other_uid_dir.mkdir(mode=0o700)
    os.chmod(other_uid_dir, 0o700)
    real_st = os.lstat(other_uid_dir)
    target_ino = (real_st.st_dev, real_st.st_ino)
    fake_st = os.stat_result(
        (
            real_st.st_mode,
            real_st.st_ino,
            real_st.st_dev,
            real_st.st_nlink,
            uid + 1,
            real_st.st_gid,
            real_st.st_size,
            real_st.st_atime,
            real_st.st_mtime,
            real_st.st_ctime,
        )
    )
    real_fstat = os.fstat
    real_lstat_uid = os.lstat

    def _wrong_uid_fstat(fd_arg: int) -> os.stat_result:
        st_res = real_fstat(fd_arg)
        if (st_res.st_dev, st_res.st_ino) == target_ino:
            return fake_st
        return st_res

    def _wrong_uid_lstat(path_arg, *args, **kwargs) -> os.stat_result:
        st_res = real_lstat_uid(path_arg, *args, **kwargs)
        if (st_res.st_dev, st_res.st_ino) == target_ino:
            return fake_st
        return st_res

    monkeypatch.setattr(zarr_io.os, "fstat", _wrong_uid_fstat)
    monkeypatch.setattr(zarr_io.os, "lstat", _wrong_uid_lstat)
    with pytest.raises(PermissionError, match="owned by UID"):
        CooperativeHostLease(reserved_bytes=1024, ledger_dir=other_uid_dir)
    with pytest.warns(UserWarning, match="owned by UID"):
        assert read_cooperative_ledger(other_uid_dir).active_leases == 0
    monkeypatch.setattr(zarr_io.os, "fstat", real_fstat)
    monkeypatch.setattr(zarr_io.os, "lstat", real_lstat_uid)

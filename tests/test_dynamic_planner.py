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
    Regridder,
    StreamRegridPlan,
    WorkerPoolPlan,
    plan_stream_regrid,
    plan_worker_pool,
    probe_system_memory,
    regrid_zarr,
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


def _sample_dataset(nt: int = 8, nl: int = 3, dtype: np.dtype = np.float32) -> xr.Dataset:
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
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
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
    if sys.platform.startswith("linux") or sys.platform == "darwin" or sys.platform.startswith("win"):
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
        sl = tuple(slice(s, s + n) for s, n in zip(starts, sub_shape))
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


def test_zarr_v3_sharded_and_two_stage_orthogonal_bit_exact_parity(tmp_path: Path) -> None:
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
    assert observed_steps[-1] < observed_steps[0] or min(observed_steps) < max(observed_steps)


def test_backward_compat_explicit_batch_size_and_max_mem_validation(tmp_path: Path) -> None:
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
    for s, w in zip(raw_shard["shard_chunks"], raw_shard["write_chunks"]):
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


def _spawn_worker_task(task_idx: int) -> tuple[int, dict[str, str], int, int, np.ndarray]:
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
    return task_idx, env_snapshot, plan.num_workers, plan.budget_bytes, np.asarray(out["t"].values)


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
    ref_out = Regridder("F4", "LL30.0", method="bilinear").regrid_data_array(ref_ds["t"])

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

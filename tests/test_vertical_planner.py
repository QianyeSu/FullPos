"""Unit and native parity tests for Issue #98 vertical planner & auto-stream wiring."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    active_num_threads,
    resource_budget,
)
from fullpos._vertical import (
    pressure as pressure_mod,
    streaming as stream_mod,
)

col_mod = importlib.import_module("fullpos._vertical.column_integral")
cumsum_mod = importlib.import_module("fullpos._vertical.column_cumsum")
msf_mod = importlib.import_module("fullpos._vertical.mass_streamfunction")
vvel_mod = importlib.import_module("fullpos._vertical.vertical_velocity")


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _build_hybrid_levels(nlev: int = 16) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 10_000.0 * eta * (1.0 - eta)
    bk = eta**1.5
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


class _FakeAccumulator:
    def __init__(self, nlev: int = 20, per_level_input_bytes: int = 1024) -> None:
        self._nlev = nlev
        self._per_level = per_level_input_bytes

    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]:
        return {
            "state_bytes": 4096,
            "tile_scratch_bytes": 1024,
            "nlev": self._nlev,
            "per_level_input_bytes": self._per_level,
            "per_chunk_input_bytes": chunk_levels * self._per_level,
            "peak_bytes": 5120 + chunk_levels * self._per_level,
        }


def test_plan_vertical_chunk_levels_honors_budget_and_explicit_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos.interpolation.zarr_io as zarr_io_mod

    fake_acc = _FakeAccumulator(nlev=20, per_level_input_bytes=4096)

    def _fake_plan_worker_pool(**kwargs: Any) -> Any:
        # Simulate Rust planner picking vertical_chunk_levels=2 regardless of budget.vertical_chunk_levels
        return zarr_io_mod.WorkerPoolPlan(
            probe_source="mock",
            total_bytes=16 * 1024**3,
            available_bytes=8 * 1024**3,
            logical_cpus=8,
            num_workers=2,
            rayon_threads_per_worker=4,
            per_worker_budget_bytes=256 * 1024**2,
            estimated_total_rss_bytes=2 * (4096 + 1024 + 2 * 4096),
            vertical_chunk_levels=2,
            task_count=kwargs.get("task_count"),
            waves=None,
            oversubscribed=False,
            low_ram_clamped=False,
            env_recommendations={"RAYON_NUM_THREADS": "4"},
        )

    monkeypatch.setattr(zarr_io_mod, "plan_worker_pool", _fake_plan_worker_pool)

    # Default without override keeps planner's 2
    p0 = stream_mod.plan_vertical_chunk_levels(fake_acc)
    assert p0.vertical_chunk_levels == 2

    # Scoped resource_budget(vertical_chunk_levels=6) overrides and adjusts estimated RSS
    with resource_budget(vertical_chunk_levels=6):
        p1 = stream_mod.plan_vertical_chunk_levels(fake_acc)
    assert p1.vertical_chunk_levels == 6
    assert (
        p1.estimated_total_rss_bytes
        == p0.estimated_total_rss_bytes + 2 * (6 - 2) * 4096
    )

    # Explicit budget arg and explicit vertical_chunk_levels arg (clamped to nlev)
    p2 = stream_mod.plan_vertical_chunk_levels(
        fake_acc,
        budget=ResourceBudget(vertical_chunk_levels=7),
    )
    assert p2.vertical_chunk_levels == 7

    p3 = stream_mod.plan_vertical_chunk_levels(fake_acc, vertical_chunk_levels=99)
    assert p3.vertical_chunk_levels == 20

    with pytest.raises(ValueError, match="positive integer"):
        stream_mod.plan_vertical_chunk_levels(fake_acc, vertical_chunk_levels=0)


def test_adaptive_chunker_and_iter_ranges_apply_and_restore_scoped_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, int | None]] = []
    rust_threads: list[int | None] = [None]

    def _fake_set_rust(n: int | None) -> int | None:
        prev = rust_threads[0]
        rust_threads[0] = n
        events.append(("rust", n))
        return prev

    monkeypatch.setattr(
        "fullpos._resource_budget._set_rust_scoped_threads", _fake_set_rust
    )

    # 1. Direct AdaptiveVerticalChunker with rayon_threads_per_worker=3
    chunker = stream_mod.AdaptiveVerticalChunker(
        total_levels=8,
        per_level_bytes=1024,
        initial_chunk_levels=3,
        budget_bytes=1024 * 1024,
        rayon_threads_per_worker=3,
        probe_fn=lambda: {"process_rss_bytes": 1000, "available_bytes": 10**9},
    )
    # Prevent adapt() from hitting native rust during pure-Python test
    monkeypatch.setattr(
        chunker,
        "adapt",
        lambda mem_info=None: {"next_chunk_levels": 3, "action": "hold"},
    )

    assert active_num_threads() is None
    assert rust_threads[0] is None
    seen_ranges: list[tuple[int, int]] = []
    for ks, ke in chunker:
        assert active_num_threads() == 3
        assert rust_threads[0] == 3
        seen_ranges.append((ks, ke))
    assert seen_ranges == [(0, 3), (3, 6), (6, 8)]
    assert active_num_threads() is None
    assert rust_threads[0] is None

    # Early break restores thread scope immediately
    for _ks, _ke in chunker:
        assert active_num_threads() == 3
        assert rust_threads[0] == 3
        break
    assert active_num_threads() is None
    assert rust_threads[0] is None

    # 2. _iter_adaptive_vertical_ranges propagates plan.rayon_threads_per_worker & restores on exit
    fake_acc = _FakeAccumulator(nlev=6, per_level_input_bytes=1024)
    fake_plan = SimpleNamespace(
        vertical_chunk_levels=2,
        per_worker_budget_bytes=1024 * 1024,
        num_workers=1,
        rayon_threads_per_worker=5,
    )
    monkeypatch.setattr(
        stream_mod, "plan_vertical_chunk_levels", lambda *a, **kw: fake_plan
    )
    monkeypatch.setattr(
        stream_mod,
        "_native_sym",
        lambda name: lambda: {"process_rss_bytes": 1000, "available_bytes": 10**9},
    )
    monkeypatch.setattr(
        stream_mod,
        "adjust_vertical_chunk_levels",
        lambda cur, *a, **kw: {
            "next_chunk_levels": cur,
            "action": "hold",
            "rss_delta_bytes": 0,
            "effective_budget_bytes": 10**9,
        },
    )

    # When no outer thread scope is active, plan.rayon_threads_per_worker is applied and restored
    it_unscoped = col_mod._iter_adaptive_vertical_ranges(fake_acc, nlev=6)
    first_unscoped = next(it_unscoped)
    assert first_unscoped == (0, 2)
    assert active_num_threads() == 5
    assert rust_threads[0] == 5
    it_unscoped.close()
    assert active_num_threads() is None
    assert rust_threads[0] is None

    # Active outer resource_budget / scoped_threads must NOT be overridden
    with resource_budget(threads_per_worker=2):
        assert active_num_threads() == 2
        assert rust_threads[0] == 2
        it = col_mod._iter_adaptive_vertical_ranges(fake_acc, nlev=6)
        first = next(it)
        assert first == (0, 2)
        assert active_num_threads() == 2
        assert rust_threads[0] == 2
        it.close()
        assert active_num_threads() == 2
        assert rust_threads[0] == 2
    assert active_num_threads() is None
    assert rust_threads[0] is None


def test_auto_chunks_for_pressure_consults_budget_and_preserves_defaults() -> None:
    xr = pytest.importorskip("xarray")

    small = xr.DataArray(
        np.zeros((20, 64, 64), dtype=np.float64),
        dims=("level", "lat", "lon"),
    )
    # Default: no tight budget -> None
    assert (
        pressure_mod._auto_chunks_for_pressure(
            small, hybrid_dim="level", chunks=None, bk0=0.0
        )
        is None
    )
    assert (
        pressure_mod._auto_chunks_for_pressure(
            small, hybrid_dim="level", chunks=None, bk0=0.1
        )
        is None
    )

    # Explicit chunks always win
    explicit = {"lat": 16}
    assert (
        pressure_mod._auto_chunks_for_pressure(
            small, hybrid_dim="level", chunks=explicit, bk0=0.0
        )
        == explicit
    )

    # Tight ResourceBudget.max_mem forces chunking even on small arrays and bk0 != 0.0
    with resource_budget(max_mem="512KiB"):
        c_tight = pressure_mod._auto_chunks_for_pressure(
            small, hybrid_dim="level", chunks=None, bk0=0.25
        )
    assert c_tight is not None and "lat" in c_tight and 1 <= c_tight["lat"] < 64

    # Budget.vertical_chunk_levels < nlev tightens columns proportionally
    with resource_budget(vertical_chunk_levels=4):
        c_vcl = pressure_mod._auto_chunks_for_pressure(
            small, hybrid_dim="level", chunks=None, bk0=0.1
        )
    assert c_vcl is not None and "lat" in c_vcl and 1 <= c_vcl["lat"] < 64

    # Tight PlannerPolicy.low_ram_ceiling_bytes triggers chunking
    with resource_budget(policy=PlannerPolicy(low_ram_ceiling_bytes=256 * 1024)):
        c_pol = pressure_mod._auto_chunks_for_pressure(
            small, hybrid_dim="level", chunks=None, bk0=0.1
        )
    assert c_pol is not None and "lat" in c_pol and 1 <= c_pol["lat"] < 64

    # Large virtual shape (> 4M elements) preserves exact legacy default target cols (65_536) for bk0 == 0.0
    big_shape = (10, 500, 1000)  # 5,000,000 elements; ncol = 500_000
    big_stub = SimpleNamespace(
        size=int(np.prod(big_shape)),
        dims=("level", "lat", "lon"),
        sizes={"level": 10, "lat": 500, "lon": 1000},
        dtype=np.dtype(np.float64),
    )
    c_big_default = pressure_mod._auto_chunks_for_pressure(
        big_stub, hybrid_dim="level", chunks=None, bk0=0.0
    )
    assert c_big_default == {"lat": 65}
    assert (
        pressure_mod._auto_chunks_for_pressure(
            big_stub, hybrid_dim="level", chunks=None, bk0=0.1
        )
        is None
    )


def test_auto_stream_none_resolves_for_eager_inputs_only_when_exceeding_budget() -> (
    None
):
    xr = pytest.importorskip("xarray")

    da = xr.DataArray(
        np.zeros((16, 32, 32), dtype=np.float64), dims=("level", "lat", "lon")
    )
    # Unset budget -> monolithic fast path (should_stream=False)
    s0, _, _, _ = col_mod._resolve_vertical_streaming_plan(
        da, vdim="level", chunks=None, auto_stream=None
    )
    assert s0 is False
    assert col_mod._resolve_eager_streaming_plan(
        da.shape, axis=0, itemsize=8, chunks=None, auto_stream=None
    ) == (False, None)

    # Large budget -> monolithic fast path
    with resource_budget(max_mem="64MiB"):
        s_big, _, _, _ = col_mod._resolve_vertical_streaming_plan(
            da, vdim="level", chunks=None, auto_stream=None
        )
        assert s_big is False
        assert col_mod._resolve_eager_streaming_plan(
            da.shape, axis=0, itemsize=8, chunks=None, auto_stream=None
        ) == (False, None)

    # Tight budget (16 * 32 * 32 * 8 = 128 KiB > 80 KiB) -> engages streaming!
    with resource_budget(max_mem="96KiB"):
        s_tight, _, _, _ = col_mod._resolve_vertical_streaming_plan(
            da, vdim="level", chunks=None, auto_stream=None
        )
        assert s_tight is True
        assert col_mod._resolve_eager_streaming_plan(
            da.shape, axis=0, itemsize=8, chunks=None, auto_stream=None
        ) == (True, None)
        # Explicit auto_stream=False still disables streaming
        s_off, _, _, _ = col_mod._resolve_vertical_streaming_plan(
            da, vdim="level", chunks=None, auto_stream=False
        )
        assert s_off is False
        assert col_mod._resolve_eager_streaming_plan(
            da.shape, axis=0, itemsize=8, chunks=None, auto_stream=False
        ) == (False, None)


def test_streaming_accumulators_reject_nd_pressure_cleanly() -> None:
    p_nd = np.ones((4, 8), dtype=np.float64)
    with pytest.raises(ValueError, match="must be 1D"):
        cumsum_mod.StreamingColumnCumsumAccumulator((4, 8), axis=0, pressure=p_nd)
    with pytest.raises(ValueError, match="must be 1D"):
        vvel_mod.StreamingVerticalVelocityAccumulator((4, 8), axis=0, pressure=p_nd)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_native_plan_vertical_chunk_levels_and_scoped_threads_parity() -> None:
    from fullpos import _fullpos_rs as rs

    ak, bk = _build_hybrid_levels(16)
    ps = np.full((8,), 100_000.0, dtype=np.float64)
    acc = fp.StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps)

    low_mem = {
        "total_bytes": 2 * 1024**3,
        "available_bytes": 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
        "probe_source": "mock",
    }
    with resource_budget(vertical_chunk_levels=5, threads_per_worker=2):
        plan = fp.plan_vertical_chunk_levels(acc, mem_info_override=low_mem)
        assert plan.vertical_chunk_levels == 5
        assert plan.rayon_threads_per_worker == 2

        default_before = rs.active_rayon_threads()
        assert default_before == 2
        slices = []
        for ks, ke in col_mod._iter_adaptive_vertical_ranges(acc, nlev=16):
            slices.append((ks, ke))
            assert rs.active_rayon_threads() == 2
        assert slices[0] == (0, 5)
        assert rs.active_rayon_threads() == 2


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_eager_auto_stream_parity_across_vertical_ops(
    monkeypatch: pytest.MonkeyPatch,
    dtype: Any,
) -> None:
    xr = pytest.importorskip("xarray")

    rng = np.random.default_rng(98)
    nlev, nlat, nlon = 16, 12, 24
    ak, bk = _build_hybrid_levels(nlev)
    ps = (98_000.0 + 1_500.0 * rng.normal(size=(nlat, nlon))).astype(np.float64)
    q_np = np.abs(rng.normal(0.005, 0.002, size=(nlev, nlat, nlon))).astype(dtype)
    div_np = rng.normal(0.0, 1e-5, size=(nlev, nlat, nlon)).astype(dtype)
    v_np = rng.normal(0.0, 5.0, size=(nlev, nlat, nlon)).astype(dtype)
    p_half = ak[:, None, None] + bk[:, None, None] * ps[None, :, :]
    p_full_nd = 0.5 * (p_half[:-1] + p_half[1:])
    p_full_1d = np.linspace(10_000.0, 95_000.0, nlev, dtype=np.float64)
    p_half_1d = np.linspace(5_000.0, 100_000.0, nlev + 1, dtype=np.float64)

    q_da = xr.DataArray(q_np, dims=("level", "latitude", "longitude"))
    div_da = xr.DataArray(div_np, dims=("level", "latitude", "longitude"))
    grid = fp.regular_latlon_grid(
        latitudes=np.linspace(80.0, -80.0, nlat),
        longitudes=np.linspace(0.0, 360.0, nlon, endpoint=False),
    )

    tol = 1e-12 if dtype == np.float64 else 1e-5

    # Baselines with auto_stream=False
    ci_ref = fp.column_integral(
        q_np,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
        auto_stream=False,
    )
    cc_ref = fp.column_cumsum(
        q_np,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
        auto_stream=False,
    )
    cc_nd_ref = fp.column_cumsum(q_np, pressure=p_full_nd, axis=0, auto_stream=False)
    vv_ref = fp.vertical_velocity(
        div_np,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        level_location="half",
        axis=0,
        auto_stream=False,
    )
    vv_nd_ref = fp.vertical_velocity(
        div_np, pressure=p_full_nd, axis=0, auto_stream=False
    )
    msf_ref, ax_ref = fp.mass_streamfunction(
        v_np,
        grid=grid,
        pressure=p_full_1d,
        target_pressures=p_full_1d,
        vertical_axis=0,
        auto_stream=False,
    )

    # Track streaming engagement under tight max_mem
    stream_calls = {"ci": 0, "cc": 0, "vv": 0, "msf": 0}
    orig_iter = col_mod._iter_adaptive_vertical_ranges

    def _spy_iter(acc: Any, *args: Any, **kwargs: Any):
        name = type(acc).__name__
        if "ColumnIntegral" in name:
            stream_calls["ci"] += 1
        elif "ColumnCumsum" in name:
            stream_calls["cc"] += 1
        elif "VerticalVelocity" in name:
            stream_calls["vv"] += 1
        elif "MassStreamfunction" in name:
            stream_calls["msf"] += 1
        return orig_iter(acc, *args, **kwargs)

    monkeypatch.setattr(col_mod, "_iter_adaptive_vertical_ranges", _spy_iter)
    monkeypatch.setattr(cumsum_mod, "_iter_adaptive_vertical_ranges", _spy_iter)
    monkeypatch.setattr(vvel_mod, "_iter_adaptive_vertical_ranges", _spy_iter)
    monkeypatch.setattr(msf_mod, "_iter_adaptive_vertical_ranges", _spy_iter)

    # Disallow np.concatenate inside vertical_velocity xarray streaming to verify zero double-alloc
    monkeypatch.setattr(
        vvel_mod.np,
        "concatenate",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("unexpected concatenate in vertical_velocity")
        ),
    )

    # Tight budget smaller than 3D arrays (~18-36 KiB)
    with resource_budget(max_mem="8KiB", vertical_chunk_levels=4):
        ci_np_got = fp.column_integral(
            q_np, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0
        )
        ci_da_got = fp.column_integral(
            q_da, hybrid_coefficients=(ak, bk), surface_pressure=ps
        )
        cc_np_got = fp.column_cumsum(
            q_np, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0
        )
        cc_da_got = fp.column_cumsum(
            q_da, hybrid_coefficients=(ak, bk), surface_pressure=ps
        )
        cc_nd_got = fp.column_cumsum(q_np, pressure=p_full_nd, axis=0)
        vv_np_got = fp.vertical_velocity(
            div_np,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            level_location="half",
            axis=0,
        )
        vv_da_got = fp.vertical_velocity(
            div_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            level_location="half",
        )
        vv_nd_got = fp.vertical_velocity(div_np, pressure=p_full_nd, axis=0)
        vv_nd_da_got = fp.vertical_velocity(
            div_da,
            half_pressures=xr.DataArray(
                p_half, dims=("level_h", "latitude", "longitude")
            ),
        )
        msf_np_got, ax_got = fp.mass_streamfunction(
            v_np,
            grid=grid,
            pressure=p_full_1d,
            target_pressures=p_full_1d,
            vertical_axis=0,
        )

    assert stream_calls["ci"] >= 2
    assert stream_calls["cc"] >= 2
    assert stream_calls["vv"] >= 2
    assert stream_calls["msf"] >= 1

    np.testing.assert_allclose(ci_np_got, ci_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(ci_da_got.values, ci_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(cc_np_got, cc_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(cc_da_got.values, cc_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(cc_nd_got, cc_nd_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(vv_np_got, vv_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(vv_da_got.values, vv_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(vv_nd_got, vv_nd_ref, rtol=tol, atol=tol)
    vv_half_nd_ref = fp.vertical_velocity(
        div_np, half_pressures=p_half, axis=0, auto_stream=False
    )
    np.testing.assert_allclose(vv_nd_da_got.values, vv_half_nd_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(msf_np_got, msf_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(ax_got, ax_ref, rtol=1e-12, atol=1e-12)
    _ = p_half_1d


def test_mass_streamfunction_lazy_lnsp_and_lead_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")

    rng = np.random.default_rng(101)
    nt, nlev, nlat, nlon = 3, 8, 6, 12
    ak, bk = _build_hybrid_levels(nlev)
    lats = np.linspace(75.0, -75.0, nlat)
    lons = np.linspace(0.0, 360.0, nlon, endpoint=False)
    grid = fp.regular_latlon_grid(latitudes=lats, longitudes=lons)

    v_data = rng.normal(0.0, 4.0, size=(nt, nlev, nlat, nlon))
    sp_data = 99_000.0 + 1_200.0 * rng.normal(size=(nt, nlat, nlon))
    lnsp_data = np.log(sp_data)

    v_da = xr.DataArray(
        da_mod.from_array(v_data, chunks=(1, 4, nlat, nlon)),
        dims=("time", "level", "latitude", "longitude"),
        coords={
            "time": np.arange(nt),
            "level": np.arange(nlev),
            "latitude": lats,
            "longitude": lons,
        },
    )
    lnsp_da = xr.DataArray(
        da_mod.from_array(lnsp_data, chunks=(1, nlat, nlon)),
        dims=("time", "latitude", "longitude"),
        coords={"time": np.arange(nt), "latitude": lats, "longitude": lons},
        name="lnsp",
    )
    targets = np.array([25_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    # Horizontal chunking is rejected
    with pytest.raises(ValueError, match="horizontal dimension"):
        fp.mass_streamfunction(
            v_da,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            surface_pressure=lnsp_da,
            target_pressures=targets,
            chunks={"latitude": 2},
        )

    if _has_native_backend():
        ref = fp.mass_streamfunction(
            xr.DataArray(v_data, dims=v_da.dims, coords=v_da.coords),
            grid=grid,
            hybrid_coefficients=(ak, bk),
            surface_pressure=xr.DataArray(
                sp_data, dims=lnsp_da.dims, coords=lnsp_da.coords
            ),
            target_pressures=targets,
            auto_stream=False,
        )

    # Verify lnsp is NOT eagerly materialized on the full (nt, nlat, nlon) array before lead_chunks slicing!
    seen_ps_shapes: list[tuple[int, ...]] = []
    orig_flatten_msf = msf_mod._flatten_surface_for_msf

    def _spy_flatten(
        val: Any, lead_shape: tuple[int, ...], horiz_shape: tuple[int, ...], name: str
    ):
        if (
            name == "surface_pressure"
            and val is not None
            and getattr(val, "ndim", 0) > 1
        ):
            # Must still be lazy DataArray with sliced time=1, never full nt=3 array
            assert getattr(val, "chunks", None) is not None
            seen_ps_shapes.append(tuple(val.shape))
        return orig_flatten_msf(val, lead_shape, horiz_shape, name)

    monkeypatch.setattr(msf_mod, "_flatten_surface_for_msf", _spy_flatten)

    if _has_native_backend():
        got = fp.mass_streamfunction(
            v_da,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            surface_pressure=lnsp_da,
            target_pressures=targets,
            chunks={"time": 1, "level": 4},
        )
        assert seen_ps_shapes == [(1, nlat, nlon)] * nt
        np.testing.assert_allclose(got.values, ref.values, rtol=1e-10, atol=1e-6)
    else:
        # Pure-Python verification with mocked _run_msf_da_branch
        def _fake_branch(sub_da: Any, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
            lead_s = kw["lead_shape"]
            return np.zeros(lead_s + (targets.size, nlat), dtype=np.float64), lats

        monkeypatch.setattr(msf_mod, "_run_msf_da_branch", _fake_branch)
        got = fp.mass_streamfunction(
            v_da,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            surface_pressure=lnsp_da,
            target_pressures=targets,
            chunks={"time": 1, "level": 4},
        )
        assert seen_ps_shapes == [(1, nlat, nlon)] * nt
        assert got.shape == (nt, targets.size, nlat)


def test_resolve_leading_slab_chunks_accepts_planner_policy() -> None:
    xr = pytest.importorskip("xarray")
    from fullpos import PlannerPolicy
    from fullpos._vertical._stream_dispatch import resolve_leading_slab_chunks

    da = xr.DataArray(
        np.zeros((6, 4, 8), dtype=np.float64),
        dims=("time", "level", "grid"),
    )
    chunks = resolve_leading_slab_chunks(
        da,
        exclude_dims=("level",),
        vdim="level",
        policy=PlannerPolicy(slab_min_chunk_bytes=64, slab_target_bytes=256),
    )
    assert chunks == {"time": 1, "grid": 1} or (
        isinstance(chunks, dict) and set(chunks).issubset({"time", "grid"})
    )

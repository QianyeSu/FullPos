"""Tests for runtime configuration, planner policies, diagnostic thresholds, and FE tuning."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fullpos
from fullpos import (
    CapeBounds,
    PlannerPolicy,
    PtypeThresholds,
    RuntimeConfig,
    TropopauseConfig,
    clear_caches,
    get_runtime_config,
    reset_runtime_config,
    resource_budget,
    runtime_config,
    set_runtime_config,
)
from fullpos._resource_budget import (
    coerce_planner_policy,
    get_active_resource_budget,
)
from fullpos._runtime_config import _normalize_runtime_updates, parse_memory_size_bytes
from fullpos._vertical.config import (
    coerce_cape_bounds,
    coerce_ptype_thresholds,
    coerce_tropopause_config,
)


def _has_runtime_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs

        return hasattr(rs, "get_runtime_config") and hasattr(rs, "set_runtime_config")
    except ImportError:
        return False


_REQUIRE_RUNTIME_NATIVE = pytest.mark.skipif(
    not _has_runtime_native(),
    reason="native _fullpos_rs runtime_config/policy bindings not yet built",
)


# ---------------------------------------------------------------------------
# 1. Pure-Python lazy import, dataclass parity, coercion & validation tests
# ---------------------------------------------------------------------------


def test_lazy_import_with_runtime_and_vertical_config() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "import fullpos._runtime_config\n"
        "import fullpos._resource_budget\n"
        "import fullpos._vertical.config\n"
        "assert fullpos.RuntimeConfig is fullpos._runtime_config.RuntimeConfig\n"
        "assert fullpos.PlannerPolicy is fullpos._resource_budget.PlannerPolicy\n"
        "assert fullpos.TropopauseConfig is fullpos._vertical.config.TropopauseConfig\n"
        "assert fullpos.PtypeThresholds is fullpos._vertical.config.PtypeThresholds\n"
        "assert fullpos.CapeBounds is fullpos._vertical.config.CapeBounds\n"
        "forbidden = [\n"
        "    'numpy', 'xarray', 'pandas', 'dask', 'zarr', 'scipy',\n"
        "    'typing_extensions', 'fullpos._fullpos_rs',\n"
        "]\n"
        "loaded = [name for name in forbidden if name in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_public_hub_exports_for_configs_and_policies() -> None:
    top_names = (
        "PlannerPolicy",
        "RuntimeConfig",
        "get_runtime_config",
        "set_runtime_config",
        "reset_runtime_config",
        "runtime_config",
        "clear_caches",
        "TropopauseConfig",
        "PtypeThresholds",
        "CapeBounds",
    )
    for name in top_names:
        assert name in fullpos.__all__
        assert name in fullpos.api.__all__
        assert getattr(fullpos, name) is getattr(fullpos.api, name)

    for name in ("TropopauseConfig", "PtypeThresholds", "CapeBounds"):
        assert name in fullpos.vertical.__all__
        assert name in fullpos._vertical.__all__
        assert getattr(fullpos, name) is getattr(fullpos.vertical, name)
        assert getattr(fullpos, name) is getattr(fullpos._vertical, name)


def test_runtime_config_dataclass_fields_parsing_and_validation() -> None:
    cfg = RuntimeConfig()
    assert len(dataclasses.fields(RuntimeConfig)) == 57
    assert cfg.fourier_scratch_bytes == 384 * 1024 * 1024
    assert cfg.top_pressure_pa == pytest.approx(0.1)
    assert cfg.fe_epsilon == pytest.approx(1.0e-15)
    assert cfg.weight_prune_epsilon == pytest.approx(1.0e-10)
    assert cfg.to_dict()["spectral_plan_cache_size"] == 4
    assert cfg.replace(horizontal_plan_cache_size=16).horizontal_plan_cache_size == 16

    assert parse_memory_size_bytes("512MB") == 512 * 1024 * 1024
    assert parse_memory_size_bytes("2GiB") == 2 * 1024**3
    assert parse_memory_size_bytes(4096) == 4096

    updates = _normalize_runtime_updates(
        {"fourier_scratch_bytes": "512MB", "fe_epsilon": "auto"},
        {"vertical_tile_cols": None, "horizontal_plan_cache_size": 12},
    )
    assert updates["fourier_scratch_bytes"] == 512 * 1024 * 1024
    assert updates["fe_epsilon"] == cfg.fe_epsilon
    assert updates["vertical_tile_cols"] == cfg.vertical_tile_cols
    assert updates["horizontal_plan_cache_size"] == 12

    with pytest.raises(ValueError, match="Unknown RuntimeConfig"):
        _normalize_runtime_updates({"not_a_real_knob": 1}, {})
    with pytest.raises(ValueError, match="Unknown RuntimeConfig"):
        set_runtime_config(unknown_runtime_knob=123)
    with pytest.raises(ValueError, match="integer"):
        _normalize_runtime_updates(None, {"vertical_tile_cols": True})
    with pytest.raises(ValueError, match="finite"):
        _normalize_runtime_updates(None, {"fe_epsilon": float("nan")})
    with pytest.raises(ValueError):
        parse_memory_size_bytes("0MB")
    with pytest.raises(ValueError):
        parse_memory_size_bytes("128XB")


def test_planner_policy_coercion_aliases_and_validation() -> None:
    default_pol = PlannerPolicy()
    assert default_pol.node_headroom_ratio == pytest.approx(0.70)
    assert default_pol.low_ram_ceiling_bytes == 32 * 1024**3
    assert default_pol.ultra_low_ram_ceiling_bytes == 4 * 1024**3
    assert default_pol.worker_min_budget_bytes == 64 * 1024**2
    assert default_pol.knee_cap_bytes is None

    assert coerce_planner_policy(None) is None
    assert coerce_planner_policy("auto") == default_pol
    assert coerce_planner_policy(default_pol) is default_pol

    aliased = coerce_planner_policy(
        {
            "node_headroom_ratio": 0.9,
            "spike_ratio": 0.6,
            "grow_ratio": 0.5,
            "worker_min_budget_bytes": "128MiB",
            "knee_cap_bytes": "auto",
            "batch_coalesce_ratio": None,
        }
    )
    assert aliased is not None
    assert aliased.node_headroom_ratio == pytest.approx(0.9)
    assert aliased.spike_budget_ratio == pytest.approx(0.6)
    assert aliased.vertical_grow_ratio == pytest.approx(0.5)
    assert aliased.worker_min_budget_bytes == 128 * 1024**2
    assert aliased.knee_cap_bytes is None
    assert aliased.batch_coalesce_ratio == pytest.approx(
        default_pol.batch_coalesce_ratio
    )

    with pytest.raises(ValueError, match="Unknown PlannerPolicy"):
        coerce_planner_policy({"unknown_knob": 0.5})
    with pytest.raises(ValueError, match="Duplicate PlannerPolicy"):
        coerce_planner_policy({"spike_ratio": 0.4, "spike_budget_ratio": 0.5})
    with pytest.raises(ValueError, match="node_headroom_ratio"):
        PlannerPolicy(node_headroom_ratio=1.5)
    with pytest.raises(ValueError, match="worker_min_budget_bytes"):
        PlannerPolicy(worker_min_budget_bytes=0)
    with pytest.raises(ValueError, match="knee_cap_max_bytes"):
        PlannerPolicy(knee_cap_min_bytes=256 * 1024**2, knee_cap_max_bytes=64 * 1024**2)


def test_resource_budget_policy_scoping_and_nesting() -> None:
    pol_outer = PlannerPolicy(node_headroom_ratio=0.9, spike_budget_ratio=0.55)
    with resource_budget(max_mem="1GiB", policy=pol_outer) as b_outer:
        assert b_outer.policy == pol_outer
        cur = get_active_resource_budget()
        assert cur is not None and cur.policy == pol_outer
        with resource_budget(policy={"grow_ratio": 0.4}) as b_inner:
            assert b_inner.max_mem == "1GiB"
            assert b_inner.policy == PlannerPolicy(vertical_grow_ratio=0.4)
        cur_after = get_active_resource_budget()
        assert cur_after is not None and cur_after.policy == pol_outer
    assert get_active_resource_budget() is None


def test_vertical_config_dataclasses_coercion_and_validation() -> None:
    tc = TropopauseConfig()
    pt = PtypeThresholds()
    cb = CapeBounds()
    assert tc.wmo_lapse_rate == pytest.approx(0.002)
    assert pt.t_melt == pytest.approx(273.15)
    assert cb.t_min == pytest.approx(150.0)

    assert coerce_tropopause_config(None) is None
    assert coerce_tropopause_config("auto") == tc
    assert coerce_tropopause_config(
        {"wmo_lapse_rate": 0.003, "wmo_p_min_pa": "auto"}
    ) == TropopauseConfig(wmo_lapse_rate=0.003)

    assert coerce_ptype_thresholds(None) is None
    assert coerce_ptype_thresholds("auto") == pt
    assert coerce_ptype_thresholds(
        {"t_melt": 274.0, "pa_complete_melt": None}
    ) == PtypeThresholds(t_melt=274.0)

    assert coerce_cape_bounds(None) is None
    assert coerce_cape_bounds("auto") == cb
    assert coerce_cape_bounds({"t_min": 180.0, "min_deriv": "auto"}) == CapeBounds(
        t_min=180.0
    )

    with pytest.raises(ValueError, match="Unknown TropopauseConfig"):
        coerce_tropopause_config({"bad_field": 1.0})
    with pytest.raises(ValueError, match="Unknown PtypeThresholds"):
        coerce_ptype_thresholds({"bad_field": 1.0})
    with pytest.raises(ValueError, match="Unknown CapeBounds"):
        coerce_cape_bounds({"bad_field": 1.0})
    with pytest.raises(ValueError):
        TropopauseConfig(wmo_p_min_pa=60000.0, wmo_p_max_pa=50000.0)
    with pytest.raises(ValueError):
        PtypeThresholds(t_melt=0.0)
    with pytest.raises(ValueError):
        CapeBounds(t_min=450.0, t_max=400.0)


# ---------------------------------------------------------------------------
# 2. Native RuntimeConfig, cache shrinking, PlannerPolicy & diagnostic tests
# ---------------------------------------------------------------------------


@_REQUIRE_RUNTIME_NATIVE
def test_runtime_config_roundtrip_auto_reset_and_context_nesting() -> None:
    orig = get_runtime_config()
    try:
        reset_cfg = reset_runtime_config()
        assert reset_cfg == RuntimeConfig()

        updated = set_runtime_config(
            fourier_scratch_bytes="512MB",
            horizontal_plan_cache_size=2,
            fe_epsilon=1.0e-11,
        )
        assert updated.fourier_scratch_bytes == 512 * 1024 * 1024
        assert updated.horizontal_plan_cache_size == 2
        assert updated.fe_epsilon == pytest.approx(1.0e-11)
        assert get_runtime_config() == updated

        auto_reset = set_runtime_config(fourier_scratch_bytes="auto", fe_epsilon=None)
        assert auto_reset.fourier_scratch_bytes == RuntimeConfig().fourier_scratch_bytes
        assert auto_reset.fe_epsilon == pytest.approx(RuntimeConfig().fe_epsilon)
        assert auto_reset.horizontal_plan_cache_size == 2

        with pytest.raises(RuntimeError, match="boom"):
            with runtime_config(
                horizontal_plan_cache_size=1, spectral_plan_cache_size=1
            ) as outer:
                assert outer.horizontal_plan_cache_size == 1
                with runtime_config(horizontal_plan_cache_size=3) as inner:
                    assert inner.horizontal_plan_cache_size == 3
                    assert get_runtime_config().horizontal_plan_cache_size == 3
                assert get_runtime_config().horizontal_plan_cache_size == 1
                raise RuntimeError("boom")
        assert get_runtime_config().horizontal_plan_cache_size == 2

        clear_caches(include_thread_pools=False)
        clear_caches(include_thread_pools=True)
    finally:
        set_runtime_config(orig)


@_REQUIRE_RUNTIME_NATIVE
def test_runtime_config_cache_limit_shrinking_and_regrid() -> None:
    from fullpos import regrid_values
    from fullpos.grids import regular_latlon_grid

    src = regular_latlon_grid(lat_step=30.0, lon_step=30.0)
    tgt1 = regular_latlon_grid(lat_step=45.0, lon_step=45.0)
    tgt2 = regular_latlon_grid(lat_step=60.0, lon_step=60.0)
    data = np.ones((src.nlat, src.nlon), dtype=np.float64)

    with runtime_config(horizontal_plan_cache_size=1, spectral_plan_cache_size=1):
        out1 = regrid_values(data, source_grid=src, target_grid=tgt1, method="bilinear")
        out2 = regrid_values(data, source_grid=src, target_grid=tgt2, method="bilinear")
        assert out1.shape == (tgt1.nlat, tgt1.nlon)
        assert out2.shape == (tgt2.nlat, tgt2.nlon)
        clear_caches(include_thread_pools=True)


@_REQUIRE_RUNTIME_NATIVE
def test_planner_policy_with_worker_pool_streaming_chunker_and_accessors() -> None:
    xr = pytest.importorskip("xarray")
    import fullpos._fullpos_rs as rs
    from fullpos import (
        AdaptiveVerticalChunker,
        StreamingColumnIntegralAccumulator,
        adjust_vertical_chunk_levels,
        plan_stream_regrid,
        plan_worker_pool,
        regrid_zarr,
        stream_regrid,
    )
    from fullpos.grids import regular_latlon_grid

    fullpos.register_xarray_accessor()
    mib = 1024 * 1024
    gib = 1024 * mib
    mem_sample = {
        "total_bytes": 64 * gib,
        "available_bytes": 40 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
        "probe_source": "test_override",
    }

    pol = PlannerPolicy(
        node_headroom_ratio=0.9, spike_budget_ratio=0.6, vertical_grow_ratio=0.45
    )
    wp_default = plan_worker_pool(
        task_count=4,
        total_levels=16,
        per_level_bytes=64 * mib,
        mem_info_override=mem_sample,
    )
    wp_custom = plan_worker_pool(
        task_count=4,
        total_levels=16,
        per_level_bytes=64 * mib,
        mem_info_override=mem_sample,
        policy={"node_headroom_ratio": 0.9, "spike_ratio": 0.6, "grow_ratio": 0.45},
    )
    assert wp_custom.policy == pol
    assert wp_custom.per_worker_budget_bytes >= wp_default.per_worker_budget_bytes

    with resource_budget(policy=pol):
        wp_scoped = plan_worker_pool(
            task_count=4,
            total_levels=16,
            per_level_bytes=64 * mib,
            mem_info_override=mem_sample,
        )
        assert wp_scoped.policy == pol

    adj_batch = rs.adjust_batch_window(
        [4],
        [1],
        [16],
        100 * mib,
        118 * mib,
        64 * mib,
        16 * mib,
        4 * mib,
        True,
        policy={"high_watermark_ratio": 0.95, "spike_multiplier": 3.0},
    )
    assert "action" in adj_batch

    adj_vert = adjust_vertical_chunk_levels(
        8,
        32,
        budget_bytes=100 * mib,
        per_level_bytes=8 * mib,
        baseline_rss_bytes=100 * mib,
        current_rss_bytes=185 * mib,
        available_bytes=200 * mib,
        policy={"high_watermark_ratio": 0.95},
    )
    assert "next_chunk_levels" in adj_vert

    ak = np.linspace(0.0, 0.0, 9, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    ps = np.full(16, 100000.0, dtype=np.float64)
    acc = StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps)
    chunker = AdaptiveVerticalChunker.from_accumulator(
        acc,
        mem_info_override=mem_sample,
        policy={"vertical_grow_ratio": 0.45},
    )
    assert chunker.policy == PlannerPolicy(vertical_grow_ratio=0.45)
    assert (
        chunker.adapt({"process_rss_bytes": 256 * mib, "available_bytes": 40 * gib})[
            "next_chunk_levels"
        ]
        >= 1
    )

    src_grid = regular_latlon_grid(lat_step=30.0, lon_step=30.0)
    tgt_grid = regular_latlon_grid(lat_step=45.0, lon_step=45.0)
    lats = np.linspace(90.0, -90.0, src_grid.nlat)
    lons = np.linspace(0.0, 360.0, src_grid.nlon, endpoint=False)
    arr = np.ones((3, src_grid.nlat, src_grid.nlon), dtype=np.float64)
    da = xr.DataArray(
        arr,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1, 2], "latitude": lats, "longitude": lons},
        name="t",
    )
    ds = xr.Dataset({"t": da})

    sp = plan_stream_regrid(ds, target_grid=tgt_grid, source_grid=src_grid, policy=pol)
    assert sp.policy == pol
    out_da = stream_regrid(
        da,
        target_grid=tgt_grid,
        source_grid=src_grid,
        policy={"node_headroom_ratio": 0.9},
    )
    assert out_da.shape == (3, tgt_grid.nlat, tgt_grid.nlon)
    assert da.fp.plan_worker_pool(policy=pol).policy == pol
    assert (
        da.fp.plan_stream_regrid(
            target_grid=tgt_grid, source_grid=src_grid, policy=pol
        ).policy
        == pol
    )
    assert da.fp.stream_regrid(
        target_grid=tgt_grid, source_grid=src_grid, policy=pol
    ).shape == (3, tgt_grid.nlat, tgt_grid.nlon)
    assert ds.fp.plan_worker_pool(policy=pol).policy == pol
    assert (
        ds.fp.plan_stream_regrid(
            target_grid=tgt_grid, source_grid=src_grid, policy=pol
        ).policy
        == pol
    )
    assert "t" in ds.fp.stream_regrid(
        target_grid=tgt_grid, source_grid=src_grid, policy=pol
    )

    with pytest.raises(ValueError, match="target_store"):
        regrid_zarr(ds, None, target_grid=tgt_grid, source_grid=src_grid, policy=pol)


@_REQUIRE_RUNTIME_NATIVE
def test_thermodynamic_constants_top_pressure_and_vertical_knobs() -> None:
    xr = pytest.importorskip("xarray")
    from fullpos import (
        StreamingPrecipitationTypeAccumulator,
        StreamingTropopauseAccumulator,
        ThermodynamicConstants,
        diagnose_cape_cin,
        diagnose_precipitation_type,
        diagnose_srh,
        diagnose_tropopause,
        diagnose_wind_gust,
    )

    tc_default = ThermodynamicConstants()
    assert tc_default.top_pressure == pytest.approx(0.1)
    tc_custom = ThermodynamicConstants(top_pressure=1.0)
    assert tc_custom.top_pressure == pytest.approx(1.0)
    assert not tc_custom.is_default
    assert tc_default.replace(top_pressure=2.5).top_pressure == pytest.approx(2.5)

    p_1d = np.array(
        [10000.0, 20000.0, 30000.0, 50000.0, 70000.0, 85000.0, 100000.0],
        dtype=np.float64,
    )
    t_col = np.array(
        [215.0, 215.0, 222.0, 250.0, 270.0, 282.0, 294.0], dtype=np.float64
    )
    q_col = np.array(
        [3.0e-6, 5.0e-6, 2.0e-5, 5.0e-4, 2.0e-3, 6.0e-3, 1.2e-2], dtype=np.float64
    )
    t_3d = np.broadcast_to(t_col[:, None, None], (7, 2, 2)).copy()
    q_3d = np.broadcast_to(q_col[:, None, None], (7, 2, 2)).copy()
    coords = {"pressure": ("pressure", p_1d, {"units": "Pa"}), "y": [0, 1], "x": [0, 1]}
    t_da = xr.DataArray(t_3d, dims=("pressure", "y", "x"), coords=coords)
    q_da = xr.DataArray(q_3d, dims=("pressure", "y", "x"), coords=coords)

    trop = diagnose_tropopause(
        t_da,
        method="wmo",
        config=TropopauseConfig(wmo_lapse_rate=0.0025, wmo_p_min_pa=6000.0),
    )
    assert "pressure" in trop

    with runtime_config(cape_t_min=160.0):
        cape_rc = diagnose_cape_cin(t_da, q_da, bounds=None)
        assert "cape" in cape_rc
    cape_explicit = diagnose_cape_cin(t_da, q_da, bounds=CapeBounds(t_min=155.0))
    assert "cape" in cape_explicit

    # SRH with custom storm_deviation (Bunkers mode)
    z_col = (
        np.array(
            [15000.0, 12000.0, 9000.0, 5500.0, 3000.0, 1500.0, 100.0], dtype=np.float64
        )
        * 9.80665
    )
    u_col = np.array([30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 2.0], dtype=np.float64)
    v_col = np.array([5.0, 8.0, 12.0, 14.0, 12.0, 8.0, 3.0], dtype=np.float64)
    u_da = xr.DataArray(
        np.broadcast_to(u_col[:, None, None], (7, 2, 2)).copy(),
        dims=("pressure", "y", "x"),
        coords=coords,
    )
    v_da = xr.DataArray(
        np.broadcast_to(v_col[:, None, None], (7, 2, 2)).copy(),
        dims=("pressure", "y", "x"),
        coords=coords,
    )
    phi_da = xr.DataArray(
        np.broadcast_to(z_col[:, None, None], (7, 2, 2)).copy(),
        dims=("pressure", "y", "x"),
        coords=coords,
    )
    orog_da = xr.DataArray(np.zeros((2, 2), dtype=np.float64), dims=("y", "x"))
    p_3d_da = xr.DataArray(
        np.broadcast_to(p_1d[:, None, None], (7, 2, 2)).copy(),
        dims=("pressure", "y", "x"),
        coords=coords,
    )
    srh_res = diagnose_srh(
        u_da,
        v_da,
        orography_geopotential=orog_da,
        geopotential=phi_da,
        pressure=p_3d_da,
        storm_motion="bunkers_right",
        storm_deviation=9.0,
    )
    assert "srh" in srh_res

    # Wind gust with custom von_karman
    u10 = np.full((2, 2), 8.0, dtype=np.float64)
    v10 = np.full((2, 2), 4.0, dtype=np.float64)
    gust = diagnose_wind_gust(u10, v10, von_karman=0.42)
    assert gust.shape == (2, 2)

    # Precipitation type with custom PtypeThresholds on both DataArray and Dataset
    t_cold_da = xr.DataArray(
        np.full((7, 2, 2), 273.5, dtype=np.float64),
        dims=("pressure", "y", "x"),
        coords=coords,
    )
    precip_da = xr.DataArray(np.full((2, 2), 1e-4, dtype=np.float64), dims=("y", "x"))
    ptype_rain = diagnose_precipitation_type(
        t_cold_da,
        precip=precip_da,
        use_wet_bulb=False,
        thresholds={"t_melt": 272.0},
    )
    ptype_snow = diagnose_precipitation_type(
        t_cold_da,
        precip=precip_da,
        use_wet_bulb=False,
        thresholds={"t_melt": 276.0},
    )
    assert ptype_rain.shape == (2, 2)
    assert not np.array_equal(ptype_rain.values, ptype_snow.values)

    ds_ptype = xr.Dataset({"t": t_cold_da, "tp": precip_da})
    ptype_ds_snow = diagnose_precipitation_type(
        ds_ptype,
        use_wet_bulb=False,
        thresholds={"t_melt": 276.0},
    )
    assert np.array_equal(ptype_ds_snow.values, ptype_snow.values)

    with pytest.raises(TypeError):
        fullpos.vertical.diagnose_cloud_base(
            np.zeros((7, 2, 2)),
            pressure=p_1d,
            thresholds={"t_melt": 273.15},  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        fullpos.vertical.diagnose_freezing_level(
            np.full((7, 2, 2), 273.5),
            pressure=p_1d,
            thresholds={"t_melt": 273.15},  # type: ignore[call-arg]
        )

    # Streaming accumulators with lapse_rate / t_melt / warm_nose_offset
    ak = np.linspace(0.0, 0.0, 8, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, 8, dtype=np.float64)
    ps = np.full(4, 100000.0, dtype=np.float64)
    trop_acc = StreamingTropopauseAccumulator.hybrid(ak, bk, ps, lapse_rate=0.0025)
    assert trop_acc.ncol == 4
    ptype_acc = StreamingPrecipitationTypeAccumulator.hybrid(
        ak, bk, ps, t_melt=273.65, warm_nose_offset=2.5
    )
    assert ptype_acc.ncol == 4


@_REQUIRE_RUNTIME_NATIVE
def test_fe_interpolate_tunable_epsilon_and_newton_iters() -> None:
    from fullpos import fe_interpolate
    from fullpos.grids import regular_latlon_grid

    src_lats = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    src_lons = np.array([0.0, 10.0, 0.0, 10.0], dtype=np.float64)
    triangles = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
    vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    tgt = regular_latlon_grid(lat_step=90.0, lon_step=90.0)

    out = fe_interpolate(
        vals,
        source_lats=src_lats,
        source_lons=src_lons,
        triangles=triangles,
        target_grid=tgt,
        epsilon=1.0e-12,
        max_epsilon_attempts=6,
        quad_newton_max_iters=8,
    )
    assert out.shape == (tgt.nlat, tgt.nlon)


def _mp_worker_regrid_task(
    task: tuple[np.ndarray, int | None, bool],
) -> tuple[int, np.ndarray]:
    from fullpos import active_rayon_threads, clear_caches, regrid_values
    from fullpos.grids import regular_latlon_grid

    arr, num_threads, clear_first = task
    if clear_first:
        clear_caches(include_thread_pools=True)
    src = regular_latlon_grid(lat_step=5.0, lon_step=5.0)
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    out = regrid_values(
        arr,
        source_grid=src,
        target_grid=tgt,
        method="bilinear",
        num_threads=num_threads,
    )
    if num_threads is not None:
        with fullpos.scoped_threads(num_threads):
            seen = active_rayon_threads()
    else:
        seen = active_rayon_threads()
    return seen, out


@_REQUIRE_RUNTIME_NATIVE
def test_multiprocessing_fork_and_spawn_post_rayon_safety() -> None:
    from fullpos import regrid_values
    from fullpos.grids import regular_latlon_grid

    src = regular_latlon_grid(lat_step=5.0, lon_step=5.0)
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    rng = np.random.default_rng(17)
    arr = rng.normal(size=(8, src.nlat, src.nlon)).astype(np.float64)

    # Warm parent process across 1-thread, multi-thread, and default Rayon paths before forking.
    ref_1 = regrid_values(
        arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=1
    )
    ref_2 = regrid_values(
        arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=2
    )
    ref_def = regrid_values(
        arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=None
    )
    np.testing.assert_array_equal(ref_1, ref_def)
    np.testing.assert_array_equal(ref_2, ref_def)

    # 1. Spawn worker pool with hard timeouts and bit-exact parity.
    spawn_ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=2, mp_context=spawn_ctx
    ) as pool:
        futs = [
            pool.submit(_mp_worker_regrid_task, (arr, nt, True)) for nt in (1, None, 2)
        ]
        for nt, fut in zip((1, None, 2), futs, strict=True):
            seen, got = fut.result(timeout=20)
            if nt is not None:
                assert seen == nt
            else:
                assert seen >= 1
            np.testing.assert_array_equal(got, ref_def)

    # 2. Pre-Rayon fork & post-Rayon fork in isolated subprocesses with hard timeouts.
    if "fork" in mp.get_all_start_methods():
        for warm_parent in (False, True):
            script = f"""
import concurrent.futures
import multiprocessing as mp
import numpy as np
import fullpos
from fullpos import active_rayon_threads, clear_caches, regrid_values, scoped_threads
from fullpos.grids import regular_latlon_grid

def _run_child(nt, clear_first):
    if clear_first:
        clear_caches(include_thread_pools=True)
    src = regular_latlon_grid(lat_step=5.0, lon_step=5.0)
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    rng = np.random.default_rng(17)
    arr = rng.normal(size=(8, src.nlat, src.nlon)).astype(np.float64)
    out = regrid_values(arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=nt)
    if nt is not None:
        with scoped_threads(nt):
            seen = active_rayon_threads()
    else:
        seen = active_rayon_threads()
    return seen, out

src = regular_latlon_grid(lat_step=5.0, lon_step=5.0)
tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
rng = np.random.default_rng(17)
arr = rng.normal(size=(8, src.nlat, src.nlon)).astype(np.float64)

if {warm_parent!r}:
    _ = regrid_values(arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=1)
    _ = regrid_values(arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=2)
    _ = regrid_values(arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=None)

ctx = mp.get_context("fork")
with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
    for nt, clear_first in ((1, False), (None, False), (2, True), (None, True)):
        fut = pool.submit(_run_child, nt, clear_first)
        seen, got = fut.result(timeout=20)
        if nt is not None:
            assert seen == nt, f"expected {{nt}}, got {{seen}}"
        else:
            assert seen >= 1
        ref = regrid_values(arr, source_grid=src, target_grid=tgt, method="bilinear", num_threads=nt)
        np.testing.assert_array_equal(got, ref)
"""
            sub_env = os.environ.copy()
            pkg_root = str(Path(fullpos.__file__).resolve().parents[1])
            existing_pp = sub_env.get("PYTHONPATH", "")
            sub_env["PYTHONPATH"] = (
                f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                capture_output=True,
                env=sub_env,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 0, (
                f"fork test (warm_parent={warm_parent}) failed:\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )

        # Also exercise direct in-process post-Rayon fork pool in the active pytest process.
        fork_ctx = mp.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=2, mp_context=fork_ctx
        ) as pool:
            futs = [
                pool.submit(_mp_worker_regrid_task, (arr, nt, clear_first))
                for nt, clear_first in ((1, False), (None, False), (2, True))
            ]
            for (nt, _), fut in zip(
                ((1, False), (None, False), (2, True)), futs, strict=True
            ):
                seen, got = fut.result(timeout=20)
                if nt is not None:
                    assert seen == nt
                else:
                    assert seen >= 1
                np.testing.assert_array_equal(got, ref_def)

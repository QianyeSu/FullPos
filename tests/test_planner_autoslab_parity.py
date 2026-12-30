"""Regression tests for Track D (Issue #374): in-RAM auto-slabbing bypass, pp_chain, and parity."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
import fullpos.physics as fpp
from fullpos._resource_budget import (
    DataFootprint,
    HardwareSnapshot,
    OperatorCostProfile,
    PlannerPolicy,
    plan_dynamic_batch_size,
    resolve_slab_chunk_size,
    resource_budget,
)
from fullpos._vertical._stream_dispatch import (
    resolve_column_slab_size,
    resolve_interp_streaming_plan,
)

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

F320_COLS = 640 * 1280  # 819,200 cols (~428 MiB for 137L f32)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "FULLPOS_MIN_CHUNK_BYTES",
        "FULLPOS_SLAB_TARGET_BYTES",
        "FULLPOS_SLAB_LEVELS",
        "FULLPOS_MAX_MEM_BYTES",
        "FULLPOS_NUM_THREADS",
        "SKYBORN_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)


def _make_hw(avail_gib: float) -> HardwareSnapshot:
    avail = int(avail_gib * GIB)
    return HardwareSnapshot(
        total_bytes=max(avail, 64 * GIB),
        available_bytes=avail,
        process_rss_bytes=256 * MIB,
        cpu_count=52,
        num_workers=1,
        per_worker_available_bytes=int(avail * 0.70),
        source="mock_hw",
    )


def test_high_ram_f320_vertical_and_column_operators_stay_monolithic() -> None:
    hw_high = _make_hw(360.0)
    op = OperatorCostProfile(
        name="ocean_vertical_interpolate_depth_linear",
        fixed_table_bytes=F320_COLS * 8,
        scratch_bytes_per_unit=F320_COLS * 4 * 2,
        output_state_bytes=F320_COLS * (8 * 9 + 40),
        optimal_min_batch=1,
        optimal_max_batch=137,
        batch_axis_kind="level",
    )
    eff_k = resolve_slab_chunk_size(
        137,
        F320_COLS,
        4,
        n_active_fields=2,
        chunk_size="auto",
        operator=op,
        hardware=hw_high,
    )
    assert eff_k == 137

    # verderfe(..., chunks=None) must resolve to full ncol on high-RAM hosts.
    vfe_cols = resolve_column_slab_size(
        F320_COLS,
        138,
        4,
        name="vfe_verderfe",
        n_fields=3,
        fixed_table_bytes=(138 + 137) * 8,
        scratch_per_col_bytes=138 * 16 + 137 * 8,
        output_state_bytes=0,
        chunk_size=None,
    )
    assert vfe_cols == F320_COLS

    vfe_auto_cols = resolve_column_slab_size(
        F320_COLS,
        138,
        4,
        name="vfe_verderfe",
        n_fields=3,
        fixed_table_bytes=(138 + 137) * 8,
        scratch_per_col_bytes=138 * 16 + 137 * 8,
        output_state_bytes=0,
        chunk_size="auto",
    )
    assert vfe_auto_cols > 64

    with resource_budget(max_mem="4 GiB"):
        vfe_4g_cols = resolve_column_slab_size(
            F320_COLS,
            138,
            4,
            name="vfe_verderfe",
            n_fields=3,
            fixed_table_bytes=(138 + 137) * 8,
            scratch_per_col_bytes=138 * 16 + 137 * 8,
            output_state_bytes=0,
            chunk_size="auto",
        )
        assert vfe_4g_cols > 64


def test_tight_budget_env_dask_policy_and_low_ram_slab_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hw_high = _make_hw(360.0)
    hw_low = _make_hw(2.0)
    op = OperatorCostProfile(
        name="ocean_vertical_interpolate_depth_linear",
        fixed_table_bytes=F320_COLS * 8,
        scratch_bytes_per_unit=F320_COLS * 4 * 2,
        output_state_bytes=F320_COLS * (8 * 9 + 40),
        optimal_min_batch=1,
        optimal_max_batch=137,
        batch_axis_kind="level",
    )
    data = DataFootprint(
        n_units=137, cols_per_unit=F320_COLS, itemsize=4, n_active_fields=2
    )

    # Low-RAM host must still slab (including large fixed_table_bytes).
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_low) < 137
    op_big_table = OperatorCostProfile(
        name="big_table_op",
        fixed_table_bytes=1500 * MIB,
        scratch_bytes_per_unit=F320_COLS * 4,
        output_state_bytes=0,
        optimal_min_batch=1,
        optimal_max_batch=137,
        batch_axis_kind="level",
    )
    assert plan_dynamic_batch_size(data, operator=op_big_table, hardware=hw_low) < 137

    # Explicit tight ResourceBudget knobs must still slab even on 360 GiB RAM.
    with resource_budget(max_mem="1GiB"):
        assert plan_dynamic_batch_size(data, operator=op, hardware=hw_high) < 137
    with resource_budget(slab_budget_fraction=0.01):
        assert plan_dynamic_batch_size(data, operator=op, hardware=hw_high) < 137
    with resource_budget(slab_min_levels=2, slab_max_levels=32):
        assert plan_dynamic_batch_size(data, operator=op, hardware=hw_high) <= 32

    # Custom PlannerPolicy must still be honored.
    custom_policy = PlannerPolicy(slab_target_bytes=64 * MIB, slab_max_levels=16)
    assert (
        plan_dynamic_batch_size(
            data, operator=op, policy=custom_policy, hardware=hw_high
        )
        <= 16
    )

    # Explicit storage_chunk_levels (Dask/Zarr) must still slab.
    assert (
        resolve_slab_chunk_size(
            137,
            F320_COLS,
            4,
            n_active_fields=2,
            operator=op,
            storage_chunk_levels=16,
            hardware=hw_high,
        )
        < 137
    )

    # Explicit int chunk_size overrides everything.
    assert (
        resolve_slab_chunk_size(
            137,
            F320_COLS,
            4,
            n_active_fields=2,
            chunk_size=12,
            operator=op,
            hardware=hw_high,
        )
        == 12
    )

    # Env overrides: FULLPOS_MIN_CHUNK_BYTES, FULLPOS_SLAB_LEVELS, FULLPOS_MAX_MEM_BYTES="auto".
    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "64MiB")
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_high) < 137
    monkeypatch.delenv("FULLPOS_MIN_CHUNK_BYTES")

    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "10")
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_high) == 10
    point_op = OperatorCostProfile(
        name="point_test",
        scratch_bytes_per_unit=137 * 16,
        output_state_bytes=0,
        optimal_min_batch=1,
        optimal_max_batch=F320_COLS,
        batch_axis_kind="point",
    )
    point_data = DataFootprint(
        n_units=F320_COLS, cols_per_unit=137, itemsize=4, n_active_fields=2
    )
    assert (
        plan_dynamic_batch_size(point_data, operator=point_op, hardware=hw_high)
        == F320_COLS
    )
    monkeypatch.delenv("FULLPOS_SLAB_LEVELS")

    monkeypatch.setenv("FULLPOS_MAX_MEM_BYTES", "auto")
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_high) == 137


def test_vertical_interp_pressure_single_slab_and_small_nlev() -> None:
    xr = pytest.importorskip("xarray")
    # Virtual large F320-like stub: auto_stream=False and auto_stream=None avoid 13-slab split.
    nlev, nlat, nlon = 137, 640, 1280
    stub = type(
        "_Stub",
        (),
        {
            "size": nlev * nlat * nlon,
            "dims": ("lev", "lat", "lon"),
            "sizes": {"lev": nlev, "lat": nlat, "lon": nlon},
            "dtype": np.dtype(np.float32),
            "chunks": None,
        },
    )()
    plan_off = resolve_interp_streaming_plan(
        stub, vdim="lev", chunks=None, auto_stream=False, nout=8, bk0=0.0
    )
    assert plan_off.should_stream is False
    assert plan_off.lead_chunks is None

    plan_auto = resolve_interp_streaming_plan(
        stub, vdim="lev", chunks=None, auto_stream=None, nout=8, bk0=0.0
    )
    if plan_auto.planned_chunk_levels >= nlev and not plan_auto.should_stream:
        assert plan_auto.lead_chunks is None

    # Small nlev=2, nout=1, large ncol=16384 must not panic in pp_chunk_cols.
    ncol_lat, ncol_lon = 128, 128
    ak = np.array([0.0, 10_000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 1.0], dtype=np.float64)
    t_small = xr.DataArray(
        np.full((2, ncol_lat, ncol_lon), 260.0, dtype=np.float32),
        dims=("lev", "lat", "lon"),
        name="t",
    )
    sp_small = xr.DataArray(
        np.full((ncol_lat, ncol_lon), 101_325.0, dtype=np.float64),
        dims=("lat", "lon"),
    )
    out = fp.vertical_interpolate(
        t_small,
        target="pressure",
        levels=np.array([50_000.0], dtype=np.float64),
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_small,
        auto_stream=False,
        num_threads=4,
    )
    assert np.all(np.isfinite(out.values))


def test_autoslab_vs_monolithic_and_force_stream_parity_f32() -> None:
    rng = np.random.default_rng(374)
    nlev, nlat, nlon = 16, 12, 16
    temp = rng.uniform(240.0, 300.0, size=(nlev, nlat, nlon)).astype(np.float32)
    pres = np.broadcast_to(
        np.linspace(1000.0, 100_000.0, nlev, dtype=np.float32)[:, None, None],
        (nlev, nlat, nlon),
    ).copy()
    q = rng.uniform(0.0, 0.02, size=(nlev, nlat, nlon)).astype(np.float32)
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    sp = np.full((nlat, nlon), 101_325.0, dtype=np.float64)

    # 1. ocean_vertical_interpolate
    src_z = np.linspace(5.0, 4000.0, nlev, dtype=np.float64)
    tgt_z = np.linspace(10.0, 3500.0, 6, dtype=np.float64)
    o_none = fp.ocean_vertical_interpolate(
        np.moveaxis(temp, 0, -1),
        target="depth",
        source_depth=src_z,
        levels=tgt_z,
        chunk_size=None,
    )
    o_auto = fp.ocean_vertical_interpolate(
        np.moveaxis(temp, 0, -1),
        target="depth",
        source_depth=src_z,
        levels=tgt_z,
        chunk_size="auto",
    )
    np.testing.assert_allclose(o_auto, o_none, rtol=1e-6, atol=1e-6, equal_nan=True)

    # 2. vertical_conservative_remap (auto_stream=None monolithic vs False vs True force-stream)
    tgt_p = np.linspace(100.0, 101_325.0, 9, dtype=np.float64)
    c_false = fp.vertical_conservative_remap(
        q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        target_half_pressures=tgt_p,
        axis=0,
        auto_stream=False,
    )
    c_none = fp.vertical_conservative_remap(
        q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        target_half_pressures=tgt_p,
        axis=0,
        auto_stream=None,
    )
    c_true = fp.vertical_conservative_remap(
        q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        target_half_pressures=tgt_p,
        axis=0,
        auto_stream=True,
    )
    np.testing.assert_allclose(c_none, c_false, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(c_true, c_false, rtol=1e-6, atol=1e-6, equal_nan=True)

    # 3. column_cumsum (auto_stream=None vs False vs True)
    cs_false = fp.column_cumsum(
        q, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=0, auto_stream=False
    )
    cs_none = fp.column_cumsum(
        q, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=0, auto_stream=None
    )
    cs_true = fp.column_cumsum(
        q, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=0, auto_stream=True
    )
    np.testing.assert_allclose(cs_none, cs_false, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(cs_true, cs_false, rtol=1e-6, atol=1e-6, equal_nan=True)

    # 4. diagnose_satur
    s_none = fpp.diagnose_satur(pres, temp, chunks=nlev)
    s_auto = fpp.diagnose_satur(pres, temp, chunks="auto")
    np.testing.assert_allclose(s_auto, s_none, rtol=1e-6, atol=1e-6, equal_nan=True)

    # 5. vertical_interpolate target="pressure"
    lv = np.array([10_000.0, 50_000.0, 85_000.0, 100_000.0], dtype=np.float64)
    xr = pytest.importorskip("xarray")
    t_da = xr.DataArray(temp, dims=("lev", "lat", "lon"), name="t")
    sp_da = xr.DataArray(sp, dims=("lat", "lon"), name="sp")
    p_1 = fp.vertical_interpolate(
        t_da,
        target="pressure",
        levels=lv,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_da,
        auto_stream=False,
        num_threads=1,
    )
    p_4 = fp.vertical_interpolate(
        t_da,
        target="pressure",
        levels=lv,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_da,
        auto_stream=False,
        num_threads=4,
    )
    np.testing.assert_allclose(
        p_4.values, p_1.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

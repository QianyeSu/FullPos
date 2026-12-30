"""Regression and parity tests for vertical streaming & Python wrapper bug fixes (#194, #229, #234, #252, #282)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._vertical.column_cumsum import (
    StreamingColumnCumsumAccumulator,
    column_cumsum,
)
from fullpos._vertical.hybrid_dynamics import (
    StreamingColumnTracerAccumulator,
    diagnose_geopotential_gradient,
    diagnose_gpcty,
    diagnose_gpgrxyb,
    diagnose_gphpre_extended,
    diagnose_gppwc,
    diagnose_gptco3,
    diagnose_pressure_gradient_force,
)
from fullpos._vertical.streaming import (
    StreamingBudgetAccumulator,
    StreamingColumnIntegralAccumulator,
    StreamingConservativeRemapAccumulator,
    StreamingOceanVerticalAccumulator,
    _reshape_chunk_Preserve_dtype,
)
from fullpos._vertical.vertical_velocity import (
    StreamingVerticalVelocityAccumulator,
    vertical_velocity,
)


def _hybrid_4lvl() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array([0.0, 15000.0, 25000.0, 15000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    return ak, bk


def _pressure_grid_4lvl() -> tuple[np.ndarray, np.ndarray]:
    p_full = np.array([20000.0, 50000.0, 75000.0, 95000.0], dtype=np.float64)
    p_half = np.array([5000.0, 35000.0, 62500.0, 85000.0, 105000.0], dtype=np.float64)
    return p_full, p_half


# ---------------------------------------------------------------------------
# #194 & #234: _reshape_chunk_Preserve_dtype & streaming accumulators layouts
# ---------------------------------------------------------------------------


def test_reshape_chunk_honors_explicit_vertical_axis_on_square_and_3d() -> None:
    """#234: explicit vertical_axis=0 or 2/-1 must never be overridden by fast-path shapes."""
    x2 = np.arange(16.0, dtype=np.float64).reshape(4, 4)
    out2 = _reshape_chunk_Preserve_dtype(x2, ncol=4, expected_levels=4, vertical_axis=0)
    assert out2.shape == (1, 4, 4)
    np.testing.assert_array_equal(out2[0], x2)

    out2_last = _reshape_chunk_Preserve_dtype(
        x2, ncol=4, expected_levels=4, vertical_axis=-1
    )
    assert out2_last.shape == (4, 4)
    np.testing.assert_array_equal(out2_last, x2)

    x3 = np.arange(32.0, dtype=np.float64).reshape(2, 4, 4)
    out3_ax2 = _reshape_chunk_Preserve_dtype(
        x3, ncol=8, expected_levels=4, vertical_axis=2
    )
    assert out3_ax2.shape == (8, 4)
    np.testing.assert_array_equal(out3_ax2, x3.reshape(8, 4))

    out3_axm1 = _reshape_chunk_Preserve_dtype(
        x3, ncol=8, expected_levels=4, vertical_axis=-1
    )
    assert out3_axm1.shape == (8, 4)
    np.testing.assert_array_equal(out3_axm1, x3.reshape(8, 4))


def test_column_integral_level_first_and_level_last_p_chunk_parity() -> None:
    """#194 & #234: half_pressure_chunked & full_pressure_chunked across 2D/3D layouts."""
    nlev, ny, nx = 6, 2, 3
    ncol = ny * nx
    rng = np.random.default_rng(194)
    p_half_base = np.array(
        [5000.0, 20000.0, 40000.0, 60000.0, 80000.0, 92000.0, 100000.0],
        dtype=np.float64,
    )
    p_half_col = np.broadcast_to(p_half_base[None, :], (ncol, nlev + 1)).copy()
    p_half_col += np.arange(ncol, dtype=np.float64)[:, None] * 120.0
    p_full_col = 0.5 * (p_half_col[:, :-1] + p_half_col[:, 1:])

    q_col = rng.uniform(0.001, 0.02, size=(ncol, nlev))
    u_col = rng.uniform(-15.0, 15.0, size=(ncol, nlev))
    v_col = rng.uniform(-10.0, 10.0, size=(ncol, nlev))
    t_col = rng.uniform(220.0, 295.0, size=(ncol, nlev))

    # Monolithic canonical references via StreamingColumnIntegralAccumulator on (ncol, nlev)
    def _run_half_ref(mode: str) -> Any:
        acc = StreamingColumnIntegralAccumulator.half_pressure_chunked(
            mode, ncol, nlev, has_ke=(mode == "column_energy")
        )
        if mode == "generic":
            acc.update_scalar(0, nlev, q_col, p_chunk=p_half_col)
        elif mode == "ivt":
            acc.update_ivt(0, nlev, q_col, u_col, v_col, p_chunk=p_half_col)
        else:
            acc.update_energy(
                0, nlev, t_col, q=q_col, u=u_col, v=v_col, p_chunk=p_half_col
            )
        return acc.finalize()

    def _run_full_ref() -> np.ndarray:
        acc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "generic", ncol, nlev, direction="bottom_up"
        )
        acc.update_scalar(0, nlev, q_col, p_chunk=p_full_col)
        return acc.finalize()

    ref_gen = _run_half_ref("generic")
    ref_ivt = _run_half_ref("ivt")
    ref_ene = _run_half_ref("column_energy")
    ref_full = _run_full_ref()

    # Level-first 2D (cl, ncol) and 3D (cl, ny, nx) with vertical_axis=None and explicit vertical_axis=0
    for v_ax in (None, 0):
        # 2D (cl, ncol)
        acc_h2 = StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", ncol, nlev, vertical_axis=v_ax
        )
        for ks, ke in ((3, 6), (0, 3)):
            acc_h2.update_scalar(
                ks,
                ke,
                q_col[:, ks:ke].T.copy(),
                p_chunk=p_half_col[:, ks : ke + 1].T.copy(),
            )
        np.testing.assert_allclose(
            acc_h2.finalize(), ref_gen, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        # 3D (cl, ny, nx)
        q_3d = q_col.T.reshape(nlev, ny, nx)
        u_3d = u_col.T.reshape(nlev, ny, nx)
        v_3d = v_col.T.reshape(nlev, ny, nx)
        t_3d = t_col.T.reshape(nlev, ny, nx)
        ph_3d = p_half_col.T.reshape(nlev + 1, ny, nx)
        pf_3d = p_full_col.T.reshape(nlev, ny, nx)

        acc_ivt = StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "ivt", ncol, nlev, vertical_axis=v_ax
        )
        for ks, ke in ((3, 6), (0, 3)):
            acc_ivt.update_ivt(
                ks,
                ke,
                q_3d[ks:ke],
                u_3d[ks:ke],
                v_3d[ks:ke],
                p_chunk=ph_3d[ks : ke + 1],
            )
        for got, exp in zip(acc_ivt.finalize(), ref_ivt, strict=False):
            np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12, equal_nan=True)

        acc_ene = StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "column_energy", ncol, nlev, has_q=True, has_ke=True, vertical_axis=v_ax
        )
        for ks, ke in ((3, 6), (0, 3)):
            acc_ene.update_energy(
                ks,
                ke,
                t_3d[ks:ke],
                q=q_3d[ks:ke],
                u=u_3d[ks:ke],
                v=v_3d[ks:ke],
                p_chunk=ph_3d[ks : ke + 1],
            )
        got_ene = acc_ene.finalize()
        for k in ref_ene:
            if ref_ene[k] is None:
                assert got_ene[k] is None
            else:
                np.testing.assert_allclose(
                    got_ene[k], ref_ene[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )

        acc_full = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "generic", ncol, nlev, direction="bottom_up", vertical_axis=v_ax
        )
        for ks, ke in ((3, 6), (0, 3)):
            acc_full.update_scalar(ks, ke, q_3d[ks:ke], p_chunk=pf_3d[ks:ke])
        np.testing.assert_allclose(
            acc_full.finalize(), ref_full, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Level-last 3D (ny, nx, cl)
    q_last = q_col.reshape(ny, nx, nlev)
    ph_last = p_half_col.reshape(ny, nx, nlev + 1)
    acc_last = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "generic", ncol, nlev, vertical_axis=2
    )
    for ks, ke in ((3, 6), (0, 3)):
        acc_last.update_scalar(
            ks, ke, q_last[:, :, ks:ke], p_chunk=ph_last[:, :, ks : ke + 1]
        )
    np.testing.assert_allclose(
        acc_last.finalize(), ref_gen, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_all_streaming_accumulators_square_and_transposed_layout_parity() -> None:
    """#234: square ncol==cl, (n_outer, cl, cl) with vertical_axis=2, level-first, level-last parity."""
    rng = np.random.default_rng(234)
    # 1) Square ncol == cl == 4 (both single-chunk cl=4 and 2-chunk cl=2 with 3D (2, 4, 4))
    nlev_sq = 4
    ncol_sq = 4
    p_half_base = np.array(
        [5000.0, 30000.0, 55000.0, 80000.0, 100000.0], dtype=np.float64
    )
    p_half_sq = np.broadcast_to(p_half_base[None, :], (ncol_sq, nlev_sq + 1)).copy()
    p_half_sq += np.arange(ncol_sq, dtype=np.float64)[:, None] * 150.0
    u_sq = rng.uniform(-10.0, 10.0, size=(ncol_sq, nlev_sq))
    v_sq = rng.uniform(-10.0, 10.0, size=(ncol_sq, nlev_sq))
    q_sq = rng.uniform(0.001, 0.015, size=(ncol_sq, nlev_sq))
    t_sq = rng.uniform(225.0, 290.0, size=(ncol_sq, nlev_sq))
    tgt_ph = np.array([10000.0, 45000.0, 90000.0], dtype=np.float64)

    # Budget reference
    acc_b_ref = StreamingBudgetAccumulator.pressure(ncol_sq, nlev_sq)
    acc_b_ref.update(0, nlev_sq, u_sq, v_sq, q_sq, t_sq, p_half=p_half_sq)
    ref_b = acc_b_ref.finalize()

    # Square level-first (cl, ncol) with vertical_axis=None (disambiguated by p_half) and vertical_axis=0
    for v_ax in (None, 0):
        acc_b_lf = StreamingBudgetAccumulator.pressure(
            ncol_sq, nlev_sq, vertical_axis=v_ax
        )
        acc_b_lf.update(
            0,
            nlev_sq,
            u_sq.T.copy(),
            v_sq.T.copy(),
            q_sq.T.copy(),
            t_sq.T.copy(),
            p_half=p_half_sq.T.copy(),
        )
        got_b = acc_b_lf.finalize()
        for k in ref_b:
            np.testing.assert_allclose(
                got_b[k], ref_b[k], rtol=1e-12, atol=1e-12, equal_nan=True
            )

    # Remap reference
    acc_r_ref = StreamingConservativeRemapAccumulator.pressures(
        ncol_sq, nlev_sq, tgt_ph
    )
    acc_r_ref.update(0, nlev_sq, t_sq, src_p_half=p_half_sq)
    ref_r = acc_r_ref.finalize()
    for v_ax in (None, 0):
        acc_r_lf = StreamingConservativeRemapAccumulator.pressures(
            ncol_sq, nlev_sq, tgt_ph, vertical_axis=v_ax
        )
        acc_r_lf.update(0, nlev_sq, t_sq.T.copy(), src_p_half=p_half_sq.T.copy())
        np.testing.assert_allclose(
            acc_r_lf.finalize(), ref_r, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 2) 3D (n_outer=2, n_inner=4, cl=4) with vertical_axis=2 (and cl=4, ncol=8)
    n_outer, n_inner, nlev3 = 2, 4, 4
    ncol3 = n_outer * n_inner
    p_half_3 = np.broadcast_to(p_half_base[None, :], (ncol3, nlev3 + 1)).copy()
    p_half_3 += np.arange(ncol3, dtype=np.float64)[:, None] * 100.0
    u_3 = rng.uniform(-12.0, 12.0, size=(ncol3, nlev3))
    v_3 = rng.uniform(-12.0, 12.0, size=(ncol3, nlev3))
    q_3 = rng.uniform(0.001, 0.015, size=(ncol3, nlev3))
    t_3 = rng.uniform(220.0, 295.0, size=(ncol3, nlev3))

    acc_b3_ref = StreamingBudgetAccumulator.pressure(ncol3, nlev3)
    acc_b3_ref.update(0, nlev3, u_3, v_3, q_3, t_3, p_half=p_half_3)
    ref_b3 = acc_b3_ref.finalize()

    acc_b3_ax2 = StreamingBudgetAccumulator.pressure(ncol3, nlev3, vertical_axis=2)
    acc_b3_ax2.update(
        0,
        nlev3,
        u_3.reshape(n_outer, n_inner, nlev3),
        v_3.reshape(n_outer, n_inner, nlev3),
        q_3.reshape(n_outer, n_inner, nlev3),
        t_3.reshape(n_outer, n_inner, nlev3),
        p_half=p_half_3.reshape(n_outer, n_inner, nlev3 + 1),
    )
    got_b3 = acc_b3_ax2.finalize()
    for k in ref_b3:
        np.testing.assert_allclose(
            got_b3[k], ref_b3[k], rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 3) StreamingOceanVerticalAccumulator: level-first (cl, ncol), (cl+1, ncol), and (2, 4, 4) vertical_axis=2
    z_col = np.broadcast_to(
        np.array([10.0, 30.0, 60.0, 100.0])[None, :], (ncol3, nlev3)
    ).copy()
    z_col += np.arange(ncol3, dtype=np.float64)[:, None] * 1.5
    z_edges = np.broadcast_to(
        np.array([0.0, 20.0, 45.0, 80.0, 120.0])[None, :], (ncol3, nlev3 + 1)
    ).copy()
    z_edges += np.arange(ncol3, dtype=np.float64)[:, None] * 1.5
    dst_z = np.array([15.0, 50.0, 90.0], dtype=np.float64)
    dst_edges = np.array([0.0, 50.0, 100.0], dtype=np.float64)

    acc_oc_ref = StreamingOceanVerticalAccumulator.create(
        "depth", ncol3, nlev3, dst_z, method="linear"
    )
    acc_oc_ref.update(0, nlev3, t_3, z_col)
    ref_oc = acc_oc_ref.finalize()

    acc_oc_lf = StreamingOceanVerticalAccumulator.create(
        "depth", ncol3, nlev3, dst_z, method="linear"
    )
    for ks, ke in ((0, 2), (2, 4)):
        acc_oc_lf.update(ks, ke, t_3[:, ks:ke].T.copy(), z_col[:, ks:ke].T.copy())
    np.testing.assert_allclose(
        acc_oc_lf.finalize(), ref_oc, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    acc_oc_ax2 = StreamingOceanVerticalAccumulator.create(
        "depth", ncol3, nlev3, dst_z, method="linear", vertical_axis=2
    )
    acc_oc_ax2.update(
        0,
        nlev3,
        t_3.reshape(n_outer, n_inner, nlev3),
        z_col.reshape(n_outer, n_inner, nlev3),
    )
    np.testing.assert_allclose(
        acc_oc_ax2.finalize(), ref_oc, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    acc_occ_ref = StreamingOceanVerticalAccumulator.create(
        "conservative", ncol3, nlev3, dst_edges
    )
    acc_occ_ref.update(0, nlev3, t_3, z_edges)
    ref_occ = acc_occ_ref.finalize()

    acc_occ_lf = StreamingOceanVerticalAccumulator.create(
        "conservative", ncol3, nlev3, dst_edges
    )
    for ks, ke in ((0, 2), (2, 4)):
        acc_occ_lf.update(
            ks, ke, t_3[:, ks:ke].T.copy(), z_edges[:, ks : ke + 1].T.copy()
        )
    np.testing.assert_allclose(
        acc_occ_lf.finalize(), ref_occ, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# #229: Dataset.fp.streaming_budget 3D p_full layout & descending pressure
# ---------------------------------------------------------------------------


def test_xarray_streaming_budget_3d_p_full_and_descending_parity() -> None:
    """#229: 3D/4D p_full layout parity, descending vs ascending pressure, chunked vs single-chunk."""
    xr = pytest.importorskip("xarray")
    fp.register_xarray_accessor()

    nlev, nlat, nlon = 4, 2, 3
    p_1d, ph_1d = _pressure_grid_4lvl()
    rng = np.random.default_rng(229)

    p_3d = np.broadcast_to(p_1d[:, None, None], (nlev, nlat, nlon)).copy()
    p_3d += np.arange(nlat * nlon, dtype=np.float64).reshape(1, nlat, nlon) * 200.0
    u_3d = rng.uniform(-10.0, 10.0, size=(nlev, nlat, nlon))
    v_3d = rng.uniform(-8.0, 8.0, size=(nlev, nlat, nlon))
    q_3d = rng.uniform(0.002, 0.015, size=(nlev, nlat, nlon))
    t_3d = rng.uniform(225.0, 290.0, size=(nlev, nlat, nlon))
    sp_2d = np.full((nlat, nlon), 101325.0, dtype=np.float64)
    du_2d = xr.DataArray(np.full((nlat, nlon), 0.25), dims=("lat", "lon"))
    dv_2d = xr.DataArray(np.full((nlat, nlon), -0.15), dims=("lat", "lon"))

    coords = {"level": np.arange(nlev), "lat": np.arange(nlat), "lon": np.arange(nlon)}
    ds = xr.Dataset(
        {
            "u": (("level", "lat", "lon"), u_3d),
            "v": (("level", "lat", "lon"), v_3d),
            "q": (("level", "lat", "lon"), q_3d),
            "t": (("level", "lat", "lon"), t_3d),
        },
        coords=coords,
    )
    p_da = xr.DataArray(p_3d, dims=("level", "lat", "lon"), coords=coords)
    sp_da = xr.DataArray(
        sp_2d, dims=("lat", "lon"), coords={"lat": coords["lat"], "lon": coords["lon"]}
    )

    # Reference with level LAST (n_inner == 1)
    ds_last = ds.transpose("lat", "lon", "level")
    p_last = p_da.transpose("lat", "lon", "level")
    ref = ds_last.fp.streaming_budget(
        pressure=p_last,
        surface_pressure=sp_da,
        vertical_dim="level",
        du=du_2d,
        dv=dv_2d,
    )
    got = ds.fp.streaming_budget(
        pressure=p_da, surface_pressure=sp_da, vertical_dim="level", du=du_2d, dv=dv_2d
    )
    got_chunked = ds.fp.streaming_budget(
        pressure=p_da,
        surface_pressure=sp_da,
        vertical_dim="level",
        chunks={"level": 2},
        du=du_2d,
        dv=dv_2d,
    )
    for k in ref.data_vars:
        np.testing.assert_allclose(
            got[k].values, ref[k].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_chunked[k].values, ref[k].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 4D (time, level, lat, lon)
    nt = 2
    ds_4d = ds.expand_dims(time=np.arange(nt))
    p_4d = p_da.expand_dims(time=np.arange(nt))
    sp_4d = sp_da.expand_dims(time=np.arange(nt))
    du_4d = du_2d.expand_dims(time=np.arange(nt))
    dv_4d = dv_2d.expand_dims(time=np.arange(nt))
    ref_4d = ds_4d.transpose("time", "lat", "lon", "level").fp.streaming_budget(
        pressure=p_4d.transpose("time", "lat", "lon", "level"),
        surface_pressure=sp_4d,
        vertical_dim="level",
        du=du_4d,
        dv=dv_4d,
    )
    got_4d = ds_4d.fp.streaming_budget(
        pressure=p_4d,
        surface_pressure=sp_4d,
        vertical_dim="level",
        chunks={"level": 2},
        du=du_4d,
        dv=dv_4d,
    )
    for k in ref_4d.data_vars:
        np.testing.assert_allclose(
            got_4d[k].values, ref_4d[k].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Descending (surface-to-TOA) 1D pressure & half_pressures
    ds_asc = ds.assign_coords(plev=("level", p_1d)).swap_dims({"level": "plev"})
    ds_desc = (
        ds.isel(level=slice(None, None, -1))
        .assign_coords(plev=("level", p_1d[::-1]))
        .swap_dims({"level": "plev"})
    )
    out_asc_1d = ds_asc.fp.streaming_budget(
        vertical_dim="plev", chunks={"plev": 2}, du=du_2d, dv=dv_2d
    )
    out_desc_1d = ds_desc.fp.streaming_budget(
        vertical_dim="plev", chunks={"plev": 2}, du=du_2d, dv=dv_2d
    )
    for k in out_asc_1d.data_vars:
        np.testing.assert_allclose(
            out_desc_1d[k].values,
            out_asc_1d[k].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # Descending 3D pressure & 3D half_pressures with surface_pressure
    p_desc_3d = p_da.isel(level=slice(None, None, -1))
    out_desc_3d = ds.isel(level=slice(None, None, -1)).fp.streaming_budget(
        pressure=p_desc_3d,
        surface_pressure=sp_da,
        vertical_dim="level",
        chunks={"level": 2},
        du=du_2d,
        dv=dv_2d,
    )
    for k in got.data_vars:
        np.testing.assert_allclose(
            out_desc_3d[k].values, got[k].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    ph_3d = np.broadcast_to(ph_1d[:, None, None], (nlev + 1, nlat, nlon)).copy()
    ph_asc = xr.DataArray(
        ph_3d,
        dims=("half_level", "lat", "lon"),
        coords={"lat": coords["lat"], "lon": coords["lon"]},
    )
    ph_desc = ph_asc.isel(half_level=slice(None, None, -1))
    out_ph_asc = ds.fp.streaming_budget(
        half_pressures=ph_asc, vertical_dim="level", chunks={"level": 2}
    )
    out_ph_desc = ds.isel(level=slice(None, None, -1)).fp.streaming_budget(
        half_pressures=ph_desc, vertical_dim="level", chunks={"level": 2}
    )
    for k in out_ph_asc.data_vars:
        np.testing.assert_allclose(
            out_ph_desc[k].values,
            out_ph_asc[k].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# #252: hybrid_dynamics.py hPa normalization & StreamingColumnTracerAccumulator
# ---------------------------------------------------------------------------


def test_hybrid_dynamics_hpa_and_lnsp_surface_pressure_parity() -> None:
    """#252: surface_pressure DataArrays in hPa/mb/lnsp match Pa across all hybrid dynamics ops."""
    xr = pytest.importorskip("xarray")
    ak, bk = _hybrid_4lvl()
    nlev, nlat, nlon = ak.size - 1, 2, 3
    rng = np.random.default_rng(252)

    sp_pa_vals = rng.uniform(97000.0, 102000.0, size=(nlat, nlon))
    sp_pa = xr.DataArray(sp_pa_vals, dims=("lat", "lon"), attrs={"units": "Pa"})
    sp_hpa = xr.DataArray(
        sp_pa_vals / 100.0, dims=("lat", "lon"), attrs={"units": "hPa"}
    )
    sp_mb = xr.DataArray(sp_pa_vals / 100.0, dims=("lat", "lon"), attrs={"units": "mb"})
    lnsp_da = xr.DataArray(np.log(sp_pa_vals), dims=("lat", "lon"), name="lnsp")

    t_da = xr.DataArray(
        rng.uniform(220.0, 290.0, size=(nlev, nlat, nlon)),
        dims=("hybrid", "lat", "lon"),
    )
    q_da = xr.DataArray(
        rng.uniform(0.001, 0.015, size=(nlev, nlat, nlon)),
        dims=("hybrid", "lat", "lon"),
    )
    u_da = xr.DataArray(
        rng.uniform(-10.0, 10.0, size=(nlev, nlat, nlon)), dims=("hybrid", "lat", "lon")
    )
    v_da = xr.DataArray(
        rng.uniform(-10.0, 10.0, size=(nlev, nlat, nlon)), dims=("hybrid", "lat", "lon")
    )
    div_da = xr.DataArray(
        rng.uniform(-1e-5, 1e-5, size=(nlev, nlat, nlon)), dims=("hybrid", "lat", "lon")
    )
    prel = xr.DataArray(
        rng.uniform(-1e-2, 1e-2, size=(nlat, nlon)), dims=("lat", "lon")
    )
    prem = xr.DataArray(
        rng.uniform(-1e-2, 1e-2, size=(nlat, nlon)), dims=("lat", "lon")
    )
    tl = xr.DataArray(
        rng.uniform(-1e-5, 1e-5, size=(nlev, nlat, nlon)), dims=("hybrid", "lat", "lon")
    )
    tm = xr.DataArray(
        rng.uniform(-1e-5, 1e-5, size=(nlev, nlat, nlon)), dims=("hybrid", "lat", "lon")
    )
    orogl = xr.DataArray(
        rng.uniform(-1e-3, 1e-3, size=(nlat, nlon)), dims=("lat", "lon")
    )
    orogm = xr.DataArray(
        rng.uniform(-1e-3, 1e-3, size=(nlat, nlon)), dims=("lat", "lon")
    )

    with xr.set_options(keep_attrs=True):
        # gphpre_extended
        gph_pa = diagnose_gphpre_extended(sp_pa, ak=ak, bk=bk)
        for sp_alt in (sp_hpa, sp_mb, lnsp_da):
            gph_alt = diagnose_gphpre_extended(sp_alt, ak=ak, bk=bk)
            for k in gph_pa:
                np.testing.assert_allclose(
                    gph_alt[k].values,
                    gph_pa[k].values,
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )

        # gpgrxyb
        xyb_pa = diagnose_gpgrxyb(sp_pa, prel, prem, ak=ak, bk=bk)
        xyb_hpa = diagnose_gpgrxyb(sp_hpa, prel, prem, ak=ak, bk=bk)
        for k in xyb_pa:
            np.testing.assert_allclose(
                xyb_hpa[k].values,
                xyb_pa[k].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        # geopotential_gradient & pressure_gradient_force
        geo_pa = diagnose_geopotential_gradient(
            t_da, tl, tm, prel, prem, orogl, orogm, ak=ak, bk=bk, surface_pressure=sp_pa
        )
        geo_hpa = diagnose_geopotential_gradient(
            t_da,
            tl,
            tm,
            prel,
            prem,
            orogl,
            orogm,
            ak=ak,
            bk=bk,
            surface_pressure=sp_hpa,
        )
        for k in geo_pa:
            np.testing.assert_allclose(
                geo_hpa[k].values,
                geo_pa[k].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        pgf_pa = diagnose_pressure_gradient_force(
            t_da, tl, tm, prel, prem, orogl, orogm, ak=ak, bk=bk, surface_pressure=sp_pa
        )
        pgf_hpa = diagnose_pressure_gradient_force(
            t_da,
            tl,
            tm,
            prel,
            prem,
            orogl,
            orogm,
            ak=ak,
            bk=bk,
            surface_pressure=sp_hpa,
        )
        for k in pgf_pa:
            np.testing.assert_allclose(
                pgf_hpa[k].values,
                pgf_pa[k].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        # gpcty, gppwc, gptco3
        cty_pa = diagnose_gpcty(
            u_da, v_da, div_da, prel, prem, surface_pressure=sp_pa, ak=ak, bk=bk
        )
        cty_hpa = diagnose_gpcty(
            u_da, v_da, div_da, prel, prem, surface_pressure=sp_hpa, ak=ak, bk=bk
        )
        for k in cty_pa:
            np.testing.assert_allclose(
                cty_hpa[k].values,
                cty_pa[k].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        pwc_pa = diagnose_gppwc(q_da, surface_pressure=sp_pa, ak=ak, bk=bk)
        pwc_hpa = diagnose_gppwc(q_da, surface_pressure=sp_hpa, ak=ak, bk=bk)
        np.testing.assert_allclose(
            pwc_hpa.values, pwc_pa.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        tco3_pa = diagnose_gptco3(q_da, surface_pressure=sp_pa, ak=ak, bk=bk)
        tco3_hpa = diagnose_gptco3(q_da, surface_pressure=sp_hpa, ak=ak, bk=bk)
        np.testing.assert_allclose(
            tco3_hpa.values, tco3_pa.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        # StreamingColumnTracerAccumulator.hybrid with hPa & lnsp
        acc_pa = StreamingColumnTracerAccumulator.hybrid(ak, bk, sp_pa)
        acc_hpa = StreamingColumnTracerAccumulator.hybrid(ak, bk, sp_hpa)
        acc_lnsp = StreamingColumnTracerAccumulator.hybrid(ak, bk, lnsp_da)
        q_col = np.moveaxis(q_da.values, 0, -1)
        acc_pa.update(0, nlev, q_col)
        acc_hpa.update(0, nlev, q_col)
        acc_lnsp.update(0, nlev, q_col)
        np.testing.assert_allclose(
            acc_hpa.finalize(),
            acc_pa.finalize(),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            acc_lnsp.finalize(),
            acc_pa.finalize(),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_streaming_column_tracer_square_axis0_and_nonfloat64_dtype() -> None:
    """#252: _reshape_chunk_to_2d honors vertical_axis=0 on square chunks & casts float16/int64."""
    ak, bk = _hybrid_4lvl()
    nlev = ak.size - 1
    ps = np.full(4, 100000.0, dtype=np.float64)  # ncol == nlev == 4
    tr_lev_first = np.broadcast_to(
        np.array([1e-3, 2e-3, 3e-3, 4e-3])[None, :], (4, 4)
    ).copy()

    acc_axis0 = StreamingColumnTracerAccumulator.hybrid(ak, bk, ps, vertical_axis=0)
    acc_axis0.update(0, nlev, tr_lev_first)
    out_axis0 = acc_axis0.finalize()

    acc_ref = StreamingColumnTracerAccumulator.hybrid(ak, bk, ps, vertical_axis=-1)
    acc_ref.update(0, nlev, tr_lev_first.T.copy())
    out_ref = acc_ref.finalize()
    np.testing.assert_array_equal(out_axis0, out_ref)

    # C-contiguous float16 and int64 chunks must cast cleanly to float64
    for arr_in in (
        np.ones((4, 4), dtype=np.float16),
        np.arange(1, 17, dtype=np.int64).reshape(4, 4),
    ):
        acc_dt = StreamingColumnTracerAccumulator.hybrid(ak, bk, ps, vertical_axis=-1)
        acc_dt.update(0, nlev, arr_in)
        got = acc_dt.finalize()

        acc_f64 = StreamingColumnTracerAccumulator.hybrid(ak, bk, ps, vertical_axis=-1)
        acc_f64.update(0, nlev, np.asarray(arr_in, dtype=np.float64))
        np.testing.assert_array_equal(got, acc_f64.finalize())


# ---------------------------------------------------------------------------
# #282: conservative, column_integral, vertical_velocity, cumsum, model_level
# ---------------------------------------------------------------------------


def test_conservative_remap_hpa_and_keep_attrs_idempotency() -> None:
    """#282 Case 1: conservative remap normalizes 1D/N-D hPa/isobaricInhPa once even under keep_attrs=True."""
    xr = pytest.importorskip("xarray")
    ak, bk = _hybrid_4lvl()
    nlev, nlat, nlon = ak.size - 1, 2, 3
    sp = xr.DataArray(
        np.full((nlat, nlon), 100000.0), dims=("lat", "lon"), attrs={"units": "Pa"}
    )
    ds = xr.Dataset(
        {
            "var_a": (("hybrid", "lat", "lon"), np.ones((nlev, nlat, nlon))),
            "var_b": (("hybrid", "lon", "lat"), np.full((nlev, nlon, nlat), 2.0)),
        }
    )

    tgt_1d_hpa = xr.DataArray(
        np.array([0.0, 500.0, 1000.0]), dims=("plev_half",), attrs={"units": "hPa"}
    )
    tgt_1d_pa = xr.DataArray(
        np.array([0.0, 50000.0, 100000.0]), dims=("plev_half",), attrs={"units": "Pa"}
    )

    tgt_3d_hpa = xr.DataArray(
        np.broadcast_to(
            np.array([0.0, 500.0, 1000.0])[:, None, None], (3, nlat, nlon)
        ).copy(),
        dims=("isobaricInhPa", "lat", "lon"),
    )
    tgt_3d_pa = xr.DataArray(
        np.broadcast_to(
            np.array([0.0, 50000.0, 100000.0])[:, None, None], (3, nlat, nlon)
        ).copy(),
        dims=("plev_half", "lat", "lon"),
        attrs={"units": "Pa"},
    )

    with xr.set_options(keep_attrs=True):
        out_1d_hpa = fp.vertical_conservative_remap(
            ds,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            target_half_pressures=tgt_1d_hpa,
            vertical_dim="hybrid",
        )
        out_1d_pa = fp.vertical_conservative_remap(
            ds,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            target_half_pressures=tgt_1d_pa,
            vertical_dim="hybrid",
        )
        for v in ("var_a", "var_b"):
            np.testing.assert_allclose(
                out_1d_hpa[v].values,
                out_1d_pa[v].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

        out_3d_hpa = fp.vertical_conservative_remap(
            ds,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            target_half_pressures=tgt_3d_hpa,
            vertical_dim="hybrid",
        )
        out_3d_pa = fp.vertical_conservative_remap(
            ds,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            target_half_pressures=tgt_3d_pa,
            vertical_dim="hybrid",
        )
        for v in ("var_a", "var_b"):
            np.testing.assert_allclose(
                out_3d_hpa[v].values,
                out_3d_pa[v].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

        # target_levels DataArray in hPa
        tl_hpa = xr.DataArray(np.array([200.0, 500.0, 850.0]), dims=("isobaricInhPa",))
        tl_pa = xr.DataArray(
            np.array([20000.0, 50000.0, 85000.0]), dims=("plev",), attrs={"units": "Pa"}
        )
        out_tl_hpa = fp.vertical_conservative_remap(
            ds["var_a"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            target_levels=tl_hpa,
        )
        out_tl_pa = fp.vertical_conservative_remap(
            ds["var_a"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            target_levels=tl_pa,
        )
        np.testing.assert_allclose(
            out_tl_hpa.values, out_tl_pa.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_column_integral_p_bounds_hpa_and_keep_attrs_no_double_scaling() -> None:
    """#282 Case 2: p_top/p_bottom DataArrays in hPa and N-D pressure idempotency under keep_attrs=True."""
    xr = pytest.importorskip("xarray")
    p_vals_hpa = np.broadcast_to(
        np.array([200.0, 500.0, 850.0])[:, None, None], (3, 2, 2)
    ).copy()
    p_3d_hpa = xr.DataArray(
        p_vals_hpa, dims=("level", "lat", "lon"), attrs={"units": "hPa"}
    )
    p_3d_pa = xr.DataArray(
        p_vals_hpa * 100.0, dims=("level", "lat", "lon"), attrs={"units": "Pa"}
    )
    p_3d_grib = xr.DataArray(p_vals_hpa, dims=("isobaricInhPa", "lat", "lon"))

    p_top_0d_hpa = xr.DataArray(300.0, attrs={"units": "hPa"})
    p_top_2d_hpa = xr.DataArray(
        np.full((2, 2), 300.0), dims=("lat", "lon"), attrs={"units": "hPa"}
    )
    p_top_2d_pa = xr.DataArray(
        np.full((2, 2), 30000.0), dims=("lat", "lon"), attrs={"units": "Pa"}
    )
    p_bot_2d_hpa = xr.DataArray(
        np.full((2, 2), 800.0), dims=("lat", "lon"), attrs={"units": "hPa"}
    )
    p_bot_2d_pa = xr.DataArray(
        np.full((2, 2), 80000.0), dims=("lat", "lon"), attrs={"units": "Pa"}
    )

    ds_ci = xr.Dataset(
        {
            "var_a": (("level", "lat", "lon"), np.ones((3, 2, 2))),
            "var_b": (("level", "lon", "lat"), np.ones((3, 2, 2))),
        }
    )

    with xr.set_options(keep_attrs=True):
        c_0d_hpa = fp.column_integral(
            ds_ci["var_a"], pressure=p_3d_hpa, p_top=p_top_0d_hpa, p_bottom=p_bot_2d_hpa
        )
        c_2d_hpa = fp.column_integral(
            ds_ci["var_a"], pressure=p_3d_hpa, p_top=p_top_2d_hpa, p_bottom=p_bot_2d_hpa
        )
        c_2d_pa = fp.column_integral(
            ds_ci["var_a"], pressure=p_3d_pa, p_top=p_top_2d_pa, p_bottom=p_bot_2d_pa
        )
        np.testing.assert_allclose(
            c_0d_hpa.values, c_2d_pa.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            c_2d_hpa.values, c_2d_pa.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        # Dataset with transposed var ("var_b") must NOT double-scale N-D hPa or isobaricInhPa by 10,000x
        res_hpa = fp.column_integral(
            ds_ci, pressure=p_3d_hpa, p_top=p_top_2d_hpa, vertical_dim="level"
        )
        res_grib = fp.column_integral(
            ds_ci, pressure=p_3d_grib, p_top=p_top_2d_hpa, vertical_dim="level"
        )
        res_pa = fp.column_integral(
            ds_ci, pressure=p_3d_pa, p_top=p_top_2d_pa, vertical_dim="level"
        )
        for v in ("var_a", "var_b"):
            np.testing.assert_allclose(
                res_hpa[v].values,
                res_pa[v].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                res_grib[v].values,
                res_pa[v].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

        # column_cumsum with p_top/p_bottom in hPa
        cs_hpa = column_cumsum(
            ds_ci["var_a"], pressure=p_3d_hpa, p_top=p_top_2d_hpa, p_bottom=p_bot_2d_hpa
        )
        cs_pa = column_cumsum(
            ds_ci["var_a"], pressure=p_3d_pa, p_top=p_top_2d_pa, p_bottom=p_bot_2d_pa
        )
        np.testing.assert_allclose(
            cs_hpa.values, cs_pa.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_streaming_vertical_velocity_div_plus_uv_and_accumulator_units() -> None:
    """#282 Case 3: streaming vertical_velocity with div + (u, v) keeps u*grad(ln ps); accumulators normalize units."""
    xr = pytest.importorskip("xarray")
    ak, bk = _hybrid_4lvl()
    nlev = ak.size - 1
    grid = fp.regular_latlon_grid(resolution=22.5)
    nlat, nlon = grid.nlat, grid.nlon

    div_arr = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    u_arr = np.broadcast_to(
        np.linspace(5.0, 25.0, nlev)[:, None, None], (nlev, nlat, nlon)
    ).copy()
    v_arr = np.broadcast_to(
        np.linspace(-4.0, 8.0, nlev)[:, None, None], (nlev, nlat, nlon)
    ).copy()
    sp_grad = 101325.0 - 5000.0 * np.sin(np.linspace(-1.2, 1.2, nlat))[
        :, None
    ] * np.ones((1, nlon))

    ds_vv = xr.Dataset(
        {
            "div": (("hybrid", "lat", "lon"), div_arr),
            "u": (("hybrid", "lat", "lon"), u_arr),
            "v": (("hybrid", "lat", "lon"), v_arr),
            "sp": (("lat", "lon"), sp_grad),
        }
    )

    for out_kind, extra_kw in (
        ("omega", {}),
        ("sigma_dot", {"dlnps_dt": np.zeros((nlat, nlon))}),
    ):
        w_eager = vertical_velocity(
            ds_vv,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            output=out_kind,
            auto_stream=False,
            **extra_kw,
        )
        w_stream = vertical_velocity(
            ds_vv,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            output=out_kind,
            auto_stream=True,
            chunks={"hybrid": 2},
            **extra_kw,
        )
        assert np.max(np.abs(w_eager.values)) > 0.0
        np.testing.assert_allclose(
            w_stream.values, w_eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    w_eager = vertical_velocity(
        ds_vv, grid=grid, hybrid_coefficients=(ak, bk), auto_stream=False
    )

    # NumPy eager vs streaming with div + (u, v)
    w_np_eager = vertical_velocity(
        div_arr,
        u=u_arr,
        v=v_arr,
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_grad,
        axis=0,
        auto_stream=False,
    )
    w_np_stream = vertical_velocity(
        div_arr,
        u=u_arr,
        v=v_arr,
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_grad,
        axis=0,
        auto_stream=True,
        chunks=2,
    )
    np.testing.assert_allclose(
        w_np_stream, w_np_eager, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        w_np_stream, w_eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # StreamingVerticalVelocityAccumulator & StreamingColumnCumsumAccumulator DataArray normalization
    sp_pa = xr.DataArray(sp_grad, dims=("lat", "lon"), attrs={"units": "Pa"})
    sp_hpa = xr.DataArray(sp_grad / 100.0, dims=("lat", "lon"), attrs={"units": "hPa"})
    lnsp_da = xr.DataArray(np.log(sp_grad), dims=("lat", "lon"), name="lnsp")

    for sp_alt in (sp_hpa, lnsp_da):
        acc_v = StreamingVerticalVelocityAccumulator(
            div_arr.shape,
            axis=0,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_alt,
        )
        pieces = [
            acc_v.update(
                div_arr[ks:ke],
                u_chunk=u_arr[ks:ke],
                v_chunk=v_arr[ks:ke],
                k_start=ks,
                k_stop=ke,
            )
            for ks, ke in ((0, 2), (2, 4))
        ]
        np.testing.assert_allclose(
            np.concatenate(pieces, axis=0),
            w_eager.values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    p_1d_pa = xr.DataArray(
        np.array([20000.0, 50000.0, 75000.0, 95000.0]),
        dims=("plev",),
        attrs={"units": "Pa"},
    )
    p_1d_hpa = xr.DataArray(
        np.array([200.0, 500.0, 750.0, 950.0]), dims=("isobaricInhPa",)
    )
    pt_hpa = xr.DataArray(300.0, attrs={"units": "hPa"})
    pt_pa = xr.DataArray(30000.0, attrs={"units": "Pa"})
    pb_hpa = xr.DataArray(
        np.full((nlat, nlon), 900.0), dims=("lat", "lon"), attrs={"units": "hPa"}
    )
    pb_pa = xr.DataArray(
        np.full((nlat, nlon), 90000.0), dims=("lat", "lon"), attrs={"units": "Pa"}
    )

    acc_c_pa = StreamingColumnCumsumAccumulator(
        div_arr.shape,
        axis=0,
        pressure=p_1d_pa,
        surface_pressure=sp_pa,
        p_top=pt_pa,
        p_bottom=pb_pa,
    )
    acc_c_hpa = StreamingColumnCumsumAccumulator(
        div_arr.shape,
        axis=0,
        pressure=p_1d_hpa,
        surface_pressure=sp_hpa,
        p_top=pt_hpa,
        p_bottom=pb_hpa,
    )
    cs_pa_pieces = [
        acc_c_pa.update(u_arr[ks:ke], k_start=ks, k_stop=ke)
        for ks, ke in ((0, 2), (2, 4))
    ]
    cs_hpa_pieces = [
        acc_c_hpa.update(u_arr[ks:ke], k_start=ks, k_stop=ke)
        for ks, ke in ((0, 2), (2, 4))
    ]
    np.testing.assert_allclose(
        np.concatenate(cs_hpa_pieces, axis=0),
        np.concatenate(cs_pa_pieces, axis=0),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_model_level_apache_transposed_tuvq_and_tracers_parity() -> None:
    """#282 Case 4: APACHE aligns transposed u/v/q/tracers to t.dims and never drops tracers."""
    xr = pytest.importorskip("xarray")
    ak, bk = _hybrid_4lvl()
    nlev, nlat, nlon = ak.size - 1, 2, 2
    rng = np.random.default_rng(282)

    t_vals = np.broadcast_to(
        np.array([220.0, 240.0, 265.0, 288.0])[:, None, None], (nlev, nlat, nlon)
    ).copy()
    u_vals = rng.uniform(-15.0, 15.0, size=(nlev, nlat, nlon))
    v_vals = rng.uniform(-15.0, 15.0, size=(nlev, nlat, nlon))
    q_vals = rng.uniform(0.001, 0.015, size=(nlev, nlat, nlon))
    o3_vals = rng.uniform(1e-7, 5e-6, size=(nlev, nlat, nlon))
    sp_vals = np.array([[101325.0, 99500.0], [98000.0, 100500.0]], dtype=np.float64)
    oro1_vals = np.zeros((nlat, nlon), dtype=np.float64)
    oro2_vals = np.array([[500.0, 1200.0], [200.0, 800.0]], dtype=np.float64)

    coords = {
        "hybrid": np.arange(1, nlev + 1),
        "lat": np.array([0.0, 10.0]),
        "lon": np.array([20.0, 30.0]),
    }
    sfc_coords = {"lat": coords["lat"], "lon": coords["lon"]}

    ds_canon = xr.Dataset(
        {
            "t": (("hybrid", "lat", "lon"), t_vals),
            "u": (("hybrid", "lat", "lon"), u_vals),
            "v": (("hybrid", "lat", "lon"), v_vals),
            "q": (("hybrid", "lat", "lon"), q_vals),
            "o3": (("hybrid", "lat", "lon"), o3_vals),
            "sp": (("lat", "lon"), sp_vals),
        },
        coords=coords,
    )
    ds_transposed = xr.Dataset(
        {
            "t": ds_canon["t"],
            "u": ds_canon["u"].transpose("hybrid", "lon", "lat"),
            "v": ds_canon["v"].transpose("lon", "hybrid", "lat"),
            "q": ds_canon["q"].transpose("hybrid", "lon", "lat"),
            "o3": ds_canon["o3"].transpose("hybrid", "lon", "lat"),
            "sp": ds_canon["sp"],
        },
        coords=coords,
    )

    oro1 = xr.DataArray(oro1_vals, dims=("lat", "lon"), coords=sfc_coords)
    oro2 = xr.DataArray(oro2_vals, dims=("lat", "lon"), coords=sfc_coords)

    out_canon = fp.vertical_interpolate(
        ds_canon,
        target="model_level",
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
    )
    out_trans = fp.vertical_interpolate(
        ds_transposed,
        target="model_level",
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
    )

    for var in ("t", "u", "v", "q", "o3"):
        assert var in out_trans.data_vars
        assert out_trans[var].dims == ("model_level", "lat", "lon")
        np.testing.assert_allclose(
            out_trans[var].values,
            out_canon[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # Mismatched dims/shape on a transposed tracer must raise ValueError
    ds_bad = ds_transposed.assign(
        o3=xr.DataArray(
            np.full((nlev, nlon + 1, nlat), 1e-6),
            dims=("hybrid", "lon_bad", "lat"),
        )
    )
    with pytest.raises(ValueError, match="dims"):
        fp.vertical_interpolate(
            ds_bad,
            target="model_level",
            hybrid_coefficients=(ak, bk),
            target_hybrid_coefficients=(ak, bk),
            source_orography=oro1,
            target_orography=oro2,
            lescale=True,
        )

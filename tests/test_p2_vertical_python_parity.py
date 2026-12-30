"""Regression and parity tests for PR-P2.3 vertical Python wrappers (#256, #284)."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos._vertical.streaming import (
    HydrostaticStreamState,
    StreamingBudgetAccumulator,
    StreamingCapeCinAccumulator,
    StreamingCloudBaseAccumulator,
    StreamingColumnIntegralAccumulator,
    StreamingConservativeRemapAccumulator,
    StreamingFreezingLevelAccumulator,
    StreamingPrecipitationTypeAccumulator,
    StreamingSrhAccumulator,
    StreamingTropopauseAccumulator,
    StreamingVerticalInterpAccumulator,
    StreamingWindGustAccumulator,
)
from fullpos._vertical.vertical_velocity import vertical_velocity


def _hybrid_4lvl() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array([0.0, 15000.0, 25000.0, 15000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    return ak, bk


def _hybrid_6lvl() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array(
        [0.0, 5000.0, 15000.0, 20000.0, 15000.0, 5000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.0, 0.1, 0.3, 0.55, 0.8, 1.0], dtype=np.float64)
    return ak, bk


# ---------------------------------------------------------------------------
# #256 Item 1: mass_streamfunction lazy & eager surface transpose parity
# ---------------------------------------------------------------------------


def test_msf_lazy_surface_transpose_and_unit_parity() -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    ak, bk = _hybrid_4lvl()
    nlev = 4
    lats = np.array([45.0, 15.0, -15.0, -45.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    times = np.array([0, 1], dtype=np.int64)
    rng = np.random.default_rng(2561)

    v_vals = rng.normal(0.0, 8.0, size=(2, nlev, 4, 4))
    sp_2d_vals = 95000.0 + 5000.0 * rng.random((4, 4))
    bw_2d_vals = rng.normal(0.0, 2.0, size=(4, 4))
    tgt_p = np.array([20000.0, 50000.0, 85000.0], dtype=np.float64)

    v_eager = xr.DataArray(
        v_vals,
        dims=("time", "hybrid", "lat", "lon"),
        coords={
            "time": times,
            "hybrid": np.arange(1, nlev + 1),
            "lat": lats,
            "lon": lons,
        },
    )
    v_lazy = xr.DataArray(
        da.from_array(v_vals, chunks=(1, 2, 4, 4)),
        dims=("time", "hybrid", "lat", "lon"),
        coords={
            "time": times,
            "hybrid": np.arange(1, nlev + 1),
            "lat": lats,
            "lon": lons,
        },
    )
    sp_ll = xr.DataArray(
        sp_2d_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    sp_tr = sp_ll.transpose("lon", "lat")
    sp_tr_lazy = xr.DataArray(
        da.from_array(sp_tr.values, chunks=(4, 4)),
        dims=("lon", "lat"),
        coords={"lon": lons, "lat": lats},
    )
    lnsp_tr = xr.DataArray(
        np.log(sp_tr.values),
        dims=("lon", "lat"),
        coords={"lon": lons, "lat": lats},
        name="lnsp",
        attrs={"GRIB_shortName": "lnsp"},
    )
    bw_ll = xr.DataArray(
        bw_2d_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    bw_tr = bw_ll.transpose("lon", "lat")

    ref_eager = fp.mass_streamfunction(
        v_eager,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_ll,
        barotropic_wind=bw_ll,
        target_pressures=tgt_p,
        auto_stream=False,
    )
    got_lazy_tr = fp.mass_streamfunction(
        v_lazy,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_tr_lazy,
        barotropic_wind=bw_tr,
        target_pressures=tgt_p,
        auto_stream=True,
    ).compute()
    got_lnsp_tr = fp.mass_streamfunction(
        v_lazy,
        hybrid_coefficients=(ak, bk),
        surface_pressure=lnsp_tr,
        barotropic_wind=bw_tr,
        target_pressures=tgt_p,
    ).compute()

    ref_lnsp = fp.mass_streamfunction(
        v_eager,
        hybrid_coefficients=(ak, bk),
        surface_pressure=xr.DataArray(
            np.exp(lnsp_tr.values),
            dims=("lon", "lat"),
            coords={"lon": lons, "lat": lats},
        ).transpose("lat", "lon"),
        barotropic_wind=bw_ll,
        target_pressures=tgt_p,
        auto_stream=False,
    )

    np.testing.assert_allclose(
        got_lazy_tr.values, ref_eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_lnsp_tr.values, ref_lnsp.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Lead + transposed spatial dim ("lon", "time", "lat")
    sp_3d_ll = xr.DataArray(
        np.broadcast_to(sp_2d_vals[None, :, :], (2, 4, 4)).copy(),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lats, "lon": lons},
    )
    sp_3d_tr = sp_3d_ll.transpose("lon", "time", "lat")
    got_3d_tr = fp.mass_streamfunction(
        v_lazy,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_3d_tr,
        barotropic_wind=bw_tr,
        target_pressures=tgt_p,
    ).compute()
    np.testing.assert_allclose(
        got_3d_tr.values, ref_eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# #256 Item 2: _interpolate_pressure_coupled validation & t-reference alignment
# ---------------------------------------------------------------------------


def test_pressure_coupled_orog_diff_validates_uvq_and_aligns_to_t() -> None:
    xr = pytest.importorskip("xarray")

    ak, bk = _hybrid_6lvl()
    nlev, nlat, nlon = 6, 3, 3
    lats = np.array([30.0, 0.0, -30.0])
    lons = np.array([0.0, 120.0, 240.0])
    hybrid = np.arange(1, nlev + 1)
    rng = np.random.default_rng(2562)

    t_vals = np.linspace(215.0, 290.0, nlev)[:, None, None] + rng.normal(
        0.0, 1.0, (nlev, nlat, nlon)
    )
    u_vals = rng.normal(5.0, 2.0, (nlev, nlat, nlon))
    v_vals = rng.normal(-2.0, 2.0, (nlev, nlat, nlon))
    sp_vals = 99000.0 + 1500.0 * rng.random((nlat, nlon))
    oro1_vals = 500.0 + 200.0 * rng.random((nlat, nlon))
    oro2_vals = 1500.0 + 300.0 * rng.random((nlat, nlon))

    coords = {"hybrid": hybrid, "lat": lats, "lon": lons}
    sfc_coords = {"lat": lats, "lon": lons}

    # Dataset without q (can_apache=False, has_orography_diff=True) with mismatched u dims -> ValueError
    ds_bad_dims = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "u": xr.DataArray(
                np.transpose(u_vals, (0, 2, 1)),
                dims=("hybrid", "lon", "lat"),
                coords={"hybrid": hybrid, "lon": lons, "lat": lats},
            ),
            "v": xr.DataArray(v_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "sp": xr.DataArray(sp_vals, dims=("lat", "lon"), coords=sfc_coords),
        }
    )
    with pytest.raises(ValueError, match="matching dimensions and shapes"):
        fp.vertical_interpolate(
            ds_bad_dims,
            target="pressure",
            levels=[50000.0, 85000.0],
            hybrid_coefficients=(ak, bk),
            source_orography=oro1_vals,
            target_orography=oro2_vals,
        )

    # Mismatched shape/dim on v when q is absent -> ValueError
    ds_bad_shape = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "u": xr.DataArray(u_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "v": xr.DataArray(
                np.zeros((nlev, nlat + 1, nlon)),
                dims=("hybrid", "lat_v", "lon"),
                coords={"hybrid": hybrid, "lat_v": np.arange(nlat + 1), "lon": lons},
            ),
            "sp": xr.DataArray(sp_vals, dims=("lat", "lon"), coords=sfc_coords),
        }
    )
    with pytest.raises(ValueError, match="matching dimensions and shapes"):
        fp.vertical_interpolate(
            ds_bad_shape,
            target="pressure",
            levels=[50000.0, 85000.0],
            hybrid_coefficients=(ak, bk),
            source_orography=oro1_vals,
            target_orography=oro2_vals,
        )

    # Mismatched q dims when u/v are absent (require_all_core=False, has_q=True) -> ValueError
    ds_bad_q = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "q": xr.DataArray(
                np.full((nlev, nlon, nlat), 0.005),
                dims=("hybrid", "lon", "lat"),
                coords={"hybrid": hybrid, "lon": lons, "lat": lats},
            ),
            "sp": xr.DataArray(sp_vals, dims=("lat", "lon"), coords=sfc_coords),
        }
    )
    with pytest.raises(ValueError, match="matching dimensions and shapes"):
        fp.vertical_interpolate(
            ds_bad_q,
            target="pressure",
            levels=[50000.0, 85000.0],
            hybrid_coefficients=(ak, bk),
            source_orography=oro1_vals,
            target_orography=oro2_vals,
        )

    # Canonical variable order vs u-first with passive tracer having different dim order -> identical t/u/v
    ds_t_first = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "u": xr.DataArray(u_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "v": xr.DataArray(v_vals, dims=("hybrid", "lat", "lon"), coords=coords),
            "sp": xr.DataArray(sp_vals, dims=("lat", "lon"), coords=sfc_coords),
        }
    )
    ds_u_first = xr.Dataset(
        {
            "u": ds_t_first["u"],
            "v": ds_t_first["v"],
            "t": ds_t_first["t"],
            "sp": ds_t_first["sp"],
        }
    )
    oro1_da = xr.DataArray(oro1_vals, dims=("lat", "lon"), coords=sfc_coords)
    oro2_da = xr.DataArray(oro2_vals, dims=("lat", "lon"), coords=sfc_coords)
    out_ref = fp.vertical_interpolate(
        ds_t_first,
        target="pressure",
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        source_orography=oro1_da,
        target_orography=oro2_da,
    )
    out_u_first = fp.vertical_interpolate(
        ds_u_first,
        target="pressure",
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        source_orography=oro1_vals,
        target_orography=oro2_vals,
    )
    for var in ("t", "u", "v"):
        np.testing.assert_allclose(
            out_u_first[var].values,
            out_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# #256 Item 3: remap_model_levels_3d post-regrid vertical axis adjustment
# ---------------------------------------------------------------------------


def test_remap_mapping_3d_post_regrid_vertical_axis_rank_change() -> None:
    from fullpos.grids import parse_grid

    ak, bk = _hybrid_6lvl()
    nlev = 6
    src_grid = parse_grid("F4")  # regular 2D (8, 16)
    tgt_grid = parse_grid("O4")  # 1D reduced octahedral (160,)
    regridder_2d_to_1d = fp.Regridder(src_grid, tgt_grid, method="linear")
    regridder_1d_to_2d = fp.Regridder(tgt_grid, src_grid, method="linear")

    rng = np.random.default_rng(2563)
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    t_canon = np.linspace(220.0, 290.0, nlev)[:, None, None] + rng.normal(
        0.0, 1.0, (nlev, nlat, nlon)
    )
    u_canon = rng.normal(5.0, 2.0, (nlev, nlat, nlon))
    v_canon = rng.normal(-3.0, 2.0, (nlev, nlat, nlon))
    q_canon = np.full((nlev, nlat, nlon), 0.005)
    sp_2d = np.full((nlat, nlon), 101000.0)
    tgt_p = np.array([30000.0, 70000.0], dtype=np.float64)

    # 2D (8, 16) -> 1D (80,) with horizontal axes preceding vertical_axis: (nlat, nlon, nlev)
    out_canon = fp.remap_model_levels_3d(
        {"t": t_canon, "u": u_canon, "v": v_canon, "q": q_canon, "sp": sp_2d},
        regridder=regridder_2d_to_1d,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        axis=(1, 2),
        vertical_axis=0,
    )
    out_h_first = fp.remap_model_levels_3d(
        {
            "t": np.transpose(t_canon, (1, 2, 0)),
            "u": np.transpose(u_canon, (1, 2, 0)),
            "v": np.transpose(v_canon, (1, 2, 0)),
            "q": np.transpose(q_canon, (1, 2, 0)),
            "sp": sp_2d,
        },
        regridder=regridder_2d_to_1d,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        axis=(0, 1),
        vertical_axis=2,
    )
    assert out_h_first["t"].shape == (tgt_grid.size, tgt_p.size)
    for var in ("t", "u", "v", "q"):
        np.testing.assert_allclose(
            out_h_first[var], out_canon[var].T, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Inverse rank change: 1D (npts,) -> 2D (nlat, nlon) with (npts, nlev) layout
    npts = tgt_grid.size
    t_1d_canon = np.linspace(220.0, 290.0, nlev)[:, None] + rng.normal(
        0.0, 1.0, (nlev, npts)
    )
    sp_1d = np.full((npts,), 100500.0)
    out_1d_canon = fp.remap_model_levels_3d(
        {"t": t_1d_canon, "sp": sp_1d},
        regridder=regridder_1d_to_2d,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        axis=1,
        vertical_axis=0,
    )
    out_1d_h_first = fp.remap_model_levels_3d(
        {"t": t_1d_canon.T, "sp": sp_1d},
        regridder=regridder_1d_to_2d,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        axis=0,
        vertical_axis=1,
    )
    assert out_1d_h_first["t"].shape == (nlat, nlon, tgt_p.size)
    np.testing.assert_allclose(
        out_1d_h_first["t"],
        np.transpose(out_1d_canon["t"], (1, 2, 0)),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# #256 Item 4: StreamingColumnIntegralAccumulator pressure factories
# ---------------------------------------------------------------------------


def test_streaming_column_integral_pressure_factories_axis_and_2d_bounds() -> None:
    xr = pytest.importorskip("xarray")

    nlev, ny, nx = 4, 2, 3
    ncol = ny * nx
    p_half = np.array([10000.0, 30000.0, 60000.0, 85000.0, 100000.0], dtype=np.float64)
    p_full = np.array([20000.0, 45000.0, 72500.0, 92500.0], dtype=np.float64)
    rng = np.random.default_rng(2564)
    q_col = rng.uniform(0.001, 0.015, size=(ncol, nlev))
    p_top_2d = np.full((ny, nx), 200.0)  # hPa
    p_bot_2d = np.full((ny, nx), 900.0)  # hPa
    pt_da = xr.DataArray(p_top_2d, dims=("y", "x"), attrs={"units": "hPa"})
    pb_da = xr.DataArray(p_bot_2d, dims=("y", "x"), attrs={"units": "hPa"})

    for factory_name, p_arg in (
        ("half_pressure_1d", p_half),
        ("full_pressure_1d", p_full),
    ):
        factory = getattr(StreamingColumnIntegralAccumulator, factory_name)
        ref = factory(
            "tcwv",
            ncol,
            p_arg,
            p_top=(p_top_2d * 100.0).reshape(-1),
            p_bottom=(p_bot_2d * 100.0).reshape(-1),
        )
        ref.update_scalar(0, nlev, q_col)

        acc_ax0 = factory(
            "tcwv", ncol, p_arg, p_top=pt_da, p_bottom=pb_da, vertical_axis=0
        )
        acc_ax0.update_scalar(0, 2, q_col.T.reshape(nlev, ny, nx)[:2])
        acc_ax0.update_scalar(2, 4, q_col.T.reshape(nlev, ny, nx)[2:])
        np.testing.assert_allclose(
            acc_ax0.finalize(), ref.finalize(), rtol=1e-12, atol=1e-12
        )

        acc_np2d = factory(
            "tcwv",
            ncol,
            p_arg,
            p_top=p_top_2d * 100.0,
            p_bottom=p_bot_2d * 100.0,
            vertical_axis=0,
        )
        acc_np2d.update_scalar(0, nlev, q_col.T.reshape(nlev, ny, nx))
        np.testing.assert_allclose(
            acc_np2d.finalize(), ref.finalize(), rtol=1e-12, atol=1e-12
        )

    # Chunked half & full pressure factories with vertical_axis=0
    p_half_3d = np.broadcast_to(p_half[:, None, None], (nlev + 1, ny, nx)).copy()
    p_full_3d = np.broadcast_to(p_full[:, None, None], (nlev, ny, nx)).copy()
    q_3d = q_col.T.reshape(nlev, ny, nx)

    ref_hc = StreamingColumnIntegralAccumulator.half_pressure_1d(
        "tcwv", ncol, p_half, p_top=20000.0, p_bottom=90000.0
    )
    ref_hc.update_scalar(0, nlev, q_col)
    acc_hc = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "tcwv", ncol, nlev, p_top=pt_da, p_bottom=pb_da, vertical_axis=0
    )
    acc_hc.update_scalar(2, 4, q_3d[2:], p_chunk=p_half_3d[2:])
    acc_hc.update_scalar(0, 2, q_3d[:2], p_chunk=p_half_3d[:3])
    np.testing.assert_allclose(
        acc_hc.finalize(), ref_hc.finalize(), rtol=1e-12, atol=1e-12
    )

    ref_fc = StreamingColumnIntegralAccumulator.full_pressure_1d(
        "tcwv", ncol, p_full, p_top=20000.0, p_bottom=90000.0
    )
    ref_fc.update_scalar(0, nlev, q_col)
    acc_fc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "tcwv", ncol, nlev, p_top=pt_da, p_bottom=pb_da, vertical_axis=0
    )
    acc_fc.update_scalar(2, 4, q_3d[2:], p_chunk=p_full_3d[2:])
    acc_fc.update_scalar(0, 2, q_3d[:2], p_chunk=p_full_3d[:2])
    np.testing.assert_allclose(
        acc_fc.finalize(), ref_fc.finalize(), rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# #256 Item 5 & #284 Item 5: Dataset.fp.streaming_budget contracts
# ---------------------------------------------------------------------------


def test_streaming_budget_phi_var_du_dv_and_1d_p_full_ps() -> None:
    xr = pytest.importorskip("xarray")

    ak, bk = _hybrid_4lvl()
    nlev, nx = 4, 3
    p_full_1d = np.array([20000.0, 45000.0, 70000.0, 92000.0], dtype=np.float64)
    p_full_desc = p_full_1d[::-1].copy()
    rng = np.random.default_rng(2565)

    ds = xr.Dataset(
        {
            "u": (("hybrid", "x"), rng.normal(3.0, 1.0, (nlev, nx))),
            "v": (("hybrid", "x"), rng.normal(-2.0, 1.0, (nlev, nx))),
            "q": (("hybrid", "x"), np.full((nlev, nx), 0.006)),
            "t": (
                ("hybrid", "x"),
                np.linspace(230.0, 290.0, nlev)[:, None] * np.ones((1, nx)),
            ),
            "sp": (("x",), np.array([98000.0, 100500.0, 102000.0])),
        },
        coords={"hybrid": np.arange(1, nlev + 1), "x": np.arange(nx)},
    )

    # #256 Item 5: nonexistent phi_var raises KeyError
    with pytest.raises(KeyError, match="no_such_phi"):
        ds.fp.streaming_budget(
            hybrid_coefficients=(ak, bk),
            surface_pressure="sp",
            phi_var="no_such_phi",
        )

    # #284 Item 5b: partial du without dv (or dv without du) raises ValueError
    with pytest.raises(ValueError, match="du and dv"):
        ds.fp.streaming_budget(hybrid_coefficients=(ak, bk), du=np.zeros((nx,)))
    with pytest.raises(ValueError, match="du and dv"):
        ds.fp.streaming_budget(hybrid_coefficients=(ak, bk), dv=np.zeros((nx,)))

    # #284 Item 5a: 1D p_full mode honors surface_pressure identically to 3D p_full
    for p_arr in (p_full_1d, p_full_desc):
        p_1d_da = xr.DataArray(p_arr, dims=("hybrid",), attrs={"units": "Pa"})
        p_3d_da = xr.DataArray(
            np.broadcast_to(p_arr[:, None], (nlev, nx)).copy(),
            dims=("hybrid", "x"),
            attrs={"units": "Pa"},
        )
        out_1d = ds.fp.streaming_budget(pressure=p_1d_da, surface_pressure="sp")
        out_3d = ds.fp.streaming_budget(pressure=p_3d_da, surface_pressure="sp")
        out_no_ps = ds.fp.streaming_budget(pressure=p_1d_da)
        for key in out_3d.data_vars:
            np.testing.assert_allclose(
                out_1d[key].values,
                out_3d[key].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        assert not np.allclose(out_1d["m_dry"].values, out_no_ps["m_dry"].values)


# ---------------------------------------------------------------------------
# #284 Item 1 + PR #306 follow-ups: Streaming accumulators lnsp/hPa & vertical_axis
# ---------------------------------------------------------------------------


def test_streaming_hybrid_factories_normalize_hpa_and_lnsp_and_expose_vertical_axis() -> (
    None
):
    xr = pytest.importorskip("xarray")

    ak, bk = _hybrid_6lvl()
    nlev = 6
    ncol = (
        6  # Intentionally equal to nlev to verify explicit vertical_axis disambiguation
    )
    ps_vals = np.array([98000.0, 99500.0, 100500.0, 101200.0, 101500.0, 102000.0])
    ps_pa = xr.DataArray(ps_vals, dims=("col",), attrs={"units": "Pa"})
    ps_hpa = xr.DataArray(ps_vals / 100.0, dims=("col",), attrs={"units": "hPa"})
    ps_lnsp = xr.DataArray(
        np.log(ps_vals),
        dims=("col",),
        name="lnsp",
        attrs={"GRIB_shortName": "lnsp"},
    )

    t_col = np.linspace(215.0, 298.0, nlev)[None, :] * np.ones((ncol, 1))
    q_col = np.linspace(1e-5, 0.015, nlev)[None, :] * np.ones((ncol, 1))
    u_col = np.linspace(25.0, 4.0, nlev)[None, :] * np.ones((ncol, 1))
    v_col = np.linspace(5.0, 1.0, nlev)[None, :] * np.ones((ncol, 1))
    cc_col = np.array([[0.0, 0.0, 0.2, 0.7, 0.8, 0.1]] * ncol, dtype=np.float64)

    # 1. HydrostaticStreamState.new_hybrid
    h_pa = HydrostaticStreamState.new_hybrid(ak, bk, ps_pa)
    h_hpa = HydrostaticStreamState.new_hybrid(ak, bk, ps_hpa)
    h_lnsp = HydrostaticStreamState.new_hybrid(ak, bk, ps_lnsp)
    for h_obj in (h_hpa, h_lnsp):
        assert h_obj.ncol == h_pa.ncol
        assert h_obj.nlev == h_pa.nlev
        assert h_obj.is_hybrid == h_pa.is_hybrid
        assert h_obj.n_pure_pressure == h_pa.n_pure_pressure
        assert h_obj.cursor_k == h_pa.cursor_k

    # 2. StreamingColumnIntegralAccumulator.hybrid
    c_pa = StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps_pa)
    c_hpa = StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps_hpa)
    c_lnsp = StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps_lnsp)
    for acc in (c_pa, c_hpa, c_lnsp):
        acc.update_scalar(0, nlev, q_col)
    np.testing.assert_allclose(
        c_hpa.finalize(), c_pa.finalize(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        c_lnsp.finalize(), c_pa.finalize(), rtol=1e-12, atol=1e-12
    )

    # 3. StreamingBudgetAccumulator.hybrid
    b_pa = StreamingBudgetAccumulator.hybrid(ak, bk, ps_pa)
    b_hpa = StreamingBudgetAccumulator.hybrid(ak, bk, ps_hpa)
    b_lnsp = StreamingBudgetAccumulator.hybrid(ak, bk, ps_lnsp)
    for acc in (b_pa, b_hpa, b_lnsp):
        acc.update(0, nlev, u_col, v_col, q_col, t_col)
    m_pa = b_pa.finalize()
    for key in m_pa:
        np.testing.assert_allclose(
            b_hpa.finalize()[key], m_pa[key], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            b_lnsp.finalize()[key], m_pa[key], rtol=1e-12, atol=1e-12
        )

    # 4. StreamingConservativeRemapAccumulator.hybrid_to_pressures
    tgt_ph = np.array([10000.0, 50000.0, 95000.0], dtype=np.float64)
    r_pa = StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps_pa, tgt_ph
    )
    r_hpa = StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps_hpa, tgt_ph
    )
    r_lnsp = StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps_lnsp, tgt_ph
    )
    for acc in (r_pa, r_hpa, r_lnsp):
        acc.update(0, nlev, q_col)
    np.testing.assert_allclose(
        r_hpa.finalize(), r_pa.finalize(), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        r_lnsp.finalize(), r_pa.finalize(), rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 5. StreamingVerticalInterpAccumulator.hybrid
    vi_pa = StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak, bk, ps_pa, [50000.0, 85000.0]
    )
    vi_hpa = StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak, bk, ps_hpa, [50000.0, 85000.0]
    )
    vi_lnsp = StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak, bk, ps_lnsp, [50000.0, 85000.0]
    )
    for acc in (vi_pa, vi_hpa, vi_lnsp):
        acc.update(0, nlev, t_col)
    np.testing.assert_allclose(
        vi_hpa.finalize(), vi_pa.finalize(), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vi_lnsp.finalize(), vi_pa.finalize(), rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 6. All 7 _EarlyExitHybridAccumulatorMixin subclasses: hPa + lnsp + explicit vertical_axis=0 on (nlev, ncol)
    u10 = np.full((ncol,), 5.0)
    v10 = np.full((ncol,), 2.0)
    su = np.full((ncol,), 8.0)
    sv = np.full((ncol,), 3.0)

    early_cases = [
        (
            StreamingFreezingLevelAccumulator,
            lambda p, **kw: StreamingFreezingLevelAccumulator.hybrid(ak, bk, p, **kw),
            (t_col, q_col),
        ),
        (
            StreamingCloudBaseAccumulator,
            lambda p, **kw: StreamingCloudBaseAccumulator.hybrid(ak, bk, p, **kw),
            (cc_col, t_col, q_col),
        ),
        (
            StreamingSrhAccumulator,
            lambda p, **kw: StreamingSrhAccumulator.hybrid(ak, bk, p, su, sv, **kw),
            (u_col, v_col, t_col, q_col),
        ),
        (
            StreamingWindGustAccumulator,
            lambda p, **kw: StreamingWindGustAccumulator.hybrid(
                ak, bk, p, u10, v10, **kw
            ),
            (u_col, v_col),
        ),
        (
            StreamingPrecipitationTypeAccumulator,
            lambda p, **kw: StreamingPrecipitationTypeAccumulator.hybrid(
                ak, bk, p, **kw
            ),
            (t_col, None, q_col),
        ),
        (
            StreamingCapeCinAccumulator,
            lambda p, **kw: StreamingCapeCinAccumulator.hybrid(ak, bk, p, **kw),
            (t_col, q_col),
        ),
        (
            StreamingTropopauseAccumulator,
            lambda p, **kw: StreamingTropopauseAccumulator.hybrid(ak, bk, p, **kw),
            (t_col, q_col),
        ),
    ]
    for _cls, ctor, fields in early_cases:
        a_pa = ctor(ps_pa)
        a_hpa = ctor(ps_hpa)
        a_lnsp = ctor(ps_lnsp)
        a_ax0 = ctor(ps_pa, vertical_axis=0)
        a_pa.update(0, nlev, *fields)
        a_hpa.update(0, nlev, *fields)
        a_lnsp.update(0, nlev, *fields)
        # Transpose square (ncol, nlev) -> (nlev, ncol) to exercise vertical_axis=0
        a_ax0.update(0, nlev, *(None if f is None else f.T.copy() for f in fields))

        out_pa = a_pa.finalize()
        out_hpa = a_hpa.finalize()
        out_lnsp = a_lnsp.finalize()
        out_ax0 = a_ax0.finalize()
        if isinstance(out_pa, dict):
            for k in out_pa:
                np.testing.assert_allclose(
                    out_hpa[k], out_pa[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )
                np.testing.assert_allclose(
                    out_lnsp[k], out_pa[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )
                np.testing.assert_allclose(
                    out_ax0[k], out_pa[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )
        else:
            np.testing.assert_allclose(
                out_hpa, out_pa, rtol=1e-12, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                out_lnsp, out_pa, rtol=1e-12, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                out_ax0, out_pa, rtol=1e-12, atol=1e-12, equal_nan=True
            )


# ---------------------------------------------------------------------------
# #284 Item 2: vertical_velocity non-trailing horiz axes & float64 promotion
# ---------------------------------------------------------------------------


def test_vertical_velocity_non_trailing_horiz_axes_and_f64_promotion() -> None:
    xr = pytest.importorskip("xarray")

    ak, bk = _hybrid_4lvl()
    ntime, nlev, nlat, nlon = 2, 4, 4, 5
    grid = fp.regular_latlon_grid(
        latitudes=np.linspace(60.0, -60.0, nlat),
        longitudes=np.linspace(0.0, 360.0, nlon, endpoint=False),
    )
    rng = np.random.default_rng(2842)
    u_canon = rng.normal(8.0, 3.0, (ntime, nlev, nlat, nlon))
    v_canon = rng.normal(-4.0, 2.0, (ntime, nlev, nlat, nlon))
    ps_canon = 96000.0 + 5000.0 * rng.random((ntime, nlat, nlon))

    # Canonical (time, lev, lat, lon) vs non-trailing (lat, lon, time, lev)
    w_canon = vertical_velocity(
        u=u_canon,
        v=v_canon,
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_canon,
        axis=1,
        auto_stream=False,
    )
    u_perm = np.transpose(u_canon, (2, 3, 0, 1))
    v_perm = np.transpose(v_canon, (2, 3, 0, 1))
    ps_perm = np.transpose(ps_canon, (1, 2, 0))

    for stream_flag in (False, True):
        w_perm = vertical_velocity(
            u=u_perm,
            v=v_perm,
            grid=grid,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_perm,
            axis=3,
            auto_stream=stream_flag,
        )
        np.testing.assert_allclose(
            np.transpose(w_perm, (2, 3, 0, 1)),
            w_canon,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # DataArray ("lat", "lon", "time", "hybrid") with ("lat", "lon", "time") ps
    u_da_perm = xr.DataArray(u_perm, dims=("lat", "lon", "time", "hybrid"))
    v_da_perm = xr.DataArray(v_perm, dims=("lat", "lon", "time", "hybrid"))
    ps_da_perm = xr.DataArray(ps_perm, dims=("lat", "lon", "time"))
    w_da_perm = vertical_velocity(
        u=u_da_perm,
        v=v_da_perm,
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da_perm,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        w_da_perm.transpose("time", "hybrid", "lat", "lon").values,
        w_canon,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # Mixed precision: float32 div + float64 aux -> float64 output (DataArray & NumPy, eager & streaming)
    div_64 = rng.normal(0.0, 1e-5, (ntime, nlev, nlat, nlon))
    ug_64 = rng.normal(0.0, 1e-6, (ntime, nlev, nlat, nlon))
    t_64 = rng.uniform(220.0, 295.0, (ntime, nlev, nlat, nlon))
    q_64 = rng.uniform(0.001, 0.015, (ntime, nlev, nlat, nlon))

    div_32 = div_64.astype(np.float32)
    div_da_32 = xr.DataArray(div_32, dims=("time", "hybrid", "lat", "lon"))
    ug_da_64 = xr.DataArray(ug_64, dims=("time", "hybrid", "lat", "lon"))
    t_da_64 = xr.DataArray(t_64, dims=("time", "hybrid", "lat", "lon"))
    q_da_64 = xr.DataArray(q_64, dims=("time", "hybrid", "lat", "lon"))
    ps_da = xr.DataArray(ps_canon, dims=("time", "lat", "lon"))

    for aux_name, aux_kw in (
        ("u_grad_lnps", {"u_grad_lnps": ug_da_64}),
        ("temperature", {"temperature": t_da_64, "output": "w"}),
        (
            "specific_humidity",
            {
                "temperature": t_da_64.astype(np.float32),
                "specific_humidity": q_da_64,
                "output": "w",
            },
        ),
    ):
        for stream_flag in (False, True):
            out_da = vertical_velocity(
                div_da_32,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                auto_stream=stream_flag,
                **aux_kw,
            )
            assert out_da.dtype == np.float64, (
                f"expected float64 for {aux_name} (stream={stream_flag})"
            )

        np_kw = {
            k: (v.values if hasattr(v, "values") else v) for k, v in aux_kw.items()
        }
        out_np = vertical_velocity(
            div_32,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_canon,
            axis=1,
            auto_stream=False,
            **np_kw,
        )
        assert out_np.dtype == np.float64


# ---------------------------------------------------------------------------
# #284 Item 3: model_level._resolve_optional_orography non-"time" batch dims
# ---------------------------------------------------------------------------


def test_model_level_orography_broadcasts_arbitrary_batch_dims() -> None:
    xr = pytest.importorskip("xarray")

    ak, bk = _hybrid_6lvl()
    nmem, nlev, nlat, nlon = 2, 6, 3, 4
    rng = np.random.default_rng(2843)
    t_vals = np.linspace(215.0, 290.0, nlev)[None, :, None, None] + rng.normal(
        0.0, 1.0, (nmem, nlev, nlat, nlon)
    )
    u_vals = rng.normal(5.0, 2.0, (nmem, nlev, nlat, nlon))
    v_vals = rng.normal(-2.0, 2.0, (nmem, nlev, nlat, nlon))
    q_vals = np.full((nmem, nlev, nlat, nlon), 0.005)
    sp_vals = 99000.0 + 1500.0 * rng.random((nmem, nlat, nlon))
    oro1_2d = 500.0 + 100.0 * rng.random((nlat, nlon))
    oro2_2d = 1200.0 + 200.0 * rng.random((nlat, nlon))

    coords = {
        "member": [0, 1],
        "hybrid": np.arange(1, nlev + 1),
        "lat": np.linspace(30.0, -30.0, nlat),
        "lon": np.linspace(0.0, 270.0, nlon),
    }
    ds = xr.Dataset(
        {
            "t": (("member", "hybrid", "lat", "lon"), t_vals),
            "u": (("member", "hybrid", "lat", "lon"), u_vals),
            "v": (("member", "hybrid", "lat", "lon"), v_vals),
            "q": (("member", "hybrid", "lat", "lon"), q_vals),
            "sp": (("member", "lat", "lon"), sp_vals),
        },
        coords=coords,
    )
    oro1_da = xr.DataArray(
        oro1_2d,
        dims=("lat", "lon"),
        coords={"lat": coords["lat"], "lon": coords["lon"]},
    )
    oro2_da = xr.DataArray(
        oro2_2d,
        dims=("lat", "lon"),
        coords={"lat": coords["lat"], "lon": coords["lon"]},
    )

    out_da_oro = fp.vertical_interpolate(
        ds,
        target="model_level",
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        source_orography=oro1_da,
        target_orography=oro2_da,
        lescale=True,
    )
    out_np_oro = fp.vertical_interpolate(
        ds,
        target="model_level",
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        source_orography=oro1_2d,
        target_orography=oro2_2d,
        lescale=True,
    )

    for m in range(nmem):
        ds_m = ds.isel(member=m)
        ref_m = fp.vertical_interpolate(
            ds_m,
            target="model_level",
            hybrid_coefficients=(ak, bk),
            target_hybrid_coefficients=(ak, bk),
            source_orography=oro1_da,
            target_orography=oro2_da,
            lescale=True,
        )
        for var in ("t", "u", "v", "q"):
            np.testing.assert_allclose(
                out_da_oro[var].isel(member=m).values,
                ref_m[var].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                out_np_oro[var].isel(member=m).values,
                ref_m[var].values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )


# ---------------------------------------------------------------------------
# #284 Item 4: column_cumsum Dataset attaches out_vdim coord on half_pressures
# ---------------------------------------------------------------------------


def test_column_cumsum_dataset_half_level_coord_parity() -> None:
    xr = pytest.importorskip("xarray")

    ph_hpa = xr.DataArray(
        np.array([100.0, 400.0, 700.0, 1000.0], dtype=np.float64),
        dims=("level_half",),
        attrs={"units": "hPa"},
    )
    da = xr.DataArray(np.ones((3, 2)), dims=("level", "x"), coords={"x": [0, 1]})
    ds = xr.Dataset({"q": da})

    da_out = fp.column_cumsum(da, half_pressures=ph_hpa, level_location="half")
    ds_out = fp.column_cumsum(ds, half_pressures=ph_hpa, level_location="half")

    assert "level_half" in da_out.coords
    assert "level_half" in ds_out.coords
    np.testing.assert_allclose(
        ds_out.coords["level_half"].values, da_out.coords["level_half"].values
    )
    assert ds_out.coords["level_half"].attrs.get("units") == "Pa"

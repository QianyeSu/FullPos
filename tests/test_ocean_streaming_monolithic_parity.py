"""Streaming vs monolithic parity for ``ocean_vertical_interpolate`` edge layouts."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos.ocean import ocean_vertical_interpolate as ovi


def test_isopycnal_1d_temperature_salinity_streaming_matches_monolithic() -> None:
    vals = np.linspace(1, 10, 12 * 8 * 8).reshape(12, 8, 8)
    temp = np.linspace(25, 5, 12)
    sal = np.full(12, 35.0)
    kw = dict(
        target="isopycnal", levels=[25.5, 26.5], temperature=temp, salinity=sal, axis=0
    )
    ref = ovi(vals, auto_stream=False, **kw)
    with fullpos.resource_budget(max_mem=4096):
        got = ovi(vals, auto_stream=None, **kw)
    forced = ovi(vals, auto_stream=True, **kw)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(forced, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_isopycnal_ignores_bathymetry_in_all_modes() -> None:
    bathy = np.full((4, 4), 5.0)
    bathy[0, 0] = 0.0
    v = np.linspace(1, 5, 320).reshape(20, 4, 4)
    t = np.linspace(25, 5, 20)[:, None, None] * np.ones((20, 4, 4))
    s = np.full((20, 4, 4), 35.0)
    kw = dict(
        target="isopycnal", levels=[25.5, 26.5], temperature=t, salinity=s, axis=0
    )
    ref = ovi(v, auto_stream=False, **kw)
    assert not np.isnan(ref).any()
    for mode in (False, True, None):
        got = ovi(v, bathymetry=bathy, auto_stream=mode, **kw)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_conservative_edges_with_distinct_vertical_dim_names() -> None:
    rng = np.random.default_rng(0)
    da = xr.DataArray(rng.random((6, 3, 3)), dims=("deptht", "y", "x"))
    se = xr.DataArray(
        np.broadcast_to(np.linspace(0, 60, 7)[:, None, None], (7, 3, 3)).copy(),
        dims=("depth_w", "y", "x"),
    )
    de = xr.DataArray(
        np.broadcast_to(np.linspace(0, 60, 5)[:, None, None], (5, 3, 3)).copy(),
        dims=("z_out_w", "y", "x"),
    )
    kw = dict(target="depth", method="conservative", source_edges=se, target_edges=de)
    ref = ovi(da, auto_stream=False, **kw)
    got = ovi(da, auto_stream=True, **kw)
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref), rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("shape_yx", [(5, 5), (4, 7)])
def test_renamed_vdim_transposed_aux_parity_all_modes(
    shape_yx: tuple[int, int],
) -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(462)
    ny, nx = shape_yx
    nz = 6
    nout = 4

    vals_np = rng.normal(15.0, 4.0, size=(nz, ny, nx))
    # Distinct per-(y, x) depth columns so any transpose error diverges immediately.
    y_off = np.arange(ny, dtype=np.float64)[:, None] * 1.5
    x_off = np.arange(nx, dtype=np.float64)[None, :] * 0.4
    sz_canon = (
        np.linspace(5.0, 100.0, nz)[:, None, None]
        + y_off[None, :, :]
        + x_off[None, :, :]
    )
    dz_canon = (
        np.linspace(12.0, 85.0, nout)[:, None, None]
        + 0.5 * y_off[None, :, :]
        + x_off[None, :, :]
    )
    se_canon = (
        np.linspace(0.0, 110.0, nz + 1)[:, None, None]
        + y_off[None, :, :]
        + x_off[None, :, :]
    )
    de_canon = (
        np.linspace(0.0, 110.0, nout + 1)[:, None, None]
        + 0.5 * y_off[None, :, :]
        + x_off[None, :, :]
    )
    bathy_canon = 75.0 + y_off * 3.0 - x_off * 2.0

    da_vals = xr.DataArray(vals_np, dims=("depth", "y", "x"))
    da_sz_trans = xr.DataArray(
        np.transpose(sz_canon, (1, 0, 2)).copy(), dims=("y", "z_in", "x")
    )
    da_dz_trans = xr.DataArray(
        np.transpose(dz_canon, (0, 2, 1)).copy(), dims=("z_out", "x", "y")
    )
    da_se_trans = xr.DataArray(
        np.transpose(se_canon, (1, 0, 2)).copy(), dims=("y", "depth_w", "x")
    )
    da_de_trans = xr.DataArray(
        np.transpose(de_canon, (0, 2, 1)).copy(), dims=("z_out_w", "x", "y")
    )
    da_bathy_trans = xr.DataArray(bathy_canon.T.copy(), dims=("x", "y"))

    # Reference with canonical dim order
    ref_depth = ovi(
        da_vals,
        target="depth",
        method="pchip",
        source_depth=xr.DataArray(sz_canon, dims=("depth", "y", "x")),
        target_depth=xr.DataArray(dz_canon, dims=("depth", "y", "x")),
        bathymetry=xr.DataArray(bathy_canon, dims=("y", "x")),
        auto_stream=False,
    )
    ref_cons = ovi(
        da_vals,
        target="depth",
        method="conservative",
        source_edges=xr.DataArray(se_canon, dims=("depth", "y", "x")),
        target_edges=xr.DataArray(de_canon, dims=("depth", "y", "x")),
        bathymetry=xr.DataArray(bathy_canon, dims=("y", "x")),
        auto_stream=False,
    )

    for method, ref_da, extra_kw in (
        (
            "pchip",
            ref_depth,
            {"source_depth": da_sz_trans, "target_depth": da_dz_trans},
        ),
        (
            "conservative",
            ref_cons,
            {"source_edges": da_se_trans, "target_edges": da_de_trans},
        ),
    ):
        mono = ovi(
            da_vals,
            target="depth",
            method=method,
            bathymetry=da_bathy_trans,
            auto_stream=False,
            **extra_kw,
        )
        streamed = ovi(
            da_vals,
            target="depth",
            method=method,
            bathymetry=da_bathy_trans,
            auto_stream=True,
            **extra_kw,
        )

        da_vals_1c = da_vals.chunk({"depth": nz, "y": 3, "x": 3})
        da_vals_mc = da_vals.chunk({"depth": 3, "y": 3, "x": 3})
        kw_1c = {
            k: v.chunk({v.dims[0]: v.shape[0], v.dims[1]: 3, v.dims[2]: 3})
            for k, v in extra_kw.items()
        }
        kw_mc = {
            k: v.chunk({v.dims[0]: 3, v.dims[1]: 3, v.dims[2]: 3})
            for k, v in extra_kw.items()
        }
        bathy_dask = da_bathy_trans.chunk({"x": 3, "y": 3})

        dask_1c = ovi(
            da_vals_1c, target="depth", method=method, bathymetry=bathy_dask, **kw_1c
        ).compute()
        dask_mc = ovi(
            da_vals_mc, target="depth", method=method, bathymetry=bathy_dask, **kw_mc
        ).compute()

        ref_arr = np.asarray(ref_da)
        for got_da in (mono, streamed, dask_1c, dask_mc):
            np.testing.assert_allclose(
                np.asarray(got_da), ref_arr, rtol=1e-13, atol=1e-13, equal_nan=True
            )

    # 4D ("time", "depth", "y", "x") with 3D transposed auxiliary ("y", "depth_w", "x") in Dask single-chunk
    v4 = np.stack([vals_np, vals_np + 2.0], axis=0)
    da4 = xr.DataArray(v4, dims=("time", "depth", "y", "x")).chunk(
        {"time": 1, "depth": nz, "y": 3, "x": 3}
    )
    sz4_dask = da_sz_trans.chunk({"y": 3, "z_in": nz, "x": 3})
    dz4_dask = da_dz_trans.chunk({"z_out": nout, "x": 3, "y": 3})
    ref4 = np.stack([np.asarray(ref_depth), np.asarray(ref_depth) + 2.0], axis=0)
    got4 = ovi(
        da4,
        target="depth",
        method="pchip",
        source_depth=sz4_dask,
        target_depth=dz4_dask,
        bathymetry=da_bathy_trans.chunk({"x": 3, "y": 3}),
    ).compute()
    np.testing.assert_allclose(
        np.asarray(got4), ref4, rtol=1e-13, atol=1e-13, equal_nan=True
    )


def test_shallow_negative_upward_infer_positive_down_parity() -> None:
    pytest.importorskip("dask.array")
    z_shallow = np.array([-0.2, -0.5, -0.8], dtype=np.float64)
    dst_shallow = np.array([-0.35, -0.75], dtype=np.float64)
    vals = np.broadcast_to(
        np.array([10.0, 20.0, 30.0])[:, None, None], (3, 4, 5)
    ).copy()
    bathy = np.full((4, 5), 0.6, dtype=np.float64)
    bathy[0, 0] = 0.0

    ref = ovi(
        vals,
        target="depth",
        levels=dst_shallow,
        source_depth=z_shallow,
        bathymetry=bathy,
        axis=0,
        positive="up",
        auto_stream=False,
    )
    assert np.all(np.isnan(ref[:, 0, 0]))
    assert np.all(np.isnan(ref[1, 1:, :]))
    np.testing.assert_allclose(ref[0, 1, 1], 15.0, rtol=1e-13, atol=1e-13)

    mono_auto = ovi(
        vals,
        target="depth",
        levels=dst_shallow,
        source_depth=z_shallow,
        bathymetry=bathy,
        axis=0,
        positive="auto",
        auto_stream=False,
    )
    forced_stream = ovi(
        vals,
        target="depth",
        levels=dst_shallow,
        source_depth=z_shallow,
        bathymetry=bathy,
        axis=0,
        positive="auto",
        auto_stream=True,
    )
    with fullpos.resource_budget(max_mem=64):
        budget_stream = ovi(
            vals,
            target="depth",
            levels=dst_shallow,
            source_depth=z_shallow,
            bathymetry=bathy,
            axis=0,
            positive="auto",
            auto_stream=None,
        )

    da_vals = xr.DataArray(vals, dims=("depth", "y", "x"))
    da_z = xr.DataArray(z_shallow, dims=("depth",))
    da_b = xr.DataArray(bathy, dims=("y", "x"))
    dask_1c = ovi(
        da_vals.chunk({"depth": 3, "y": 2, "x": 3}),
        target="depth",
        levels=dst_shallow,
        source_depth=da_z,
        bathymetry=da_b.chunk({"y": 2, "x": 3}),
        positive="auto",
    ).compute()
    dask_mc = ovi(
        da_vals.chunk({"depth": 2, "y": 2, "x": 3}),
        target="depth",
        levels=dst_shallow,
        source_depth=da_z.chunk({"depth": 2}),
        bathymetry=da_b.chunk({"y": 2, "x": 3}),
        positive="auto",
    ).compute()

    # Conservative with inferred edges on shallow negative-upward centers
    cons_ref = ovi(
        vals,
        target="depth",
        method="conservative",
        levels=dst_shallow,
        source_depth=z_shallow,
        bathymetry=bathy,
        axis=0,
        positive="up",
        auto_stream=False,
    )
    cons_auto = ovi(
        vals,
        target="depth",
        method="conservative",
        levels=dst_shallow,
        source_depth=z_shallow,
        bathymetry=bathy,
        axis=0,
        positive="auto",
        auto_stream=True,
    )
    np.testing.assert_allclose(
        cons_auto, cons_ref, rtol=1e-13, atol=1e-13, equal_nan=True
    )

    for got in (
        mono_auto,
        forced_stream,
        budget_stream,
        np.asarray(dask_1c),
        np.asarray(dask_mc),
    ):
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13, equal_nan=True)

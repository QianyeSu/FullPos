"""Regression parity tests for ocean, ocean C-grid, and surface wrappers."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos._xarray_compat import is_dask_array
from fullpos.surface import masked_regrid_data_array, masked_regrid_values

xr = pytest.importorskip("xarray")
da = pytest.importorskip("dask.array")


def _make_sample_cgrid(ny: int = 8, nx: int = 12) -> fp.ArakawaCGrid:
    lats = np.linspace(-20.0, 20.0, ny)
    lons = np.linspace(0.0, 50.0, nx)
    lon2d, lat2d = np.meshgrid(lons, lats)
    tmask = np.ones((ny, nx), dtype=bool)
    tmask[0, :2] = False
    return fp.ArakawaCGrid(
        t_lat=lat2d, t_lon=lon2d, tmask=tmask, periodic_x=True, north_fold="none"
    )


# ---------------------------------------------------------------------------
# #197: 1D NumPy auxiliary arrays when nlev == da.ndim
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nx", [4, 6])
@pytest.mark.parametrize("use_dask", [False, True])
def test_ocean_1d_numpy_aux_when_nlev_equals_ndim_197(nx: int, use_dask: bool) -> None:
    nt, nz, ny = 2, 4, 3
    z_src = np.array([10.0, 50.0, 150.0, 350.0], dtype=np.float64)
    z_dst = np.array([25.0, 100.0, 200.0, 300.0], dtype=np.float64)
    src_edges = np.array([0.0, 30.0, 100.0, 250.0, 450.0], dtype=np.float64)
    dst_edges = np.array([0.0, 50.0, 150.0, 300.0, 450.0], dtype=np.float64)
    src_th = np.diff(src_edges)
    dst_th = np.diff(dst_edges)

    base = np.broadcast_to(z_src[None, :, None, None], (nt, nz, ny, nx)).copy()
    base = base + np.arange(nx, dtype=np.float64)[None, None, None, :]
    data_np = xr.DataArray(
        base,
        dims=("time", "deptht", "y", "x"),
        coords={
            "time": np.arange(nt),
            "deptht": z_src,
            "y": np.arange(ny),
            "x": np.arange(nx),
        },
    )
    data = (
        data_np.chunk({"time": 1, "deptht": 2, "y": 2, "x": 2}) if use_dask else data_np
    )

    z_src_da = xr.DataArray(z_src, dims=("deptht",))
    z_dst_da = xr.DataArray(z_dst, dims=("deptht",))
    th_src_da = xr.DataArray(src_th, dims=("deptht",))
    th_dst_da = xr.DataArray(dst_th, dims=("deptht",))

    ref_lin = fp.ocean_vertical_interpolate(
        data_np, source_depth=z_src_da, target_depth=z_dst_da, method="linear"
    )
    got_lin = fp.ocean_vertical_interpolate(
        data,
        source_depth=z_src,
        target_depth=z_dst,
        method="linear",
        auto_stream=use_dask,
    )
    if use_dask:
        assert is_dask_array(got_lin.data)
        got_lin = got_lin.compute()
    np.testing.assert_allclose(
        got_lin.values, ref_lin.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ref_cons = fp.ocean_vertical_interpolate(
        data_np,
        source_thickness=th_src_da,
        target_thickness=th_dst_da,
        method="conservative",
    )
    got_cons = fp.ocean_vertical_interpolate(
        data,
        source_thickness=src_th,
        target_thickness=dst_th,
        method="conservative",
        auto_stream=use_dask,
    )
    if use_dask:
        assert is_dask_array(got_cons.data)
        got_cons = got_cons.compute()
    np.testing.assert_allclose(
        got_cons.values, ref_cons.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# #250: Dask streaming chunks[d], conservative per-column NumPy, sigma_to_depth, Dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("nout", [1, 3])
def test_ocean_lazy_vertical_dst_chunks_and_singleton_broadcast_250(
    axis: int, nout: int
) -> None:
    nz, ny, nx = 4, 4, 4
    z_src = np.array([0.0, 50.0, 150.0, 300.0], dtype=np.float64)
    base_yx = np.broadcast_to(z_src[:, None, None], (nz, ny, nx)).copy()
    if axis == 0:
        dims = ("depth", "y", "x")
        vals_np = base_yx
        chunks = (2, 2, 2)
    elif axis == 1:
        dims = ("y", "depth", "x")
        vals_np = np.moveaxis(base_yx, 0, 1).copy()
        chunks = (2, 2, 2)
    else:
        dims = ("y", "x", "depth")
        vals_np = np.moveaxis(base_yx, 0, -1).copy()
        chunks = (2, 2, 2)

    if nout == 1:
        tgt_yx = np.empty((1, ny, nx), dtype=np.float64)
        tgt_yx[:, :2, :] = 25.0
        tgt_yx[:, 2:, :] = 225.0
        tgt_np = np.moveaxis(tgt_yx, 0, axis)
        tgt_da = xr.DataArray(
            da.from_array(
                tgt_np, chunks=tuple(1 if i == (axis % 3) else 2 for i in range(3))
            ),
            dims=tuple("target_depth" if d == "depth" else d for d in dims),
        )
        # Re-use source vertical dim name for explicit target DataArray alignment
        tgt_da = tgt_da.rename({"target_depth": "depth"})
    else:
        # Asymmetric singleton broadcast over y (size 1) while x varies (size nx)
        tgt_1d = np.array([25.0, 100.0, 225.0], dtype=np.float64)
        x_off = np.linspace(0.0, 20.0, nx)[None, None, :]
        tgt_yx = tgt_1d[:, None, None] + x_off  # (nout, 1, nx)
        tgt_np = np.moveaxis(tgt_yx, 0, axis)
        tgt_chunks = tuple(
            (nout,) if i == (axis % 3) else ((1,) if tgt_np.shape[i] == 1 else (2, 2))
            for i in range(3)
        )
        tgt_da = xr.DataArray(da.from_array(tgt_np, chunks=tgt_chunks), dims=dims)

    vals_da = xr.DataArray(
        da.from_array(vals_np, chunks=chunks),
        dims=dims,
        coords={"depth": z_src},
    )
    if nout == 1:
        eager_tgt = tgt_da.compute()
    else:
        tgt_full_shape = tuple(nout if i == (axis % 3) else 4 for i in range(3))
        eager_tgt = xr.DataArray(
            np.broadcast_to(tgt_np, tgt_full_shape).copy(), dims=dims
        )
    eager = fp.ocean_vertical_interpolate(
        vals_da.compute(), target_depth=eager_tgt, method="linear"
    )
    lazy = fp.ocean_vertical_interpolate(
        vals_da, target_depth=tgt_da, method="linear", auto_stream=True
    )
    assert is_dask_array(lazy.data)
    np.testing.assert_allclose(
        lazy.compute().values, eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    if nout > 1:
        eager_stream = fp.ocean_vertical_interpolate(
            vals_da.compute(),
            target_depth=tgt_da.compute(),
            method="linear",
            auto_stream=True,
        )
        np.testing.assert_allclose(
            eager_stream.values, eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_ocean_conservative_dask_per_column_numpy_targets_250() -> None:
    nz, ny, nx = 4, 4, 4
    z_src = np.array([25.0, 100.0, 200.0, 325.0], dtype=np.float64)
    src_edges = np.array([0.0, 50.0, 150.0, 250.0, 400.0], dtype=np.float64)
    vals_np = np.broadcast_to(z_src[:, None, None], (nz, ny, nx)).copy()
    vals_np += np.arange(ny, dtype=np.float64)[None, :, None]

    vals_da = xr.DataArray(
        da.from_array(vals_np, chunks=(2, 2, 2)),
        dims=("depth", "y", "x"),
        coords={"depth": z_src},
    )

    dst_edges_3d = np.broadcast_to(
        np.array([0.0, 100.0, 300.0], dtype=np.float64)[:, None, None], (3, ny, nx)
    ).copy()
    dst_edges_3d[1, 2:, :] = 140.0
    dst_th_3d = np.diff(dst_edges_3d, axis=0)
    dst_centers_3d = 0.5 * (dst_edges_3d[:-1] + dst_edges_3d[1:])

    for kw in (
        {"target_edges": dst_edges_3d},
        {"target_thickness": dst_th_3d},
        {"target_depth": dst_centers_3d},
    ):
        eager = fp.ocean_vertical_interpolate(
            vals_da.compute(), source_edges=src_edges, method="conservative", **kw
        )
        lazy = fp.ocean_vertical_interpolate(
            vals_da,
            source_edges=src_edges,
            method="conservative",
            auto_stream=True,
            **kw,
        )
        assert is_dask_array(lazy.data)
        np.testing.assert_allclose(
            lazy.compute().values, eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize("target_dask", [False, True])
def test_ocean_1d_dataarray_targets_distinct_dim_names(target_dask: bool) -> None:
    nz, ny, nx = 4, 4, 4
    z_src = np.array([25.0, 100.0, 200.0, 325.0], dtype=np.float64)
    src_edges = np.array([0.0, 50.0, 150.0, 250.0, 400.0], dtype=np.float64)
    dst_edges = np.array([0.0, 110.0, 290.0], dtype=np.float64)
    dst_z = np.array([40.0, 180.0, 260.0], dtype=np.float64)

    vals_np = np.broadcast_to(z_src[:, None, None], (nz, ny, nx)).copy()
    vals_np += np.arange(nx, dtype=np.float64)[None, None, :]
    vals_da = xr.DataArray(
        da.from_array(vals_np, chunks=(2, 2, 2)),
        dims=("depth", "y", "x"),
        coords={"depth": z_src},
    )

    def _mk_1d(arr: np.ndarray, dim_name: str) -> xr.DataArray:
        return xr.DataArray(
            da.from_array(arr, chunks=(2,)) if target_dask else arr,
            dims=(dim_name,),
        )

    # 1. Conservative with 1D DataArray target_edges / target_thickness / source_edges
    src_e_da = _mk_1d(src_edges, "src_edges")
    dst_e_da = _mk_1d(dst_edges, "target_edges")
    dst_th_da = _mk_1d(np.diff(dst_edges), "target_thickness")
    for kw in ({"target_edges": dst_e_da}, {"target_thickness": dst_th_da}):
        eager = fp.ocean_vertical_interpolate(
            vals_da.compute(),
            source_edges=src_edges,
            method="conservative",
            **{k: v.compute() for k, v in kw.items()},
        )
        lazy = fp.ocean_vertical_interpolate(
            vals_da,
            source_edges=src_e_da,
            method="conservative",
            auto_stream=True,
            **kw,
        )
        assert is_dask_array(lazy.data)
        np.testing.assert_allclose(
            lazy.compute().values, eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 2. Linear & PCHIP with 1D DataArray target_depth / source_depth
    src_z_da = _mk_1d(z_src, "src_depth")
    dst_z_da = _mk_1d(dst_z, "target_depth")
    for method in ("linear", "pchip"):
        eager = fp.ocean_vertical_interpolate(
            vals_da.compute(), source_depth=z_src, target_depth=dst_z, method=method
        )
        lazy = fp.ocean_vertical_interpolate(
            vals_da,
            source_depth=src_z_da,
            target_depth=dst_z_da,
            method=method,
            auto_stream=True,
        )
        assert is_dask_array(lazy.data)
        np.testing.assert_allclose(
            lazy.compute().values, eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_ocean_singleton_horizontal_numpy_aux_slicing() -> None:
    nz, ny, nx = 4, 4, 4
    z_src = np.array([25.0, 100.0, 200.0, 325.0], dtype=np.float64)
    src_edges = np.array([0.0, 50.0, 150.0, 250.0, 400.0], dtype=np.float64)
    vals_np = np.broadcast_to(z_src[:, None, None], (nz, ny, nx)).copy()
    vals_np += np.arange(nx, dtype=np.float64)[None, None, :]

    vals_da = xr.DataArray(
        da.from_array(vals_np, chunks=(2, 2, 2)),
        dims=("depth", "y", "x"),
        coords={"depth": z_src},
    )

    # Size-1 broadcast along y (shape (3, 1, nx)) and along x (shape (3, ny, 1))
    dst_edges_y1 = np.broadcast_to(
        np.array([0.0, 100.0, 300.0], dtype=np.float64)[:, None, None], (3, 1, nx)
    ).copy()
    dst_edges_y1[1, 0, :] += np.arange(nx, dtype=np.float64) * 10.0

    dst_edges_x1 = np.broadcast_to(
        np.array([0.0, 120.0, 320.0], dtype=np.float64)[:, None, None], (3, ny, 1)
    ).copy()
    dst_edges_x1[1, :, 0] += np.arange(ny, dtype=np.float64) * 10.0

    for dst_e_singleton, full_shape in (
        (dst_edges_y1, (3, ny, nx)),
        (dst_edges_x1, (3, ny, nx)),
    ):
        eager = fp.ocean_vertical_interpolate(
            vals_da.compute(),
            source_edges=src_edges,
            target_edges=np.broadcast_to(dst_e_singleton, full_shape).copy(),
            method="conservative",
        )
        lazy = fp.ocean_vertical_interpolate(
            vals_da,
            source_edges=src_edges,
            target_edges=dst_e_singleton,
            method="conservative",
            auto_stream=True,
        )
        assert is_dask_array(lazy.data)
        np.testing.assert_allclose(
            lazy.compute().values, eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # Also singleton-y bathymetry and linear target_depth
    bathy_y1 = np.full((1, nx), 280.0, dtype=np.float64)
    dst_z_y1 = (
        np.array([50.0, 220.0], dtype=np.float64)[:, None, None]
        + np.arange(nx)[None, None, :] * 5.0
    )
    eager_lin = fp.ocean_vertical_interpolate(
        vals_da.compute(),
        source_depth=z_src,
        target_depth=np.broadcast_to(dst_z_y1, (2, ny, nx)).copy(),
        bathymetry=np.broadcast_to(bathy_y1, (ny, nx)).copy(),
        method="linear",
    )
    lazy_lin = fp.ocean_vertical_interpolate(
        vals_da,
        source_depth=z_src,
        target_depth=dst_z_y1,
        bathymetry=bathy_y1,
        method="linear",
        auto_stream=True,
    )
    assert is_dask_array(lazy_lin.data)
    np.testing.assert_allclose(
        lazy_lin.compute().values,
        eager_lin.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("use_dask", [False, True])
def test_ocean_sigma_to_depth_aligns_ssh_dims_250(use_dask: bool) -> None:
    s = np.array([-1.0, -0.5, 0.0], dtype=np.float64)
    bathy_np = np.full((3, 4), 100.0, dtype=np.float64)
    ssh_np = np.arange(12, dtype=np.float64).reshape((3, 4)) * 0.1

    bathy = xr.DataArray(
        da.from_array(bathy_np, chunks=(2, 2)) if use_dask else bathy_np,
        dims=("y", "x"),
    )
    ssh_yx = xr.DataArray(
        da.from_array(ssh_np, chunks=(2, 2)) if use_dask else ssh_np,
        dims=("y", "x"),
    )
    ssh_xy = ssh_yx.transpose("x", "y")

    z_ok = fp.ocean_sigma_to_depth(s, bathy, ssh=ssh_yx)
    z_tr = fp.ocean_sigma_to_depth(s, bathy, ssh=ssh_xy)
    assert z_tr.dims == z_ok.dims == ("sigma", "y", "x")
    z_ok_v = z_ok.compute().values if use_dask else z_ok.values
    z_tr_v = z_tr.compute().values if use_dask else z_tr.values
    assert np.array_equal(z_tr_v, z_ok_v, equal_nan=True)

    # Also test square (3, 3) grid where shape alone cannot catch silent transposition
    bathy_sq = xr.DataArray(np.full((3, 3), 100.0), dims=("y", "x"))
    ssh_sq = xr.DataArray(
        np.arange(9, dtype=np.float64).reshape((3, 3)), dims=("y", "x")
    )
    z_sq_ok = fp.ocean_sigma_to_depth(s, bathy_sq, ssh=ssh_sq)
    z_sq_tr = fp.ocean_sigma_to_depth(s, bathy_sq, ssh=ssh_sq.transpose("x", "y"))
    assert np.array_equal(z_sq_tr.values, z_sq_ok.values, equal_nan=True)


def test_ocean_dataset_mixed_dim_orders_per_variable_aux_250() -> None:
    nz, ny, nx = 4, 3, 5
    z_1d = np.array([10.0, 50.0, 150.0, 300.0], dtype=np.float64)
    z_3d = np.broadcast_to(z_1d[:, None, None], (nz, ny, nx)).copy()
    z_3d += np.arange(nx, dtype=np.float64)[None, None, :] * 2.0
    dst_z = xr.DataArray(
        np.broadcast_to(
            np.array([25.0, 120.0], dtype=np.float64)[:, None, None], (2, ny, nx)
        ).copy()
        + np.arange(ny, dtype=np.float64)[None, :, None] * 5.0,
        dims=("depth", "y", "x"),
    )
    a_da = xr.DataArray(z_3d + 1.0, dims=("depth", "y", "x"))
    b_da = xr.DataArray(np.moveaxis(z_3d + 2.0, 1, 2), dims=("depth", "x", "y"))
    ds = xr.Dataset({"a": a_da, "b": b_da})
    src_da = xr.DataArray(z_3d, dims=("depth", "y", "x"))

    out_ds = fp.ocean_vertical_interpolate(
        ds, source_depth=src_da, target_depth=dst_z, method="linear", auto_stream=False
    )
    ref_a = fp.ocean_vertical_interpolate(
        a_da,
        source_depth=src_da,
        target_depth=dst_z,
        method="linear",
        auto_stream=False,
    )
    ref_b = fp.ocean_vertical_interpolate(
        b_da,
        source_depth=src_da,
        target_depth=dst_z,
        method="linear",
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_ds["a"].values, ref_a.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_ds["b"].values, ref_b.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Also conservative with differing variable dim orders
    src_e = xr.DataArray(
        np.broadcast_to(
            np.array([0.0, 40.0, 100.0, 220.0, 400.0])[:, None, None], (nz + 1, ny, nx)
        ).copy()
        + np.arange(nx, dtype=np.float64)[None, None, :],
        dims=("depth", "y", "x"),
    )
    dst_e = xr.DataArray(
        np.broadcast_to(
            np.array([0.0, 120.0, 400.0])[:, None, None], (3, ny, nx)
        ).copy()
        + np.arange(ny, dtype=np.float64)[None, :, None],
        dims=("depth", "y", "x"),
    )
    out_cons = fp.ocean_vertical_interpolate(
        ds,
        source_edges=src_e,
        target_edges=dst_e,
        method="conservative",
        auto_stream=False,
    )
    ref_cons_b = fp.ocean_vertical_interpolate(
        b_da,
        source_edges=src_e,
        target_edges=dst_e,
        method="conservative",
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_cons["b"].values, ref_cons_b.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# #219 & #243: ocean_cgrid Dask/eager e3*, cubic shapes, axis=-1 & permutations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_mode", ["rect", "cubic"])
@pytest.mark.parametrize("axis", [(0, 1), (1, 0), (0, 2)])
def test_ocean_cgrid_dask_and_cubic_e3_non_trailing_axes_219(
    shape_mode: str, axis: tuple[int, int]
) -> None:
    if shape_mode == "rect":
        ny, nx, nz = 8, 12, 3
    else:
        ny, nx, nz = 8, 8, 8
    cg = _make_sample_cgrid(ny, nx)
    rng = np.random.default_rng(17)
    u_canon = rng.standard_normal((nz, ny, nx))
    v_canon = rng.standard_normal((nz, ny, nx))
    e3u_canon = 10.0 + rng.uniform(0.5, 4.0, size=(nz, ny, nx))
    e3v_canon = 10.0 + rng.uniform(0.5, 4.0, size=(nz, ny, nx))
    e3t_canon = 10.0 + rng.uniform(0.5, 4.0, size=(nz, ny, nx))

    lead_ax = next(i for i in range(3) if i not in axis)
    inv_perm = (lead_ax, axis[0], axis[1])
    u_perm = np.moveaxis(u_canon, (0, 1, 2), inv_perm).copy()
    v_perm = np.moveaxis(v_canon, (0, 1, 2), inv_perm).copy()
    e3u_perm = np.moveaxis(e3u_canon, (0, 1, 2), inv_perm).copy()
    e3v_perm = np.moveaxis(e3v_canon, (0, 1, 2), inv_perm).copy()
    e3t_perm = np.moveaxis(e3t_canon, (0, 1, 2), inv_perm).copy()

    chunks = tuple(
        max(1, s // 2) if i == lead_ax else s for i, s in enumerate(u_perm.shape)
    )
    u_d = da.from_array(u_perm, chunks=chunks)
    v_d = da.from_array(v_perm, chunks=chunks)
    e3u_d = da.from_array(e3u_perm, chunks=chunks)
    e3v_d = da.from_array(e3v_perm, chunks=chunks)
    e3t_d = da.from_array(e3t_perm, chunks=chunks)

    # 1. cgrid_divergence
    ref_div = np.moveaxis(
        fp.cgrid_divergence(
            u_canon, v_canon, cg, e3u=e3u_canon, e3v=e3v_canon, e3t=e3t_canon
        ),
        (0, 1, 2),
        inv_perm,
    )
    eager_div = fp.cgrid_divergence(
        u_perm, v_perm, cg, e3u=e3u_perm, e3v=e3v_perm, e3t=e3t_perm, axis=axis
    )
    lazy_div = fp.cgrid_divergence(
        u_d, v_d, cg, e3u=e3u_d, e3v=e3v_d, e3t=e3t_d, axis=axis
    )
    assert is_dask_array(lazy_div)
    np.testing.assert_allclose(
        eager_div, ref_div, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        lazy_div.compute(), ref_div, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2. cgrid_to_agrid
    ref_ua, ref_va = fp.cgrid_to_agrid(
        u_canon, v_canon, cg, e3u=e3u_canon, e3v=e3v_canon
    )
    ref_ua = np.moveaxis(ref_ua, (0, 1, 2), inv_perm)
    ref_va = np.moveaxis(ref_va, (0, 1, 2), inv_perm)
    eager_ua, eager_va = fp.cgrid_to_agrid(
        u_perm, v_perm, cg, e3u=e3u_perm, e3v=e3v_perm, axis=axis
    )
    lazy_ua, lazy_va = fp.cgrid_to_agrid(u_d, v_d, cg, e3u=e3u_d, e3v=e3v_d, axis=axis)
    assert is_dask_array(lazy_ua) and is_dask_array(lazy_va)
    np.testing.assert_allclose(eager_ua, ref_ua, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(eager_va, ref_va, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        lazy_ua.compute(), ref_ua, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        lazy_va.compute(), ref_va, rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("axis", [-1, (-2, -1), (1, 0)])
def test_ocean_cgrid_2d_axis_shorthand_and_reversal_243(
    axis: int | tuple[int, int],
) -> None:
    cg = _make_sample_cgrid(8, 12)
    rng = np.random.default_rng(42)
    u_yx = rng.standard_normal((8, 12))
    v_yx = rng.standard_normal((8, 12))

    if axis == (1, 0):
        u_in = u_yx.T.copy()
        v_in = v_yx.T.copy()
        expected_shape = (12, 8)
    else:
        u_in = u_yx
        v_in = v_yx
        expected_shape = (8, 12)

    u_d = da.from_array(u_in, chunks=u_in.shape)
    v_d = da.from_array(v_in, chunks=v_in.shape)

    for fn in (fp.cgrid_divergence, fp.cgrid_vorticity):
        e_out = fn(u_in, v_in, cg, axis=axis)
        d_out = fn(u_d, v_d, cg, axis=axis)
        assert e_out.shape == expected_shape
        assert d_out.shape == expected_shape
        np.testing.assert_allclose(
            d_out.compute(), e_out, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        if axis == (1, 0):
            ref = fn(u_yx, v_yx, cg).T
            np.testing.assert_allclose(
                e_out, ref, rtol=1e-11, atol=1e-12, equal_nan=True
            )

    for fn_vec in (fp.cgrid_to_agrid, fp.agrid_to_cgrid):
        eu, ev = fn_vec(u_in, v_in, cg, axis=axis)
        du, dv = fn_vec(u_d, v_d, cg, axis=axis)
        assert eu.shape == expected_shape and du.shape == expected_shape
        np.testing.assert_allclose(
            du.compute(), eu, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            dv.compute(), ev, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        if axis == (1, 0):
            ru, rv = fn_vec(u_yx, v_yx, cg)
            np.testing.assert_allclose(eu, ru.T, rtol=1e-11, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(ev, rv.T, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Also regrid_staggered_vector 2D->2D with axis=-1 and axis=(1, 0)
    eu_r, ev_r = fp.regrid_staggered_vector(
        u_in, v_in, source_grid=cg, target_grid="LL30.0", axis=axis
    )
    du_r, dv_r = fp.regrid_staggered_vector(
        u_d, v_d, source_grid=cg, target_grid="LL30.0", axis=axis
    )
    assert eu_r.shape == du_r.shape
    np.testing.assert_allclose(
        du_r.compute(), eu_r, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        dv_r.compute(), ev_r, rtol=1e-11, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# #241: masked_regrid_data_array mask dim alignment, axis restore, 0-length chunks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_dask", [False, True])
def test_masked_regrid_data_array_mask_alignment_and_laziness_241(
    use_dask: bool,
) -> None:
    src = fp.regular_latlon_grid(resolution=10.0)
    tgt = fp.regular_latlon_grid(resolution=10.0)
    lats = src.lat_values()
    lons = src.lon_values()

    vals = np.broadcast_to(lats[:, None], (18, 36)).copy()
    vals_3d = np.stack([vals, vals + 5.0], axis=0)
    data_da = xr.DataArray(
        vals_3d,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
    )
    if use_dask:
        data_da = data_da.chunk({"time": 1, "latitude": 18, "longitude": 36})

    mask_2d = xr.DataArray(
        np.broadcast_to((lats > 0.0)[:, None], (18, 36)).copy(),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    mask_3d = xr.DataArray(
        np.stack([mask_2d.values, ~mask_2d.values], axis=0),
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
    )
    if use_dask:
        mask_2d = mask_2d.chunk({"latitude": 9, "longitude": 18})
        mask_3d = mask_3d.chunk({"time": 1, "latitude": 9, "longitude": 18})

    ref_2d = masked_regrid_data_array(
        data_da, source_grid=src, target_grid=tgt, source_mask=mask_2d
    )
    got_2d_t = masked_regrid_data_array(
        data_da,
        source_grid=src,
        target_grid=tgt,
        source_mask=mask_2d.transpose("longitude", "latitude"),
    )
    if use_dask:
        assert is_dask_array(got_2d_t.data)
        ref_2d = ref_2d.compute()
        got_2d_t = got_2d_t.compute()
    assert np.array_equal(got_2d_t.values, ref_2d.values, equal_nan=True)

    ref_3d = masked_regrid_data_array(
        data_da, source_grid=src, target_grid=tgt, source_mask=mask_3d
    )
    got_3d_t = masked_regrid_data_array(
        data_da,
        source_grid=src,
        target_grid=tgt,
        source_mask=mask_3d.transpose("latitude", "longitude", "time"),
    )
    if use_dask:
        assert is_dask_array(got_3d_t.data)
        ref_3d = ref_3d.compute()
        got_3d_t = got_3d_t.compute()
    assert np.array_equal(got_3d_t.values, ref_3d.values, equal_nan=True)

    # Unexpected dim names must be rejected rather than reshaped by .size
    bad_mask = xr.DataArray(np.ones((18, 36), dtype=bool), dims=("foo", "bar"))
    with pytest.raises(ValueError, match="dims"):
        masked_regrid_data_array(
            data_da, source_grid=src, target_grid=tgt, source_mask=bad_mask
        )

    # Transposed target_mask DataArray must align cleanly
    tgt_mask = xr.DataArray(mask_2d.values.copy(), dims=("latitude", "longitude"))
    ref_tm = masked_regrid_data_array(
        data_da, source_grid=src, target_grid=tgt, target_mask=tgt_mask
    )
    got_tm_t = masked_regrid_data_array(
        data_da,
        source_grid=src,
        target_grid=tgt,
        target_mask=tgt_mask.transpose("longitude", "latitude"),
    )
    if use_dask:
        ref_tm = ref_tm.compute()
        got_tm_t = got_tm_t.compute()
    assert np.array_equal(got_tm_t.values, ref_tm.values, equal_nan=True)


def test_masked_regrid_values_axis_parity_and_zero_chunk_241() -> None:
    src = fp.regular_latlon_grid(resolution=10.0)
    tgt = fp.regular_latlon_grid(resolution=10.0)
    lats = src.lat_values()
    vals = np.broadcast_to(lats[:, None], (18, 36)).copy()

    # 2D reversed axis=(1, 0)
    arr_xy = vals.T.copy()
    eager_xy = masked_regrid_values(
        arr_xy, source_grid=src, target_grid=tgt, axis=(1, 0)
    )
    dask_xy = masked_regrid_values(
        da.from_array(arr_xy, chunks=(36, 18)),
        source_grid=src,
        target_grid=tgt,
        axis=(1, 0),
    )
    assert eager_xy.shape == dask_xy.shape == (36, 18)
    assert np.array_equal(dask_xy.compute(), eager_xy, equal_nan=True)

    # 3D non-adjacent axis=(0, 2)
    arr_3d = np.stack([vals, vals + 2.0], axis=1)  # (18, 2, 36)
    eager_3d = masked_regrid_values(
        arr_3d, source_grid=src, target_grid=tgt, axis=(0, 2)
    )
    dask_3d = masked_regrid_values(
        da.from_array(arr_3d, chunks=(18, 1, 36)),
        source_grid=src,
        target_grid=tgt,
        axis=(0, 2),
    )
    assert eager_3d.shape == dask_3d.shape == (18, 2, 36)
    assert np.array_equal(dask_3d.compute(), eager_3d, equal_nan=True)

    # 2D->1D reduced Gaussian target with axis=(1, 0)
    eager_rgg = masked_regrid_values(
        arr_xy, source_grid=src, target_grid="O4", axis=(1, 0)
    )
    dask_rgg = masked_regrid_values(
        da.from_array(arr_xy, chunks=(36, 18)),
        source_grid=src,
        target_grid="O4",
        axis=(1, 0),
    )
    assert eager_rgg.shape == dask_rgg.shape == (208,)
    assert np.array_equal(dask_rgg.compute(), eager_rgg, equal_nan=True)

    # 0-length leading chunk (with and without Dask source_mask)
    arr_zero = da.from_array(
        np.ones((2, 18, 36), dtype=np.float64), chunks=((0, 2), (18,), (36,))
    )
    out_zero = masked_regrid_values(
        arr_zero, source_grid=src, target_grid=tgt
    ).compute()
    assert out_zero.shape == (2, 18, 36)
    np.testing.assert_allclose(out_zero, 1.0, rtol=1e-11, atol=1e-12)
    mask_zero = da.from_array(np.ones((18, 36), dtype=bool), chunks=(9, 18))
    out_zero_m = masked_regrid_values(
        arr_zero, source_grid=src, target_grid=tgt, source_mask=mask_zero
    ).compute()
    assert out_zero_m.shape == (2, 18, 36)
    np.testing.assert_allclose(out_zero_m, 1.0, rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------
# #253: surface wrapper dim alignment, mixed broadcast/dtype, modify_precip axis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_dask", [False, True])
def test_surface_wrappers_dim_transposed_alignment_253(use_dask: bool) -> None:
    def _wrap(arr: np.ndarray, dims: tuple[str, ...]) -> xr.DataArray:
        obj = xr.DataArray(arr, dims=dims)
        return obj.chunk({d: 2 for d in dims}) if use_dask else obj

    # 1. clip_physical_fields with transposed DataArray lsm
    vals = _wrap(np.arange(16, dtype=np.float64).reshape((4, 4)), ("lat", "lon"))
    lsm_ref = _wrap(
        np.array(
            [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float64
        ),
        ("lat", "lon"),
    )
    out_ok = fp.clip_physical_fields(vals, "snow", lsm=lsm_ref)
    out_tr = fp.clip_physical_fields(vals, "snow", lsm=lsm_ref.transpose("lon", "lat"))
    if use_dask:
        assert is_dask_array(out_tr.data)
        out_ok = out_ok.compute()
        out_tr = out_tr.compute()
    assert np.array_equal(out_tr.values, out_ok.values, equal_nan=True)

    # 2. correct_surface_orography with transposed target_orography
    src_o = _wrap(np.linspace(0.0, 3000.0, 16).reshape((4, 4)), ("lat", "lon"))
    tgt_o = _wrap(np.linspace(1000.0, 5000.0, 16).reshape((4, 4)), ("lat", "lon"))
    sp = _wrap(np.full((4, 4), 100000.0, dtype=np.float64), ("lat", "lon"))
    orog_ok = fp.correct_surface_orography(src_o, tgt_o, sp=sp)
    orog_tr = fp.correct_surface_orography(src_o, tgt_o.transpose("lon", "lat"), sp=sp)
    ok_sp = orog_ok["sp"].compute().values if use_dask else orog_ok["sp"].values
    tr_sp = orog_tr["sp"].compute().values if use_dask else orog_tr["sp"].values
    assert np.array_equal(tr_sp, ok_sp, equal_nan=True)

    # 3. diagnose_surface_achmt with transposed auxiliary DataArray
    t_low = _wrap(np.full((4, 4), 285.0), ("lat", "lon"))
    q_low = _wrap(np.full((4, 4), 0.008), ("lat", "lon"))
    u_low = _wrap(np.full((4, 4), 3.0), ("lat", "lon"))
    v_low = _wrap(np.full((4, 4), 2.0), ("lat", "lon"))
    ts = _wrap(np.linspace(280.0, 295.0, 16).reshape((4, 4)), ("lat", "lon"))
    qs = _wrap(np.full((4, 4), 0.01), ("lat", "lon"))
    z0m = _wrap(np.full((4, 4), 0.01), ("lat", "lon"))
    z0h = _wrap(np.full((4, 4), 0.001), ("lat", "lon"))
    ach_ok = fp.diagnose_surface_achmt(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h)
    ach_tr = fp.diagnose_surface_achmt(
        t_low, q_low, u_low, v_low, ts.transpose("lon", "lat"), qs, z0m, z0h
    )
    ok_t2m = ach_ok["t2m"].compute().values if use_dask else ach_ok["t2m"].values
    tr_t2m = ach_tr["t2m"].compute().values if use_dask else ach_tr["t2m"].values
    assert np.array_equal(tr_t2m, ok_t2m, equal_nan=True)


def test_surface_mixed_numpy_dask_broadcast_and_dtype_meta_253() -> None:
    # 1. 2D NumPy orography + 3D Dask sp, and 2D Dask orography + 3D NumPy sp
    src_np = np.full((4, 4), 1000.0, dtype=np.float64)
    tgt_np = np.full((4, 4), 2000.0, dtype=np.float64)
    sp_np = np.full((2, 4, 4), 100000.0, dtype=np.float64)

    ref = fp.correct_surface_orography(src_np, tgt_np, sp=sp_np)["sp"]
    out_2d_np = fp.correct_surface_orography(
        src_np, tgt_np, sp=da.from_array(sp_np, chunks=(1, 4, 4))
    )["sp"]
    out_2d_dask = fp.correct_surface_orography(
        da.from_array(src_np, chunks=(2, 2)), tgt_np, sp=sp_np
    )["sp"]
    assert is_dask_array(out_2d_np) and is_dask_array(out_2d_dask)
    np.testing.assert_allclose(out_2d_np.compute(), ref, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(out_2d_dask.compute(), ref, rtol=1e-11, atol=1e-12)

    # 2. clip_physical_fields int32 Dask meta upcast to float64 + 2D lsm on 3D val
    int_dask = da.from_array(
        np.arange(-4, 12, dtype=np.int32).reshape((2, 2, 4)), chunks=(1, 2, 4)
    )
    lsm_2d = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float64)
    clipped = fp.clip_physical_fields(int_dask, "snow", lsm=lsm_2d)
    assert clipped.dtype == np.float64
    clipped_val = clipped.compute()
    assert clipped_val.dtype == np.float64
    np.testing.assert_allclose(
        clipped_val,
        fp.clip_physical_fields(int_dask.compute(), "snow", lsm=lsm_2d),
        rtol=1e-11,
        atol=1e-12,
    )

    # 3. diagnose_surface_achmt mixed float32 primary NumPy + float64 auxiliary Dask (2D)
    t_f32 = np.full((2, 4, 4), 285.0, dtype=np.float32)
    q_f32 = np.full((2, 4, 4), 0.008, dtype=np.float32)
    u_f32 = np.full((2, 4, 4), 3.0, dtype=np.float32)
    v_f32 = np.full((2, 4, 4), 2.0, dtype=np.float32)
    ts_f32 = np.full((2, 4, 4), 287.0, dtype=np.float32)
    qs_f32 = np.full((2, 4, 4), 0.01, dtype=np.float32)
    z0m_f32 = np.full((2, 4, 4), 0.01, dtype=np.float32)
    z0h_f32 = np.full((2, 4, 4), 0.001, dtype=np.float32)
    p_f64_d = da.from_array(np.full((4, 4), 100500.0, dtype=np.float64), chunks=(2, 2))
    ach = fp.diagnose_surface_achmt(
        t_f32, q_f32, u_f32, v_f32, ts_f32, qs_f32, z0m_f32, z0h_f32, p_surf=p_f64_d
    )
    assert ach["t2m"].dtype == np.float32
    t2m_comp = ach["t2m"].compute()
    assert t2m_comp.dtype == np.float32


def test_modify_precipitation_field_axis_semantics_and_zero_chunk_253() -> None:
    arr_np = np.zeros((4, 5, 3), dtype=np.float64)
    arr_np[1, 2, 0] = 5.0
    arr_d = da.from_array(arr_np, chunks=(4, 5, 1))

    # Ambiguous scalar axis != -1 must raise ValueError on both NumPy and Dask
    with pytest.raises(ValueError, match="horizontal dimensions"):
        fp.modify_precipitation_field(arr_np, axis=0)
    with pytest.raises(ValueError, match="horizontal dimensions"):
        fp.modify_precipitation_field(arr_d, axis=0)

    # axis=-1 shorthand must work identically on both NumPy and Dask
    arr_canon = np.moveaxis(arr_np, 2, 0).copy()  # (3, 4, 5)
    e_def = fp.modify_precipitation_field(arr_canon, axis=-1)
    d_def = fp.modify_precipitation_field(
        da.from_array(arr_canon, chunks=(1, 4, 5)), axis=-1
    )
    assert np.array_equal(d_def.compute(), e_def, equal_nan=True)

    # Non-trailing 2-axis tuple (0, 1) and reversed (1, 0) parity
    for ax in ((0, 1), (1, 0)):
        e_ax = fp.modify_precipitation_field(arr_np, axis=ax)
        d_ax = fp.modify_precipitation_field(arr_d, axis=ax)
        assert e_ax.shape == d_ax.shape == arr_np.shape
        assert np.array_equal(d_ax.compute(), e_ax, equal_nan=True)

    # 0-length leading Dask chunk
    arr_zero = da.from_array(
        np.ones((2, 4, 5), dtype=np.float64), chunks=((0, 2), (4,), (5,))
    )
    out_zero = fp.modify_precipitation_field(arr_zero).compute()
    assert out_zero.shape == (2, 4, 5)
    np.testing.assert_allclose(out_zero, 1.0, rtol=1e-11, atol=1e-12)

"""Regression tests for Issue #442 ocean sigma/Dask/C-grid mask invariants."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import (
    ArakawaCGrid,
    ResourceBudget,
    agrid_to_cgrid,
    ocean_sigma_to_depth,
    ocean_vertical_interpolate,
    regrid_staggered_vector,
    resource_budget,
)
from fullpos._xarray_compat import is_dask_array


def _assert_no_rechunk(arr_like: object) -> None:
    d = arr_like.data if hasattr(arr_like, "data") else arr_like
    assert is_dask_array(d)
    for key in d.__dask_graph__():  # type: ignore[union-attr]
        name = key[0] if isinstance(key, tuple) else str(key)
        assert "rechunk" not in str(name), f"unexpected Dask rechunk in graph: {name}"


# ---------------------------------------------------------------------------
# Item 1: ocean_sigma_to_depth pre-normalization before slabbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("vtransform", [1, 2])
@pytest.mark.parametrize("positive", ["down", "up"])
def test_442_sigma_to_depth_slab_sign_flip_parity(
    dtype: type[np.floating],
    vtransform: int,
    positive: str,
) -> None:
    s = np.array([0.0, 0.5, 1.0], dtype=dtype)
    cs = np.array([0.1, 0.5, 1.0], dtype=dtype)
    h = np.full((2, 2), 100.0, dtype=dtype)

    ref = ocean_sigma_to_depth(
        s,
        h,
        cs=cs,
        hc=10.0,
        vtransform=vtransform,
        positive=positive,
        axis=0,
        chunk_size=None,
    )
    slab = ocean_sigma_to_depth(
        s,
        h,
        cs=cs,
        hc=10.0,
        vtransform=vtransform,
        positive=positive,
        axis=0,
        chunk_size=1,
    )
    with resource_budget(ResourceBudget(max_mem=64)):
        budget_slab = ocean_sigma_to_depth(
            s,
            h,
            cs=cs,
            hc=10.0,
            vtransform=vtransform,
            positive=positive,
            axis=0,
            chunk_size="auto",
        )
    dask_out = ocean_sigma_to_depth(
        s,
        da.from_array(h, chunks=(1, 2)),
        cs=cs,
        hc=10.0,
        vtransform=vtransform,
        positive=positive,
        axis=0,
        chunk_size=1,
    ).compute()

    tol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(slab, ref, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(budget_slab, ref, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(dask_out, ref, rtol=tol, atol=tol, equal_nan=True)


def test_442_sigma_to_depth_slab_tiny_noise_boundary() -> None:
    s_down_noise = np.array([-1.0e-13, 0.5, 1.0], dtype=np.float64)
    s_up_noise = np.array([1.0e-13, -0.5, -1.0], dtype=np.float64)
    cs = np.array([0.1, 0.5, 1.0], dtype=np.float64)
    h = np.full((2, 2), 100.0, dtype=np.float64)

    for s in (s_down_noise, s_up_noise):
        ref = ocean_sigma_to_depth(
            s, h, cs=cs, hc=10.0, vtransform=2, positive="down", chunk_size=None
        )
        slab = ocean_sigma_to_depth(
            s, h, cs=cs, hc=10.0, vtransform=2, positive="down", chunk_size=1
        )
        np.testing.assert_allclose(slab, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# Item 2: ocean_sigma_to_depth non-Dask mixed-rank DataArray parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_442_sigma_to_depth_mixed_rank_dataarray_parity(
    axis: int,
    reverse: bool,
    dtype: type[np.floating],
) -> None:
    s = np.array([-0.9, -0.5, -0.1], dtype=np.float64)
    bathy_2d = xr.DataArray(
        np.linspace(80.0, 200.0, 20, dtype=dtype).reshape(4, 5),
        dims=("y", "x"),
    )
    ssh_3d = xr.DataArray(
        np.linspace(-0.3, 0.3, 60, dtype=dtype).reshape(3, 4, 5),
        dims=("time", "y", "x"),
    )
    if reverse:
        bathy_in = xr.DataArray(
            np.broadcast_to(bathy_2d.values[None, :, :], (3, 4, 5)).copy(),
            dims=("time", "y", "x"),
        )
        ssh_in = xr.DataArray(ssh_3d.values[0].copy(), dims=("y", "x"))
    else:
        bathy_in, ssh_in = bathy_2d, ssh_3d

    eager = ocean_sigma_to_depth(s, bathy_in, ssh=ssh_in, axis=axis, chunk_size=None)
    slab = ocean_sigma_to_depth(s, bathy_in, ssh=ssh_in, axis=axis, chunk_size=1)
    lazy = ocean_sigma_to_depth(
        s,
        bathy_in.chunk({"y": 2, "x": 3}),
        ssh=ssh_in.chunk({"y": 2, "x": 3}),
        axis=axis,
    )
    assert is_dask_array(lazy.data)
    lazy_v = lazy.compute()
    assert eager.dims == lazy_v.dims
    assert eager.shape == lazy_v.shape
    tol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(
        eager.values, lazy_v.values, rtol=tol, atol=tol, equal_nan=True
    )
    np.testing.assert_allclose(
        slab.values, lazy_v.values, rtol=tol, atol=tol, equal_nan=True
    )


# ---------------------------------------------------------------------------
# Item 3: Dask vertically-chunked ocean_vertical_interpolate with NumPy aux
# ---------------------------------------------------------------------------


def test_442_dask_vertical_chunks_with_numpy_aux_all_five() -> None:
    nz, ny, nx = 6, 4, 5
    z_1d = np.array([5.0, 15.0, 35.0, 70.0, 120.0, 200.0], dtype=np.float64)
    z_3d = np.broadcast_to(z_1d[:, None, None], (nz, ny, nx)).copy()
    z_3d += np.arange(nx, dtype=np.float64)[None, None, :] * 1.5
    edges_1d = np.array([0.0, 10.0, 25.0, 50.0, 95.0, 160.0, 240.0], dtype=np.float64)
    edges_3d = np.broadcast_to(edges_1d[:, None, None], (nz + 1, ny, nx)).copy()
    thick_3d = np.diff(edges_3d, axis=0).copy()

    vals_np = 20.0 - 0.05 * z_3d + np.arange(ny, dtype=np.float64)[None, :, None] * 0.4
    temp_np = 18.0 - 0.04 * z_3d
    sal_np = 34.5 + 0.005 * z_3d
    bathy_np = np.full((ny, nx), 180.0, dtype=np.float64)

    vals_da = xr.DataArray(
        da.from_array(vals_np, chunks=(2, 2, 3)), dims=("deptht", "y", "x")
    )
    z_np_da = xr.DataArray(z_3d, dims=("deptht", "y", "x"))
    e_np_da = xr.DataArray(edges_3d, dims=("depth_w", "y", "x"))
    th_np_da = xr.DataArray(thick_3d, dims=("deptht", "y", "x"))
    t_np_da = xr.DataArray(temp_np, dims=("deptht", "y", "x"))
    s_np_da = xr.DataArray(sal_np, dims=("deptht", "y", "x"))
    b_da = xr.DataArray(bathy_np, dims=("y", "x"))

    # 1. NumPy source_depth (linear + pchip)
    for method in ("linear", "pchip"):
        ref = ocean_vertical_interpolate(
            vals_np,
            target="depth",
            levels=[12.0, 55.0, 140.0],
            source_depth=z_3d,
            bathymetry=bathy_np,
            method=method,
            axis=0,
            auto_stream=False,
        )
        got = ocean_vertical_interpolate(
            vals_da,
            target="depth",
            levels=[12.0, 55.0, 140.0],
            source_depth=z_np_da,
            bathymetry=b_da,
            method=method,
        )
        _assert_no_rechunk(got)
        np.testing.assert_allclose(
            got.compute().values, ref, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 2. NumPy source_edges (conservative)
    dst_edges = np.array([0.0, 40.0, 120.0, 200.0], dtype=np.float64)
    ref_e = ocean_vertical_interpolate(
        vals_np,
        target="depth",
        method="conservative",
        source_edges=edges_3d,
        target_edges=dst_edges,
        bathymetry=bathy_np,
        axis=0,
        auto_stream=False,
    )
    got_e = ocean_vertical_interpolate(
        vals_da,
        target="depth",
        method="conservative",
        source_edges=e_np_da,
        target_edges=dst_edges,
        bathymetry=b_da,
    )
    _assert_no_rechunk(got_e)
    np.testing.assert_allclose(
        got_e.compute().values, ref_e, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3. NumPy source_thickness (conservative)
    ref_th = ocean_vertical_interpolate(
        vals_np,
        target="depth",
        method="conservative",
        source_thickness=thick_3d,
        target_edges=dst_edges,
        bathymetry=bathy_np,
        axis=0,
        auto_stream=False,
    )
    got_th = ocean_vertical_interpolate(
        vals_da,
        target="depth",
        method="conservative",
        source_thickness=th_np_da,
        target_edges=dst_edges,
        bathymetry=b_da,
    )
    _assert_no_rechunk(got_th)
    np.testing.assert_allclose(
        got_th.compute().values, ref_th, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4 & 5. NumPy temperature + Dask salinity, and Dask temperature + NumPy salinity (isopycnal)
    t_dask_da = xr.DataArray(
        da.from_array(temp_np, chunks=(2, 2, 3)), dims=("deptht", "y", "x")
    )
    s_dask_da = xr.DataArray(
        da.from_array(sal_np, chunks=(2, 2, 3)), dims=("deptht", "y", "x")
    )
    iso_levels = [25.2, 26.0, 26.8]
    ref_iso = ocean_vertical_interpolate(
        vals_np,
        target="isopycnal",
        levels=iso_levels,
        temperature=temp_np,
        salinity=sal_np,
        axis=0,
        auto_stream=False,
    )
    got_iso_np_t = ocean_vertical_interpolate(
        vals_da,
        target="isopycnal",
        levels=iso_levels,
        temperature=t_np_da,
        salinity=s_dask_da,
    )
    got_iso_np_s = ocean_vertical_interpolate(
        vals_da,
        target="isopycnal",
        levels=iso_levels,
        temperature=t_dask_da,
        salinity=s_np_da,
    )
    _assert_no_rechunk(got_iso_np_t)
    _assert_no_rechunk(got_iso_np_s)
    np.testing.assert_allclose(
        got_iso_np_t.compute().values, ref_iso, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_iso_np_s.compute().values, ref_iso, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# Item 4: Dask vertically-chunked positive=None with land corner (0, 0)
# ---------------------------------------------------------------------------


def test_442_dask_positive_auto_land_corner_nan() -> None:
    z_up = np.broadcast_to(
        np.array([-5.0, -15.0, -35.0, -60.0])[:, None, None], (4, 3, 3)
    ).copy()
    v_np = np.broadcast_to(
        np.array([20.0, 15.0, 10.0, 5.0])[:, None, None], (4, 3, 3)
    ).copy()
    h_np = np.full((3, 3), 40.0)
    z_up[:, 0, 0] = np.nan
    v_np[:, 0, 0] = np.nan
    h_np[0, 0] = np.nan

    ref = ocean_vertical_interpolate(
        v_np,
        target="depth",
        levels=[-10.0, -30.0, -50.0],
        axis=0,
        source_depth=z_up,
        bathymetry=h_np,
        positive=None,
        auto_stream=False,
    )
    got_da = ocean_vertical_interpolate(
        xr.DataArray(da.from_array(v_np, chunks=(2, 3, 3)), dims=("depth", "y", "x")),
        target="depth",
        levels=[-10.0, -30.0, -50.0],
        source_depth=xr.DataArray(
            da.from_array(z_up, chunks=(2, 3, 3)), dims=("depth", "y", "x")
        ),
        bathymetry=xr.DataArray(h_np, dims=("y", "x")),
        positive=None,
    )
    _assert_no_rechunk(got_da)
    got = got_da.compute().values
    assert np.isnan(got[-1, 1, 1])
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Also verify large >65536 element chunked Dask path where entire corner chunk is NaN land
    z_big = np.broadcast_to(
        np.array([-5.0, -15.0, -35.0, -60.0])[:, None, None], (4, 130, 130)
    ).copy()
    v_big = np.broadcast_to(
        np.array([20.0, 15.0, 10.0, 5.0])[:, None, None], (4, 130, 130)
    ).copy()
    h_big = np.full((130, 130), 40.0)
    # Entire corner chunk (0:65, 0:65) is NaN land
    z_big[:, :65, :65] = np.nan
    v_big[:, :65, :65] = np.nan
    h_big[:65, :65] = np.nan

    ref_big = ocean_vertical_interpolate(
        v_big,
        target="depth",
        levels=[-10.0, -30.0, -50.0],
        axis=0,
        source_depth=z_big,
        bathymetry=h_big,
        positive=None,
        auto_stream=False,
    )
    got_big = ocean_vertical_interpolate(
        xr.DataArray(
            da.from_array(v_big, chunks=(2, 65, 65)), dims=("depth", "y", "x")
        ),
        target="depth",
        levels=[-10.0, -30.0, -50.0],
        source_depth=xr.DataArray(
            da.from_array(z_big, chunks=(2, 65, 65)), dims=("depth", "y", "x")
        ),
        bathymetry=xr.DataArray(h_big, dims=("y", "x")),
        positive=None,
    )
    _assert_no_rechunk(got_big)
    np.testing.assert_allclose(
        got_big.compute().values, ref_big, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# Item 5: target="sigma", method="conservative" with stretched cs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("positive_s", [False, True])
@pytest.mark.parametrize("vtransform", [1, 2])
def test_442_sigma_conservative_stretched_cs_parity(
    positive_s: bool,
    vtransform: int,
) -> None:
    src_edges = np.linspace(0.0, 400.0, 41, dtype=np.float64)
    vals_cell = np.array(
        [20.0 - 0.03 * 0.5 * (src_edges[:-1] + src_edges[1:])],
        dtype=np.float64,
    )
    bathy = np.array([200.0], dtype=np.float64)
    ssh = np.array([0.5], dtype=np.float64)
    s_centers = (
        np.array([0.1, 0.35, 0.65, 0.9], dtype=np.float64)
        if positive_s
        else np.array([-0.1, -0.35, -0.65, -0.9], dtype=np.float64)
    )
    cs = (np.abs(s_centers) ** 1.5) * (1.0 if positive_s else -1.0)
    hc = 25.0

    out_mono = ocean_vertical_interpolate(
        vals_cell,
        target="sigma",
        method="conservative",
        source_edges=src_edges,
        levels=s_centers,
        bathymetry=bathy,
        ssh=ssh,
        cs=cs,
        hc=hc,
        vtransform=vtransform,
        axis=-1,
        auto_stream=False,
    )
    assert out_mono.shape == (1, len(s_centers))
    assert np.all(np.isfinite(out_mono))

    # Conservation check against explicit sigma interface depths
    s_edges_ref = (
        np.array([0.0, 0.225, 0.5, 0.775, 1.0], dtype=np.float64)
        if positive_s
        else np.array([0.0, -0.225, -0.5, -0.775, -1.0], dtype=np.float64)
    )
    cs_edges_ref = fp.ocean._edges_from_centers(cs, axis=0, positive_down=positive_s)
    cs_edges_ref = (
        np.clip(cs_edges_ref, 0.0, 1.0)
        if positive_s
        else np.clip(cs_edges_ref, -1.0, 0.0)
    )
    z_edges_ref = ocean_sigma_to_depth(
        s_edges_ref,
        bathy,
        ssh=ssh,
        cs=cs_edges_ref,
        hc=hc,
        vtransform=vtransform,
        positive="down",
        axis=-1,
    )
    out_explicit = ocean_vertical_interpolate(
        vals_cell,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=z_edges_ref,
        bathymetry=bathy,
        axis=-1,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_mono, out_explicit, rtol=1e-13, atol=1e-13, equal_nan=True
    )

    # Dask parity
    out_dask = ocean_vertical_interpolate(
        da.from_array(vals_cell, chunks=(1, 20)),
        target="sigma",
        method="conservative",
        source_edges=src_edges,
        levels=s_centers,
        bathymetry=bathy,
        ssh=ssh,
        cs=cs,
        hc=hc,
        vtransform=vtransform,
        axis=-1,
    ).compute()
    np.testing.assert_allclose(
        out_dask, out_mono, rtol=1e-13, atol=1e-13, equal_nan=True
    )


# ---------------------------------------------------------------------------
# Item 6: regrid_staggered_vector target_mask on C -> C
# ---------------------------------------------------------------------------


def _make_latlon_cgrid(
    ny: int, nx: int, *, north_fold: str = "none", with_island: bool = False
) -> ArakawaCGrid:
    lats = np.linspace(-60.0, 60.0 if north_fold == "none" else 84.0, ny)
    lons = np.linspace(0.0, 360.0 - 360.0 / nx, nx)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    tmask = np.ones((ny, nx), dtype=bool)
    if with_island:
        tmask[ny // 2, nx // 2] = False
    return ArakawaCGrid(la, lo, tmask=tmask, periodic_x=True, north_fold=north_fold)


@pytest.mark.parametrize("north_fold", ["F", "T"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("dry_value", [np.nan, 0.0])
def test_442_cgrid_to_cgrid_applies_target_mask(
    north_fold: str,
    dtype: type[np.floating],
    dry_value: float,
) -> None:
    src_cg = _make_latlon_cgrid(8, 12, north_fold=north_fold)
    tgt_cg = _make_latlon_cgrid(6, 10, north_fold=north_fold, with_island=True)

    ug = np.full((src_cg.ny, src_cg.nx), 1.5, dtype=np.float64)
    vg = np.full((src_cg.ny, src_cg.nx), -0.75, dtype=np.float64)
    uc, vc = agrid_to_cgrid(ug, vg, src_cg, geographic=True)
    uc = uc.astype(dtype)
    vc = vc.astype(dtype)

    tmask_ext = np.ones((tgt_cg.ny, tgt_cg.nx), dtype=bool)
    tmask_ext[1:3, 2:5] = False  # mask out an interior patch
    tmask_da = xr.DataArray(tmask_ext, dims=("y", "x"))

    u_ref, v_ref = regrid_staggered_vector(
        uc,
        vc,
        source_grid=src_cg,
        target_grid=tgt_cg,
        method="conservative",
        dry_value=dry_value,
    )
    u_masked, v_masked = regrid_staggered_vector(
        uc,
        vc,
        source_grid=src_cg,
        target_grid=tgt_cg,
        method="conservative",
        dry_value=dry_value,
        target_mask=tmask_da,
    )
    u_masked_tr, v_masked_tr = regrid_staggered_vector(
        uc,
        vc,
        source_grid=src_cg,
        target_grid=tgt_cg,
        method="conservative",
        dry_value=dry_value,
        target_mask=tmask_da.transpose("x", "y"),
    )
    assert u_masked.dtype == np.dtype(dtype) and v_masked.dtype == np.dtype(dtype)
    np.testing.assert_allclose(u_masked_tr, u_masked, equal_nan=True)
    np.testing.assert_allclose(v_masked_tr, v_masked, equal_nan=True)

    # All U/V faces touching any target_mask==False T-cell must be NaN (not finite unmasked values)
    for j in range(tgt_cg.ny):
        for i in range(tgt_cg.nx):
            ir = (i + 1) % tgt_cg.nx
            if tgt_cg.umask[j, i]:
                u_kept = tmask_ext[j, i] and tmask_ext[j, ir]
                if not u_kept:
                    assert np.isnan(u_masked[j, i]), (
                        f"expected NaN at masked U({j},{i}), got {u_masked[j, i]}"
                    )
                elif tmask_ext[j, i] and tmask_ext[j, ir]:
                    assert np.isfinite(u_masked[j, i])
            elif not np.isnan(dry_value):
                assert u_masked[j, i] == pytest.approx(dry_value)

            if tgt_cg.vmask[j, i]:
                if j + 1 < tgt_cg.ny:
                    v_kept = tmask_ext[j, i] and tmask_ext[j + 1, i]
                elif north_fold == "F":
                    v_kept = tmask_ext[j, i] and tmask_ext[j, tgt_cg.nx - 1 - i]
                else:
                    im = (tgt_cg.nx - i) % tgt_cg.nx
                    v_kept = (
                        tmask_ext[j, i] and tmask_ext[j - 1, im] and tmask_ext[j, im]
                    )
                if not v_kept:
                    assert np.isnan(v_masked[j, i]), (
                        f"expected NaN at masked V({j},{i}), got {v_masked[j, i]}"
                    )
                else:
                    assert np.isfinite(v_masked[j, i])
            elif not np.isnan(dry_value):
                assert v_masked[j, i] == pytest.approx(dry_value)

    # Unmasked interior faces (away from masked patch) match unmasked run
    assert np.isfinite(u_masked[0, 0]) and np.isfinite(v_masked[0, 0])
    np.testing.assert_allclose(u_masked[0, 0], u_ref[0, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_masked[0, 0], v_ref[0, 0], rtol=1e-12, atol=1e-12)


def _assert_no_astype_node(arr_like: object) -> None:
    d = arr_like.data if hasattr(arr_like, "data") else arr_like
    assert is_dask_array(d)
    for key in d.__dask_graph__():  # type: ignore[union-attr]
        name = key[0] if isinstance(key, tuple) else str(key)
        assert "astype" not in str(name), (
            f"unexpected Dask astype node in graph: {name}"
        )


@pytest.mark.parametrize("as_dataarray", [False, True])
def test_cgrid_dask_float32_e3_no_float64_cast_nodes_and_parity(
    as_dataarray: bool,
) -> None:
    """Lazy Dask float32 e3 inputs stay float32 without astype nodes and match f64 reference."""
    ny, nx, nz = 8, 12, 4
    cg = _make_latlon_cgrid(ny, nx, with_island=True)
    rng = np.random.default_rng(77)

    u_np = rng.normal(0.0, 0.7, size=(nz, ny, nx)).astype(np.float32)
    v_np = rng.normal(0.0, 0.5, size=(nz, ny, nx)).astype(np.float32)
    e3u_np = rng.uniform(5.0, 20.0, size=(nz, ny, nx)).astype(np.float32)
    e3v_np = rng.uniform(5.0, 20.0, size=(nz, ny, nx)).astype(np.float32)
    e3t_np = rng.uniform(5.0, 20.0, size=(nz, ny, nx)).astype(np.float32)

    u_d = da.from_array(u_np, chunks=(2, ny, nx))
    v_d = da.from_array(v_np, chunks=(2, ny, nx))
    e3u_d = da.from_array(e3u_np, chunks=(2, ny, nx))
    e3v_d = da.from_array(e3v_np, chunks=(2, ny, nx))
    e3t_d = da.from_array(e3t_np, chunks=(2, ny, nx))

    if as_dataarray:
        u_in: object = xr.DataArray(u_d, dims=("z", "y", "x"))
        v_in: object = xr.DataArray(v_d, dims=("z", "y", "x"))
        e3u_in: object = xr.DataArray(e3u_d, dims=("z", "y", "x"))
        e3v_in: object = xr.DataArray(e3v_d, dims=("z", "y", "x"))
        e3t_in: object = xr.DataArray(e3t_d, dims=("z", "y", "x"))
    else:
        u_in, v_in, e3u_in, e3v_in, e3t_in = u_d, v_d, e3u_d, e3v_d, e3t_d

    div_ref = fp.cgrid_divergence(
        u_np,
        v_np,
        cg,
        e3u=e3u_np.astype(np.float64),
        e3v=e3v_np.astype(np.float64),
        e3t=e3t_np.astype(np.float64),
    )
    div_lazy = fp.cgrid_divergence(u_in, v_in, cg, e3u=e3u_in, e3v=e3v_in, e3t=e3t_in)
    _assert_no_astype_node(div_lazy)
    div_got = div_lazy.compute()
    div_vals = div_got.values if hasattr(div_got, "values") else div_got
    assert div_vals.dtype == np.float32
    np.testing.assert_allclose(
        div_vals, div_ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ua_ref, va_ref = fp.cgrid_to_agrid(
        u_np,
        v_np,
        cg,
        e3u=e3u_np.astype(np.float64),
        e3v=e3v_np.astype(np.float64),
    )
    ua_lazy, va_lazy = fp.cgrid_to_agrid(u_in, v_in, cg, e3u=e3u_in, e3v=e3v_in)
    _assert_no_astype_node(ua_lazy)
    _assert_no_astype_node(va_lazy)
    ua_got, va_got = ua_lazy.compute(), va_lazy.compute()
    ua_vals = ua_got.values if hasattr(ua_got, "values") else ua_got
    va_vals = va_got.values if hasattr(va_got, "values") else va_got
    assert ua_vals.dtype == np.float32 and va_vals.dtype == np.float32
    np.testing.assert_allclose(ua_vals, ua_ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(va_vals, va_ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    ru_ref, rv_ref = regrid_staggered_vector(
        u_np,
        v_np,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3u_np.astype(np.float64),
        e3v=e3v_np.astype(np.float64),
    )
    ru_lazy, rv_lazy = regrid_staggered_vector(
        u_in,
        v_in,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3u_in,
        e3v=e3v_in,
    )
    _assert_no_astype_node(ru_lazy)
    _assert_no_astype_node(rv_lazy)
    ru_got, rv_got = ru_lazy.compute(), rv_lazy.compute()
    ru_vals = ru_got.values if hasattr(ru_got, "values") else ru_got
    rv_vals = rv_got.values if hasattr(rv_got, "values") else rv_got
    assert ru_vals.dtype == np.float32 and rv_vals.dtype == np.float32
    np.testing.assert_allclose(ru_vals, ru_ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(rv_vals, rv_ref, rtol=1e-11, atol=1e-12, equal_nan=True)

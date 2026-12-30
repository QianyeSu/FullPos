"""Regression parity tests for horizontal conservative, vector, rotation, and Dask mask fixes (#216, #235, #236, #237, #238)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from fullpos import (
    Regridder,
    caas_filter,
    cartesian_3d_to_uv,
    conservative_interpolate,
    fe_interpolate,
    grid_cell_areas,
    horizontal_interpolate,
    knn_interpolate,
    mass_weighted_conservative_interpolate,
    restructure_interpolate,
    rotate_tensor_field,
    rotate_vector_field,
    uv_to_cartesian_3d,
    voronoi_interpolate,
)
from fullpos.grids import (
    gaussian_latitudes,
    regular_latlon_grid,
    regular_longitudes,
)


def _hybrid_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    ak = np.linspace(0.0, 25000.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    return ak, bk


def _make_mw_fields(
    *,
    ntime: int,
    nlev: int,
    nlat: int,
    nlon: int,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q = 1.0 + 0.35 * rng.standard_normal((ntime, nlev, nlat, nlon))
    sp = 98000.0 + 4000.0 * rng.random((ntime, nlat, nlon))
    ak, bk = _hybrid_ab(nlev)
    return q, sp, ak, bk


# =============================================================================
# #216: Dask mass_weighted_conservative_interpolate non-trailing hybrid dim / level_axis
# =============================================================================


@pytest.mark.parametrize("nlev,nmember", [(4, 3), (4, 4)])
def test_dask_mass_weighted_non_trailing_hybrid_dim_and_level_axis(
    nlev: int, nmember: int
) -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    ntime = 2
    src_grid = "F4"
    tgt_grid = "F6"
    nlat, nlon = 8, 16
    rng = np.random.default_rng(216 + nmember)
    q_canon = 0.5 + rng.random((ntime, nlev, nmember, nlat, nlon))
    sp_2d = 97000.0 + 5000.0 * rng.random((nlat, nlon))
    ak, bk = _hybrid_ab(nlev)

    ref_np = mass_weighted_conservative_interpolate(
        q_canon,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_2d,
        a=ak,
        b=bk,
        level_axis=1,
    )

    # 1) Dask DataArray with ("time", "lev", "member", "latitude", "longitude")
    # Chunk both "lev" and "member" to verify lev rechunking and per-block inner_stride.
    lats = gaussian_latitudes(nlat)
    lons = regular_longitudes(nlon)
    da_canon = xr.DataArray(
        q_canon,
        dims=("time", "lev", "member", "latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 4},
    )
    da_dask = da_canon.chunk(
        {"time": 1, "lev": 2, "member": 2, "latitude": 4, "longitude": 8}
    )
    out_da = mass_weighted_conservative_interpolate(
        da_dask,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_2d,
        a=ak,
        b=bk,
    )
    assert out_da.dims == ("time", "lev", "member", "latitude", "longitude")
    np.testing.assert_allclose(
        out_da.compute().values, ref_np, rtol=1e-13, atol=1e-14, equal_nan=True
    )

    # 2) Dask DataArray with ("lev", "member", "latitude", "longitude") (no time dim)
    q_3d = q_canon[0]
    ref_3d = ref_np[0]
    da_3d = xr.DataArray(
        q_3d,
        dims=("lev", "member", "latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    ).chunk({"lev": 2, "member": 2, "latitude": 4})
    out_3d = mass_weighted_conservative_interpolate(
        da_3d,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_2d,
        a=ak,
        b=bk,
    )
    np.testing.assert_allclose(
        out_3d.compute().values, ref_3d, rtol=1e-13, atol=1e-14, equal_nan=True
    )

    # 3) Raw Dask arrays with level_axis=0 and non-trailing horizontal axes
    dask_canon = da.from_array(q_canon, chunks=(1, 2, 2, 4, 8))
    out_raw_1 = mass_weighted_conservative_interpolate(
        dask_canon,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_2d,
        a=ak,
        b=bk,
        level_axis=1,
    )
    np.testing.assert_allclose(
        out_raw_1.compute(), ref_np, rtol=1e-13, atol=1e-14, equal_nan=True
    )

    # Permute to (lev, lat, member, lon, time): axis=(1, 3), level_axis=0
    # Note: non-adjacent horizontal axes (1, 3) restore target (tgt_lat, tgt_lon) contiguously at min(axis)=1.
    perm = (1, 3, 2, 4, 0)
    q_perm = np.transpose(q_canon, perm)
    dask_perm = da.from_array(q_perm, chunks=(2, 4, 2, 8, 1))
    out_perm = mass_weighted_conservative_interpolate(
        dask_perm,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_2d,
        a=ak,
        b=bk,
        axis=(1, 3),
        level_axis=0,
    ).compute()
    assert out_perm.shape == (nlev, 12, 24, nmember, ntime)
    np.testing.assert_allclose(
        out_perm,
        np.transpose(ref_np, (1, 3, 4, 2, 0)),
        rtol=1e-13,
        atol=1e-14,
        equal_nan=True,
    )

    # Verify global air-mass-weighted tracer integral conservation (< 1e-12)
    src_areas = grid_cell_areas(src_grid).reshape((nlat, nlon))
    tgt_areas = grid_cell_areas(tgt_grid).reshape((12, 24))
    dp_src = np.diff(ak)[:, None, None] + np.diff(bk)[:, None, None] * sp_2d[None, :, :]
    dp_tgt = mass_weighted_conservative_interpolate(
        np.ones((nlev, nlat, nlon)),
        source_grid=src_grid,
        target_grid=tgt_grid,
        dp=dp_src,
        return_dp=True,
    )[1]
    mass_src = np.sum(q_3d[:, 0, :, :] * dp_src * src_areas[None, :, :])
    mass_tgt = np.sum(
        out_3d.compute().values[:, 0, :, :] * dp_tgt * tgt_areas[None, :, :]
    )
    np.testing.assert_allclose(mass_tgt, mass_src, rtol=1e-12, atol=1e-12)


# =============================================================================
# #235: Dask horizontal_interpolate(..., source_mask=2D) on regular 2D grids
# =============================================================================


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "nearest", "average"])
@pytest.mark.parametrize(
    "grid_kind",
    [
        "f4_desc",
        "ll30_desc",
        "ll30_asc_seam",
    ],
)
@pytest.mark.parametrize("n_fields,chunk_size", [(1, "auto"), (3, "auto"), (8, 1)])
def test_dask_horizontal_interpolate_2d_spatial_mask_parity(
    dtype: np.dtype,
    method: str,
    grid_kind: str,
    n_fields: int,
    chunk_size: str | int,
) -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    if grid_kind == "f4_desc":
        src_grid = "F4"
        tgt_grid = "F6"
        lats = gaussian_latitudes(8)
        lons = regular_longitudes(16)
    elif grid_kind == "ll30_desc":
        src_grid = "LL30.0"
        tgt_grid = "LL20.0"
        lats = src_grid_obj_lats = np.linspace(75.0, -75.0, 6)
        lons = np.linspace(0.0, 330.0, 12)
        del src_grid_obj_lats
    else:
        lats = np.linspace(-75.0, 75.0, 6)
        lons = np.linspace(0.0, 360.0, 13)
        src_grid = regular_latlon_grid(latitudes=lats, longitudes=lons)
        tgt_grid = "LL20.0"

    nlat, nlon = len(lats), len(lons)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    base = (
        280.0
        + 10.0 * np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d))
        + 3.0 * np.sin(np.deg2rad(lat2d))
    )
    arr = np.stack([base * (1.0 + 0.05 * k) for k in range(n_fields)], axis=0).astype(
        dtype
    )
    mask_2d = np.ones((nlat, nlon), dtype=bool)
    mask_2d[:2, :4] = False
    mask_2d[-1, -3:] = False

    if n_fields == 1:
        da_in = xr.DataArray(
            arr[0],
            dims=("latitude", "longitude"),
            coords={"latitude": lats, "longitude": lons},
        )
        da_dask = da_in.chunk({"latitude": 3, "longitude": 5})
        raw_dask = da.from_array(arr[0], chunks=(3, 5))
        raw_eager = arr[0]
    else:
        da_in = xr.DataArray(
            arr,
            dims=("level", "latitude", "longitude"),
            coords={"level": np.arange(n_fields), "latitude": lats, "longitude": lons},
        )
        da_dask = da_in.chunk({"level": 2, "latitude": 3, "longitude": 5})
        raw_dask = da.from_array(arr, chunks=(2, 3, 5))
        raw_eager = arr

    ref_da = horizontal_interpolate(
        da_in,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method=method,
        source_mask=mask_2d,
        chunk_size=chunk_size,
    )
    got_da = horizontal_interpolate(
        da_dask,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method=method,
        source_mask=mask_2d,
        chunk_size=chunk_size,
    ).compute()
    np.testing.assert_allclose(
        got_da.values, ref_da.values, rtol=0.0, atol=0.0, equal_nan=True
    )

    ref_raw = horizontal_interpolate(
        raw_eager,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method=method,
        source_mask=mask_2d,
        chunk_size=chunk_size,
    )
    got_raw = horizontal_interpolate(
        raw_dask,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method=method,
        source_mask=mask_2d,
        chunk_size=chunk_size,
    ).compute()
    np.testing.assert_allclose(got_raw, ref_raw, rtol=0.0, atol=0.0, equal_nan=True)


def test_dask_horizontal_interpolate_rejects_per_field_mask_cleanly() -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    spatial_mask = np.ones((8, 16), dtype=bool)
    spatial_mask[0, :4] = False
    for n_fields in (1, 2):
        arr_np = np.ones((n_fields, 8, 16), dtype=np.float64)
        arr = da.from_array(arr_np, chunks=(1, 4, 8))
        ref_spatial = horizontal_interpolate(
            arr_np,
            source_grid="F4",
            target_grid="F4",
            method="bilinear",
            source_mask=spatial_mask,
        )
        got_spatial = horizontal_interpolate(
            arr,
            source_grid="F4",
            target_grid="F4",
            method="bilinear",
            source_mask=spatial_mask,
        ).compute()
        np.testing.assert_allclose(
            got_spatial, ref_spatial, rtol=0.0, atol=0.0, equal_nan=True
        )

        per_field_mask = np.ones((n_fields, 8, 16), dtype=bool)
        with pytest.raises(ValueError, match="spatial source_mask"):
            horizontal_interpolate(
                arr,
                source_grid="F4",
                target_grid="F4",
                method="bilinear",
                source_mask=per_field_mask,
            )

        da_bad = xr.DataArray(
            np.ones((2, 8, 16), dtype=np.float64),
            dims=("level", "latitude", "longitude"),
        ).chunk({"level": 1})
        mask_bad_dims = xr.DataArray(
            np.ones((2, 16), dtype=bool), dims=("level", "longitude")
        )
        with pytest.raises(ValueError, match="spatial source_mask"):
            horizontal_interpolate(
                da_bad,
                source_grid="F4",
                target_grid="F4",
                method="bilinear",
                source_mask=mask_bad_dims,
            )


# =============================================================================
# #236: rotate_vector_field / rotate_tensor_field & uv_to_cartesian_3d Dask bugs
# =============================================================================


def test_rotate_vector_and_tensor_dask_horizontally_chunked_and_mixed() -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    rng = np.random.default_rng(236)
    u_np = rng.standard_normal((4, 8, 8))
    v_np = rng.standard_normal((4, 8, 8))
    t11_np = rng.standard_normal((4, 8, 8))
    t12_np = rng.standard_normal((4, 8, 8))
    t22_np = rng.standard_normal((4, 8, 8))
    theta = np.linspace(0.0, np.pi, 64).reshape(8, 8)
    ca, sa = np.cos(theta), np.sin(theta)

    ur_ref, vr_ref = rotate_vector_field(u_np, v_np, ca, sa)
    t11_ref, t12_ref, t22_ref = rotate_tensor_field(t11_np, t12_np, t22_np, ca, sa)

    # 1) Silent corruption trap: chunk shape (4, 4, 4) has chunk.size == 64 == ca.size
    for chunks_u, chunks_v in [
        ((4, 4, 4), (4, 4, 4)),
        ((2, 4, 4), (2, 4, 4)),
        ((2, 4, 8), (4, 8, 4)),
    ]:
        u_da = da.from_array(u_np, chunks=chunks_u)
        v_da = da.from_array(v_np, chunks=chunks_v)
        ur_got, vr_got = rotate_vector_field(u_da, v_da, ca, sa)
        np.testing.assert_allclose(ur_got.compute(), ur_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(vr_got.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    # Also test 1D flattened cos_alpha/sin_alpha of size 64 with chunked (4, 4, 4)
    ur_1d, vr_1d = rotate_vector_field(
        da.from_array(u_np, chunks=(4, 4, 4)),
        da.from_array(v_np, chunks=(4, 4, 4)),
        ca.ravel(),
        sa.ravel(),
    )
    np.testing.assert_allclose(ur_1d.compute(), ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr_1d.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    # 2) Mixed NumPy + Dask in every component slot (vector and tensor)
    for u_in, v_in in [
        (u_np, da.from_array(v_np, chunks=(4, 4, 4))),
        (da.from_array(u_np, chunks=(2, 4, 4)), v_np),
    ]:
        ur_m, vr_m = rotate_vector_field(u_in, v_in, ca, sa)
        np.testing.assert_allclose(ur_m.compute(), ur_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(vr_m.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    for t11_in, t12_in, t22_in in [
        (t11_np, da.from_array(t12_np, chunks=(4, 4, 4)), t22_np),
        (t11_np, t12_np, da.from_array(t22_np, chunks=(2, 4, 4))),
        (
            da.from_array(t11_np, chunks=(4, 4, 4)),
            t12_np,
            da.from_array(t22_np, chunks=(2, 8, 4)),
        ),
    ]:
        r11, r12, r22 = rotate_tensor_field(t11_in, t12_in, t22_in, ca, sa)
        r11_v, r12_v, r22_v = r11.compute(), r12.compute(), r22.compute()
        np.testing.assert_allclose(r11_v, t11_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(r12_v, t12_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(r22_v, t22_ref, rtol=1e-13, atol=1e-14)
        # Tensor trace & determinant invariants
        np.testing.assert_allclose(
            r11_v + r22_v, t11_np + t22_np, rtol=1e-13, atol=1e-14
        )
        np.testing.assert_allclose(
            r11_v * r22_v - r12_v**2,
            t11_np * t22_np - t12_np**2,
            rtol=1e-13,
            atol=1e-14,
        )

    # 3) Mixed float32 + float64 promotes to float64 cleanly
    ur_mix, vr_mix = rotate_vector_field(
        da.from_array(u_np.astype(np.float32), chunks=(2, 4, 4)),
        da.from_array(v_np.astype(np.float64), chunks=(2, 4, 4)),
        ca,
        sa,
    )
    assert ur_mix.dtype == np.float64
    np.testing.assert_allclose(
        ur_mix.compute(),
        rotate_vector_field(u_np.astype(np.float32), v_np, ca, sa)[0],
        rtol=1e-13,
        atol=1e-14,
    )

    # 4) Dim-permuted DataArray pairs (both non-square and square horizontal dims, eager & Dask)
    u_xr = xr.DataArray(u_np, dims=("level", "y", "x"), attrs={"units": "m s-1"})
    v_xr_perm = xr.DataArray(np.transpose(v_np, (2, 0, 1)), dims=("x", "level", "y"))
    ur_xr_e, vr_xr_e = rotate_vector_field(u_xr, v_xr_perm, ca, sa)
    assert ur_xr_e.dims == ("level", "y", "x") and vr_xr_e.dims == ("level", "y", "x")
    np.testing.assert_allclose(ur_xr_e.values, ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr_xr_e.values, vr_ref, rtol=1e-13, atol=1e-14)

    ur_xr_d, vr_xr_d = rotate_vector_field(
        u_xr.chunk({"level": 2, "y": 4, "x": 4}),
        v_xr_perm.chunk({"x": 4, "level": 2, "y": 4}),
        ca,
        sa,
    )
    assert ur_xr_d.dims == ("level", "y", "x") and vr_xr_d.dims == ("level", "y", "x")
    np.testing.assert_allclose(ur_xr_d.compute().values, ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr_xr_d.compute().values, vr_ref, rtol=1e-13, atol=1e-14)


def test_uv_cartesian_mixed_numpy_dask_and_heterogeneous_chunks() -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(2360)
    u_np = rng.standard_normal((3, 8, 16))
    v_np = rng.standard_normal((3, 8, 16))

    vx_ref, vy_ref, vz_ref = uv_to_cartesian_3d(u_np, v_np, grid="F4")
    u_rt_ref, v_rt_ref = cartesian_3d_to_uv(vx_ref, vy_ref, vz_ref, grid="F4")
    np.testing.assert_allclose(u_rt_ref, u_np, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(v_rt_ref, v_np, rtol=1e-13, atol=1e-14)

    # Component 0 NumPy + Component 1 Dask (horizontally chunked)
    vx, vy, vz = uv_to_cartesian_3d(
        u_np, da.from_array(v_np, chunks=(2, 4, 8)), grid="F4"
    )
    np.testing.assert_allclose(vx.compute(), vx_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vy.compute(), vy_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vz.compute(), vz_ref, rtol=1e-13, atol=1e-14)

    # Mixed 3-component inputs in cartesian_3d_to_uv
    for args in [
        (vx_ref, da.from_array(vy_ref, chunks=(2, 4, 8)), vz_ref),
        (vx_ref, vy_ref, da.from_array(vz_ref, chunks=(1, 4, 8))),
        (
            da.from_array(vx_ref, chunks=(1, 4, 8)),
            da.from_array(vy_ref, chunks=(2, 8, 4)),
            vz_ref,
        ),
    ]:
        ug, vg = cartesian_3d_to_uv(*args, grid="F4")
        np.testing.assert_allclose(ug.compute(), u_np, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(vg.compute(), v_np, rtol=1e-13, atol=1e-14)


# =============================================================================
# #237: Same-grid inverse permutation for uv_to_cartesian_3d, cartesian_3d_to_uv, caas_filter
# =============================================================================


@pytest.mark.parametrize(
    "shape,axis,grid",
    [
        ((16, 8), (1, 0), "F4"),
        ((8, 8), (1, 0), regular_latlon_grid(lat_step=22.5, lon_step=45.0)),
        ((8, 5, 16), (0, 2), "F4"),
        ((8, 16, 16), (0, 2), "F4"),  # nlev == nlon trap
        ((16, 5, 8), (2, 0), "F4"),
        ((2, 16, 8, 3), (2, 1), "F4"),
        ((0, 8, 16), (1, 2), "F4"),
        ((8, 0, 16), (0, 2), "F4"),
    ],
)
def test_same_grid_vector_cartesian_preserves_reversed_and_nonadjacent_axes(
    shape: tuple[int, ...],
    axis: tuple[int, ...],
    grid: object,
) -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(237)
    u = rng.standard_normal(shape)
    v = rng.standard_normal(shape)

    vx, vy, vz = uv_to_cartesian_3d(u, v, grid=grid, axis=axis)
    assert vx.shape == shape and vy.shape == shape and vz.shape == shape
    u_rt, v_rt = cartesian_3d_to_uv(vx, vy, vz, grid=grid, axis=axis)
    assert u_rt.shape == shape and v_rt.shape == shape
    if u.size > 0:
        np.testing.assert_allclose(u_rt, u, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(v_rt, v, rtol=1e-13, atol=1e-14)

    # Dask parity
    chunks = tuple(max(1, d // 2) if d > 0 else 0 for d in shape)
    u_da = da.from_array(u, chunks=chunks)
    v_da = da.from_array(v, chunks=chunks)
    vx_d, vy_d, vz_d = uv_to_cartesian_3d(u_da, v_da, grid=grid, axis=axis)
    assert vx_d.shape == shape
    np.testing.assert_allclose(vx_d.compute(), vx, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vy_d.compute(), vy, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vz_d.compute(), vz, rtol=1e-13, atol=1e-14)

    u_rt_d, v_rt_d = cartesian_3d_to_uv(vx_d, vy_d, vz_d, grid=grid, axis=axis)
    assert u_rt_d.shape == shape
    if u.size > 0:
        np.testing.assert_allclose(u_rt_d.compute(), u, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(v_rt_d.compute(), v, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    "shape,axis,grid",
    [
        ((16, 8), (1, 0), "F4"),
        ((8, 8), (1, 0), regular_latlon_grid(lat_step=22.5, lon_step=45.0)),
        ((8, 3, 16), (0, 2), "F4"),
        ((8, 16, 16), (0, 2), "F4"),  # nlev == nlon trap
        ((16, 3, 8), (2, 0), "F4"),
    ],
)
def test_caas_filter_dask_vs_eager_reversed_and_nonadjacent_axes(
    shape: tuple[int, ...],
    axis: tuple[int, ...],
    grid: object,
) -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(2370)
    f_np = rng.uniform(-0.5, 1.5, size=shape)
    out_np = caas_filter(
        f_np, grid=grid, bounds="none", min_val=0.0, max_val=1.0, axis=axis
    )
    assert out_np.shape == shape

    chunks = tuple(max(1, d // 2) for d in shape)
    out_da = caas_filter(
        da.from_array(f_np, chunks=chunks),
        grid=grid,
        bounds="none",
        min_val=0.0,
        max_val=1.0,
        axis=axis,
    ).compute()
    assert out_da.shape == shape
    np.testing.assert_allclose(out_da, out_np, rtol=0.0, atol=0.0, equal_nan=True)

    # Check global weighted integral conservation
    areas = grid_cell_areas(grid)
    perm_to_end = tuple(i for i in range(len(shape)) if i not in axis) + axis
    f_end = np.transpose(f_np, perm_to_end).reshape(-1, areas.size)
    o_end = np.transpose(out_da, perm_to_end).reshape(-1, areas.size)
    np.testing.assert_allclose(
        np.sum(o_end * areas[None, :], axis=-1),
        np.sum(f_end * areas[None, :], axis=-1),
        rtol=1e-13,
        atol=1e-13,
    )


# =============================================================================
# #238: mass_weighted sp layout permutations, non-trailing NumPy aux in Dask, raw Dask per-field mask
# =============================================================================


@pytest.mark.parametrize("square_trap", [False, True])
def test_mass_weighted_all_dim_permutations_eager_dask_and_xarray(
    square_trap: bool,
) -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    if square_trap:
        ntime, nlev, nlat, nlon = 8, 4, 8, 8
        src_grid: object = regular_latlon_grid(lat_step=22.5, lon_step=45.0)
        tgt_grid: object = "LL30.0"
        lats = src_grid.lat_values()
        lons = src_grid.lon_values()
    else:
        ntime, nlev, nlat, nlon = 3, 4, 8, 16
        src_grid = "F4"
        tgt_grid = "F6"
        lats = gaussian_latitudes(nlat)
        lons = regular_longitudes(nlon)

    q_canon, sp_canon, ak, bk = _make_mw_fields(
        ntime=ntime, nlev=nlev, nlat=nlat, nlon=nlon, seed=238 + int(square_trap)
    )
    sp_2d = sp_canon[0]
    ref_canon = mass_weighted_conservative_interpolate(
        q_canon,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_canon,
        a=ak,
        b=bk,
        level_axis=1,
    )
    ref_2d_sp = mass_weighted_conservative_interpolate(
        q_canon,
        source_grid=src_grid,
        target_grid=tgt_grid,
        sp=sp_2d,
        a=ak,
        b=bk,
        level_axis=1,
    )

    dim_names = ("time", "lev", "latitude", "longitude")
    # Test all 24 permutations of (time, lev, lat, lon) for eager NumPy (with 3D sp),
    # Dask array (with 2D sp), and DataArray (eager + Dask).
    for perm in itertools.permutations(range(4)):
        q_p = np.transpose(q_canon, perm)
        h_axes = (perm.index(2), perm.index(3))
        lev_ax = perm.index(1)

        # sp_canon has dims (0=time, 1=lat, 2=lon), corresponding to perm without lev(1)
        perm_no_lev = [p for p in perm if p != 1]
        sp_perm = tuple(0 if p == 0 else (1 if p == 2 else 2) for p in perm_no_lev)
        sp_p = np.transpose(sp_canon, sp_perm)

        # Expected dim order mirrors _restore_horizontal_order: target (lat, lon) spliced at min(h_axes).
        insert_pos = sum(1 for idx in range(min(h_axes)) if idx not in h_axes)
        expected_order_list = [p for p in perm if p in (0, 1)]
        expected_order_list[insert_pos:insert_pos] = [2, 3]
        expected_order = tuple(expected_order_list)

        out_np = mass_weighted_conservative_interpolate(
            q_p,
            source_grid=src_grid,
            target_grid=tgt_grid,
            sp=sp_p,
            a=ak,
            b=bk,
            axis=h_axes,
            level_axis=lev_ax,
        )
        np.testing.assert_allclose(
            out_np,
            np.transpose(ref_canon, expected_order),
            rtol=1e-13,
            atol=1e-14,
            equal_nan=True,
        )

        # Dask array with 2D spatial sp
        chunks = tuple(max(1, d // 2) for d in q_p.shape)
        out_dask = mass_weighted_conservative_interpolate(
            da.from_array(q_p, chunks=chunks),
            source_grid=src_grid,
            target_grid=tgt_grid,
            sp=sp_2d,
            a=ak,
            b=bk,
            axis=h_axes,
            level_axis=lev_ax,
        ).compute()
        np.testing.assert_allclose(
            out_dask,
            np.transpose(ref_2d_sp, expected_order),
            rtol=1e-13,
            atol=1e-14,
            equal_nan=True,
        )

    # DataArray eager & Dask spot-checks with non-canonical dim order
    da_orig = xr.DataArray(
        q_canon,
        dims=dim_names,
        coords={"latitude": lats, "longitude": lons},
    )
    sp_da = xr.DataArray(
        sp_canon,
        dims=("time", "latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    for target_dims in [
        ("latitude", "longitude", "time", "lev"),
        ("lev", "latitude", "time", "longitude"),
        ("longitude", "lev", "latitude", "time"),
    ]:
        da_p = da_orig.transpose(*target_dims)
        out_xr_e = mass_weighted_conservative_interpolate(
            da_p,
            source_grid=src_grid,
            target_grid=tgt_grid,
            sp=sp_da,
            a=ak,
            b=bk,
        )
        lead_expected = [d for d in target_dims if d not in ("latitude", "longitude")]
        expected_e = np.transpose(
            ref_canon,
            (
                dim_names.index(lead_expected[0]),
                dim_names.index(lead_expected[1]),
                2,
                3,
            ),
        )
        np.testing.assert_allclose(out_xr_e.values, expected_e, rtol=1e-13, atol=1e-14)

        out_xr_d = mass_weighted_conservative_interpolate(
            da_p.chunk({target_dims[0]: 2, target_dims[1]: 2}),
            source_grid=src_grid,
            target_grid=tgt_grid,
            sp=sp_2d,
            a=ak,
            b=bk,
        ).compute()
        expected_d = np.transpose(
            ref_2d_sp,
            (
                dim_names.index(lead_expected[0]),
                dim_names.index(lead_expected[1]),
                2,
                3,
            ),
        )
        np.testing.assert_allclose(out_xr_d.values, expected_d, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    "fn,extra_kwargs",
    [
        (
            conservative_interpolate,
            {"order": 1, "missing_policy": "missing_if_all_missing"},
        ),
        (
            conservative_interpolate,
            {"order": 2, "missing_policy": "missing_if_all_missing"},
        ),
        (knn_interpolate, {"k": 4, "missing_policy": "missing_if_all_missing"}),
        (voronoi_interpolate, {"missing_policy": "missing_if_all_missing"}),
        (fe_interpolate, {"missing_policy": "missing_if_all_missing"}),
        (restructure_interpolate, {}),
    ],
)
@pytest.mark.parametrize("axis", [(-2, -1), (0, 1), (0, 2), (1, 0)])
def test_raw_dask_per_field_src_mask_and_nontrailing_aux_parity(
    fn,
    extra_kwargs: dict[str, object],
    axis: tuple[int, int],
) -> None:
    da = pytest.importorskip("dask.array")

    src_grid = "F4"
    tgt_grid = "F6"
    n_fields = 3
    nlat, nlon = 8, 16
    rng = np.random.default_rng(2380)
    vals_canon = 280.0 + 10.0 * rng.standard_normal((n_fields, nlat, nlon))
    mask_canon = np.ones((n_fields, nlat, nlon), dtype=bool)
    mask_canon[0, :2, :4] = False
    mask_canon[1, 3:5, 5:9] = False
    mask_canon[2, -2:, -4:] = False

    if axis == (-2, -1):
        perm = (0, 1, 2)
    else:
        lead_ax = next(i for i in range(3) if i not in axis)
        inv = (lead_ax, axis[0], axis[1])
        perm = tuple(inv.index(i) for i in range(3))

    vals = np.transpose(vals_canon, perm)
    mask = np.transpose(mask_canon, perm)

    ref = fn(
        vals,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_mask=mask,
        axis=axis,
        **extra_kwargs,
    )
    chunks = tuple(max(1, d // 2) for d in vals.shape)
    got = fn(
        da.from_array(vals, chunks=chunks),
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_mask=mask,
        axis=axis,
        **extra_kwargs,
    ).compute()
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0, equal_nan=True)


# =============================================================================
# #237 (Part 3): Regridder._regrid_into reversed / non-trailing / non-adjacent axis parity
# =============================================================================


@pytest.mark.parametrize("method", ["bilinear", "conservative"])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize(
    "shape,axis,src_grid,tgt_grid",
    [
        ((16, 8), (1, 0), "F4", "F6"),
        ((8, 8), (1, 0), regular_latlon_grid(lat_step=22.5, lon_step=45.0), "LL30.0"),
        ((8, 16, 3), (0, 1), "F4", "F6"),
        (
            (8, 8, 8),
            (0, 1),
            regular_latlon_grid(lat_step=22.5, lon_step=45.0),
            "LL30.0",
        ),
        ((8, 3, 16), (0, 2), "F4", "F6"),
        ((8, 16, 16), (0, 2), "F4", "F6"),
    ],
)
def test_regridder_regrid_into_axis_and_mask_parity(
    method: str,
    use_mask: bool,
    shape: tuple[int, ...],
    axis: tuple[int, int],
    src_grid: object,
    tgt_grid: object,
) -> None:
    rng = np.random.default_rng(2373)
    arr = 270.0 + 15.0 * rng.standard_normal(shape)
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axis)
    arr_moved = np.transpose(arr, leading_axes + axis)
    leading_shape = tuple(arr.shape[i] for i in leading_axes)

    src_mask = None
    src_mask_moved = None
    if use_mask:
        src_mask = np.ones(shape, dtype=bool)
        slicer = [slice(None)] * arr.ndim
        slicer[axis[0]] = slice(0, 2)
        slicer[axis[1]] = slice(0, 3)
        src_mask[tuple(slicer)] = False
        src_mask_moved = np.transpose(src_mask, leading_axes + axis)

    rg_kwargs = {"src_mask": src_mask} if use_mask else {}
    rg_moved_kwargs = {"src_mask": src_mask_moved} if use_mask else {}
    rg = Regridder(src_grid, tgt_grid, method=method, **rg_kwargs)
    rg_moved = Regridder(src_grid, tgt_grid, method=method, **rg_moved_kwargs)

    ref_moved = rg_moved.regrid_values(arr_moved, axis=-1)
    ref_axis = rg.regrid_values(arr, axis=axis)
    out = np.empty(leading_shape + rg.target_shape, dtype=np.float64)
    got = rg._regrid_into(arr, out=out, axis=axis)
    assert got is out
    np.testing.assert_allclose(got, ref_moved, rtol=1e-13, atol=1e-14, equal_nan=True)

    ref_axis_at_end = np.transpose(ref_axis, leading_axes + axis)
    np.testing.assert_allclose(
        got, ref_axis_at_end, rtol=1e-13, atol=1e-14, equal_nan=True
    )

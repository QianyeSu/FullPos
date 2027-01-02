"""Regression tests for unified DataArray coordinate and orientation alignment."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._grid_utils import (
    RegularGridOrient,
    _apply_regular_grid_orient,
    _resolve_regular_grid_orient,
)
from fullpos.grids import (
    GaussianGrid,
    RegularLatLonGrid,
    gaussian_latitudes,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)
from fullpos.interpolation._grid_utils import _gaussian_latitudes_ecmwf_ro
from fullpos.interpolation.xarray import regrid_data_array
from fullpos.surface import masked_regrid_data_array, masked_regrid_values


def _square_ll_grid(n: int = 4) -> RegularLatLonGrid:
    lats = tuple(float(x) for x in np.linspace(60.0, -60.0, n, dtype=np.float64))
    lons = tuple(
        float(x) for x in np.linspace(0.0, 360.0 - 360.0 / n, n, dtype=np.float64)
    )
    return RegularLatLonGrid(
        name=f"LL_SQ{n}", nlat=n, nlon=n, latitudes=lats, longitudes=lons
    )


def test_sl3d_query_coord_alignment_transposed_and_orthogonal_1d() -> None:
    """SL3D aligns transposed 2D square DataArray queries and broadcasts orthogonal 1D coords."""
    lats = np.linspace(60.0, -60.0, 7, dtype=np.float64)
    lons = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    levels = np.array([100.0, 500.0, 900.0], dtype=np.float64)

    lev3, lat3, lon3 = np.meshgrid(levels, lats, lons, indexing="ij")
    field_vals = 280.0 + 0.25 * lat3 + 0.05 * np.sin(np.deg2rad(lon3)) - 0.01 * lev3
    field = xr.DataArray(
        field_vals,
        dims=("level", "latitude", "longitude"),
        coords={"level": levels, "latitude": lats, "longitude": lons},
    )

    q_lat_1d = np.array([-30.0, -10.0, 15.0, 40.0], dtype=np.float64)
    q_lon_1d = np.array([20.0, 95.0, 185.0, 270.0], dtype=np.float64)
    q_lat_2d, q_lon_2d = np.meshgrid(q_lat_1d, q_lon_1d, indexing="ij")

    lat_canon = xr.DataArray(q_lat_2d, dims=("y", "x"))
    lon_canon = xr.DataArray(q_lon_2d, dims=("y", "x"))
    lon_trans = xr.DataArray(q_lon_2d.T, dims=("x", "y"))

    ref = fp.interpolate_3d_points(field, lat=lat_canon, lon=lon_canon, level=500.0)
    got_trans = fp.interpolate_3d_points(
        field, lat=lat_canon, lon=lon_trans, level=500.0
    )

    assert got_trans.dims == ("y", "x")
    np.testing.assert_allclose(got_trans.values, ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        got_trans.coords["longitude"].values,
        ref.coords["longitude"].values,
        rtol=1e-12,
        atol=1e-12,
    )

    lat_1d_da = xr.DataArray(q_lat_1d, dims=("q_lat",), coords={"q_lat": np.arange(4)})
    lon_1d_da = xr.DataArray(
        q_lon_1d, dims=("q_lon",), coords={"q_lon": np.arange(10, 14)}
    )
    got_ortho = fp.interpolate_3d_points(
        field, lat=lat_1d_da, lon=lon_1d_da, level=500.0
    )

    assert got_ortho.dims == ("q_lat", "q_lon")
    assert got_ortho.shape == (4, 4)
    np.testing.assert_allclose(got_ortho.values, ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got_ortho.coords["q_lat"].values, np.arange(4))
    np.testing.assert_array_equal(got_ortho.coords["q_lon"].values, np.arange(10, 14))


def test_knn_interpolate_consistent_xy_and_yx_dataarray_coords() -> None:
    """knn_interpolate aligns DataArray source/target coordinates and values by dim name."""
    lat_1d = np.array([40.0, 20.0, -10.0, -35.0], dtype=np.float64)
    lon_1d = np.array([10.0, 80.0, 160.0, 250.0], dtype=np.float64)
    lat_yx, lon_yx = np.meshgrid(lat_1d, lon_1d, indexing="ij")
    vals_yx = 300.0 + 1.5 * lat_yx - 0.1 * lon_yx

    da_yx = xr.DataArray(vals_yx, dims=("y", "x"))
    src_lat_yx = xr.DataArray(lat_yx, dims=("y", "x"))
    src_lon_yx = xr.DataArray(lon_yx, dims=("y", "x"))

    da_xy = xr.DataArray(vals_yx.T, dims=("x", "y"))
    src_lat_xy = xr.DataArray(lat_yx.T, dims=("x", "y"))
    src_lon_xy = xr.DataArray(lon_yx.T, dims=("x", "y"))

    tgt_lat_2d, tgt_lon_2d = np.meshgrid(
        np.array([30.0, -20.0], dtype=np.float64),
        np.array([45.0, 200.0], dtype=np.float64),
        indexing="ij",
    )
    tgt_lat_da = xr.DataArray(tgt_lat_2d, dims=("ty", "tx"))
    tgt_lon_da = xr.DataArray(tgt_lon_2d, dims=("ty", "tx"))
    tgt_lon_trans = xr.DataArray(tgt_lon_2d.T, dims=("tx", "ty"))

    ref = fp.knn_interpolate(
        da_yx,
        source_lats=src_lat_yx,
        source_lons=src_lon_yx,
        target_lats=tgt_lat_da,
        target_lons=tgt_lon_da,
        k=3,
    )
    got_xy = fp.knn_interpolate(
        da_xy,
        source_lats=src_lat_xy,
        source_lons=src_lon_xy,
        target_lats=tgt_lat_da,
        target_lons=tgt_lon_da,
        k=3,
    )
    got_mixed_src = fp.knn_interpolate(
        da_xy,
        source_lats=src_lat_yx,
        source_lons=src_lon_xy,
        target_lats=tgt_lat_da,
        target_lons=tgt_lon_trans,
        k=3,
    )

    np.testing.assert_allclose(got_xy.values, ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_mixed_src.values, ref.values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("use_dask", [False, True])
def test_rotate_vector_and_tensor_non_trailing_spatial_dims_and_mixed_inputs(
    use_dask: bool,
) -> None:
    """rotate_vector_field and rotate_tensor_field align 2D factors onto non-trailing spatial dims."""
    rng = np.random.default_rng(42)
    shape = (4, 4, 4)  # Square & equal-length so trailing broadcast corrupts silently.
    u_np = rng.normal(size=shape)
    v_np = rng.normal(size=shape)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(4, 4))
    cos_np = np.cos(angles)
    sin_np = np.sin(angles)

    u_ref = u_np * cos_np[:, :, None] + v_np * sin_np[:, :, None]
    v_ref = -u_np * sin_np[:, :, None] + v_np * cos_np[:, :, None]

    u_da = xr.DataArray(u_np, dims=("lat", "lon", "time"))
    v_da = xr.DataArray(v_np, dims=("lat", "lon", "time"))
    if use_dask:
        u_da = u_da.chunk({"time": 2})
        v_da = v_da.chunk({"time": 2})

    cos_da = xr.DataArray(cos_np, dims=("lat", "lon"))
    sin_da_trans = xr.DataArray(sin_np.T, dims=("lon", "lat"))

    u_out, v_out = fp.rotate_vector_field(u_da, v_da, cos_da, sin_da_trans)
    if use_dask:
        assert hasattr(u_out.data, "chunks")
        u_out, v_out = u_out.compute(), v_out.compute()

    assert u_out.dims == ("lat", "lon", "time")
    np.testing.assert_allclose(u_out.values, u_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_out.values, v_ref, rtol=1e-12, atol=1e-12)

    # Mixed DataArray + NumPy field inputs still align DataArray rotation factors.
    u_mix, v_mix = fp.rotate_vector_field(u_da, v_np, cos_da, sin_da_trans)
    if use_dask:
        u_mix, v_mix = u_mix.compute(), v_mix.compute()
    np.testing.assert_allclose(np.asarray(u_mix), u_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(v_mix), v_ref, rtol=1e-12, atol=1e-12)

    # Sibling rotate_tensor_field shares _rotate_field_tuple.
    t11_np = rng.normal(size=shape)
    t12_np = rng.normal(size=shape)
    t22_np = rng.normal(size=shape)
    t11_da = xr.DataArray(t11_np, dims=("lat", "lon", "time"))
    t12_da = xr.DataArray(t12_np, dims=("lat", "lon", "time"))
    t22_da = xr.DataArray(t22_np, dims=("lat", "lon", "time"))
    if use_dask:
        t11_da = t11_da.chunk({"time": 2})
        t12_da = t12_da.chunk({"time": 2})
        t22_da = t22_da.chunk({"time": 2})

    r11, r12, r22 = fp.rotate_tensor_field(t11_da, t12_da, t22_da, cos_da, sin_da_trans)
    if use_dask:
        r11, r12, r22 = r11.compute(), r12.compute(), r22.compute()

    ref11, ref12, ref22 = fp.rotate_tensor_field(
        t11_np.transpose(2, 0, 1),
        t12_np.transpose(2, 0, 1),
        t22_np.transpose(2, 0, 1),
        cos_np,
        sin_np,
    )
    np.testing.assert_allclose(
        r11.values, ref11.transpose(1, 2, 0), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        r12.values, ref12.transpose(1, 2, 0), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        r22.values, ref22.transpose(1, 2, 0), rtol=1e-12, atol=1e-12
    )


def test_mass_weighted_conservative_surface_pressure_alignment_2d_and_nd() -> None:
    """mass_weighted_conservative_interpolate aligns 2D and N-D DataArray sp on eager and Dask paths."""
    src_grid = _square_ll_grid(4)
    tgt_grid = _square_ll_grid(3)
    rng = np.random.default_rng(7)

    ak = np.array([0.0, 20000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.4, 1.0], dtype=np.float64)

    q_np = rng.uniform(250.0, 310.0, size=(2, 2, 4, 4))
    sp_2d_np = np.array(
        [
            [95000.0, 96000.0, 97000.0, 98000.0],
            [99000.0, 100000.0, 101000.0, 102000.0],
            [103000.0, 104000.0, 105000.0, 106000.0],
            [107000.0, 108000.0, 109000.0, 110000.0],
        ],
        dtype=np.float64,
    )
    sp_3d_np = np.stack([sp_2d_np, sp_2d_np * 0.92 + 5000.0], axis=0)

    lats_arr = np.asarray(src_grid.latitudes, dtype=np.float64)
    lons_arr = np.asarray(src_grid.longitudes, dtype=np.float64)
    q_da = xr.DataArray(
        q_np,
        dims=("time", "hybrid", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "hybrid": [1, 2],
            "latitude": lats_arr,
            "longitude": lons_arr,
        },
    )
    sp_2d_trans = xr.DataArray(
        sp_2d_np.T,
        dims=("longitude", "latitude"),
        coords={"longitude": lons_arr, "latitude": lats_arr},
    )
    sp_3d_trans = xr.DataArray(
        sp_3d_np.transpose(0, 2, 1),
        dims=("time", "longitude", "latitude"),
        coords={"time": [0, 1], "longitude": lons_arr, "latitude": lats_arr},
    )

    ref_2d = fp.mass_weighted_conservative_interpolate(
        q_np,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_2d_np,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    )
    ref_3d = fp.mass_weighted_conservative_interpolate(
        q_np,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_3d_np,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    )

    # Eager & Dask DataArray paths
    out_da_2d = fp.mass_weighted_conservative_interpolate(
        q_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_2d_trans,
        hybrid_coefficients=(ak, bk),
    )
    out_da_2d_dask = fp.mass_weighted_conservative_interpolate(
        q_da.chunk({"time": 1}),
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_2d_trans,
        hybrid_coefficients=(ak, bk),
    ).compute()
    out_da_3d = fp.mass_weighted_conservative_interpolate(
        q_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_3d_trans,
        hybrid_coefficients=(ak, bk),
    )
    out_da_3d_dask = fp.mass_weighted_conservative_interpolate(
        q_da.chunk({"time": 1}),
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_3d_trans,
        hybrid_coefficients=(ak, bk),
    ).compute()

    np.testing.assert_allclose(out_da_2d.values, ref_2d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_da_2d_dask.values, ref_2d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_da_3d.values, ref_3d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_da_3d_dask.values, ref_3d, rtol=1e-12, atol=1e-12)

    # Eager & Dask raw-array paths
    q_dask = da.from_array(q_np, chunks=(1, 2, 4, 4))
    out_np_2d = fp.mass_weighted_conservative_interpolate(
        q_np,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_2d_trans,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    )
    out_dask_2d = fp.mass_weighted_conservative_interpolate(
        q_dask,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_2d_trans,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    ).compute()
    out_np_3d = fp.mass_weighted_conservative_interpolate(
        q_np,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_3d_trans,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    )
    out_dask_3d = fp.mass_weighted_conservative_interpolate(
        q_dask,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_3d_trans,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    ).compute()

    np.testing.assert_allclose(out_np_2d, ref_2d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_dask_2d, ref_2d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_np_3d, ref_3d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_dask_3d, ref_3d, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("use_dask", [False, True])
def test_regrid_data_array_normalizes_ascending_lat_and_shifted_lon(
    use_dask: bool,
) -> None:
    """regrid_data_array produces identical output for ascending lat and [-180, 180) lon."""
    src = parse_grid("F8")
    tgt = parse_grid("F6")
    assert isinstance(src, GaussianGrid) and isinstance(tgt, GaussianGrid)

    lats = np.asarray(_gaussian_latitudes_ecmwf_ro(src.nlat), dtype=np.float64)
    lons = np.linspace(0.0, 360.0, src.work_nlon, endpoint=False, dtype=np.float64)
    lat2, lon2 = np.meshgrid(lats, lons, indexing="ij")
    # Asymmetric field in both hemisphere and longitude to detect flips or 180-deg shifts.
    vals_canon = (
        280.0
        + 15.0 * np.sin(np.deg2rad(lat2))
        + 8.0 * np.cos(np.deg2rad(lat2)) * np.cos(np.deg2rad(lon2 - 40.0))
    )
    vals_3d = np.stack([vals_canon, vals_canon * 1.05 + 2.0], axis=0)

    da_canon = xr.DataArray(
        vals_3d,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
    )

    # Ascending latitudes (south-to-north)
    da_asc = xr.DataArray(
        vals_3d[:, ::-1, :],
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats[::-1], "longitude": lons},
    )

    # Shifted longitudes [-180, 180)
    half = src.work_nlon // 2
    lons_shifted = np.where(lons >= 180.0, lons - 360.0, lons)
    lons_shifted = np.roll(lons_shifted, half)
    da_shift = xr.DataArray(
        np.roll(vals_3d, half, axis=-1),
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons_shifted},
    )

    # Both ascending latitudes and [-180, 180) longitudes, plus transposed spatial dims
    da_both_trans = xr.DataArray(
        np.roll(vals_3d[:, ::-1, :], half, axis=-1).transpose(0, 2, 1),
        dims=("time", "longitude", "latitude"),
        coords={"time": [0, 1], "longitude": lons_shifted, "latitude": lats[::-1]},
    )

    if use_dask:
        da_canon = da_canon.chunk({"time": 1})
        da_asc = da_asc.chunk({"time": 1})
        da_shift = da_shift.chunk({"time": 1})
        da_both_trans = da_both_trans.chunk({"time": 1})

    ref = regrid_data_array(da_canon, source_grid=src, target_grid=tgt)
    out_asc = regrid_data_array(da_asc, source_grid=src, target_grid=tgt)
    out_shift = regrid_data_array(da_shift, source_grid=src, target_grid=tgt)
    out_both = regrid_data_array(da_both_trans, source_grid=src, target_grid=tgt)

    if use_dask:
        assert hasattr(out_asc.data, "chunks")
        assert hasattr(out_shift.data, "chunks")
        assert hasattr(out_both.data, "chunks")
        ref, out_asc, out_shift, out_both = (
            ref.compute(),
            out_asc.compute(),
            out_shift.compute(),
            out_both.compute(),
        )

    np.testing.assert_allclose(out_asc.values, ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_shift.values, ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_both.values, ref.values, rtol=1e-12, atol=1e-12)


def test_masked_regrid_values_eager_numpy_matches_dask_with_transposed_da_mask() -> (
    None
):
    """masked_regrid_values aligns transposed DataArray source_mask on eager NumPy identically to Dask."""
    src_grid = _square_ll_grid(4)
    tgt_grid = _square_ll_grid(3)
    rng = np.random.default_rng(19)

    vals_2d = rng.uniform(260.0, 300.0, size=(4, 4))
    mask_canon_np = np.array(
        [
            [True, False, True, True],
            [False, False, True, False],
            [True, True, False, True],
            [False, True, True, True],
        ],
        dtype=bool,
    )
    lats_arr = np.asarray(src_grid.latitudes, dtype=np.float64)
    lons_arr = np.asarray(src_grid.longitudes, dtype=np.float64)
    mask_trans_da = xr.DataArray(
        mask_canon_np.T,
        dims=("longitude", "latitude"),
        coords={"longitude": lons_arr, "latitude": lats_arr},
    )

    ref_2d = masked_regrid_values(
        vals_2d, source_grid=src_grid, target_grid=tgt_grid, source_mask=mask_canon_np
    )
    got_eager_2d = masked_regrid_values(
        vals_2d, source_grid=src_grid, target_grid=tgt_grid, source_mask=mask_trans_da
    )
    got_dask_2d = masked_regrid_values(
        da.from_array(vals_2d, chunks=(4, 4)),
        source_grid=src_grid,
        target_grid=tgt_grid,
        source_mask=mask_trans_da,
    ).compute()

    np.testing.assert_allclose(
        got_eager_2d, ref_2d, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_dask_2d, ref_2d, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3D with per-timestep transposed DataArray mask
    vals_3d = rng.uniform(260.0, 300.0, size=(2, 4, 4))
    mask_3d_np = np.stack([mask_canon_np, ~mask_canon_np], axis=0)
    mask_3d_trans = xr.DataArray(
        mask_3d_np.transpose(0, 2, 1),
        dims=("time", "longitude", "latitude"),
        coords={"time": [0, 1], "longitude": lons_arr, "latitude": lats_arr},
    )

    ref_3d = masked_regrid_values(
        vals_3d, source_grid=src_grid, target_grid=tgt_grid, source_mask=mask_3d_np
    )
    got_eager_3d = masked_regrid_values(
        vals_3d, source_grid=src_grid, target_grid=tgt_grid, source_mask=mask_3d_trans
    )
    got_dask_3d = masked_regrid_values(
        da.from_array(vals_3d, chunks=(1, 4, 4)),
        source_grid=src_grid,
        target_grid=tgt_grid,
        source_mask=mask_3d_trans,
    ).compute()

    np.testing.assert_allclose(
        got_eager_3d, ref_3d, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_dask_3d, ref_3d, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_rotate_vector_and_tensor_non_trailing_lazy_dask_factors_zero_compute() -> None:
    """Non-trailing and intermediate Dask DataArray rotation factors stay strictly lazy."""
    dask = pytest.importorskip("dask")
    from dask.callbacks import Callback

    from fullpos._xarray_compat import is_dask_xarray

    class _LazyTracker:
        def __init__(self) -> None:
            self.scheduler_starts = 0
            self.producer_calls = 0
            tracker = self

            class _Cb(Callback):
                def _start(self, dsk):
                    tracker.scheduler_starts += 1

            self._cb = _Cb()

        def __enter__(self):
            self._cb.__enter__()
            return self

        def __exit__(self, *args) -> None:
            self._cb.__exit__(*args)

        def make_array(self, arr: np.ndarray, chunks):
            arr_np = np.asarray(arr)

            def _produce() -> np.ndarray:
                self.producer_calls += 1
                return arr_np.copy()

            return da.from_delayed(
                dask.delayed(_produce)(), shape=arr_np.shape, dtype=arr_np.dtype
            ).rechunk(chunks)

    rng = np.random.default_rng(73)
    shape = (4, 5, 4)
    u_np = rng.normal(size=shape)
    v_np = rng.normal(size=shape)
    t11_np = rng.normal(size=shape)
    t12_np = rng.normal(size=shape)
    t22_np = rng.normal(size=shape)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(4, 5))
    cos_np = np.cos(angles)
    sin_np = np.sin(angles)

    u_ref = u_np * cos_np[:, :, None] + v_np * sin_np[:, :, None]
    v_ref = -u_np * sin_np[:, :, None] + v_np * cos_np[:, :, None]
    ref11, ref12, ref22 = fp.rotate_tensor_field(
        t11_np.transpose(2, 0, 1),
        t12_np.transpose(2, 0, 1),
        t22_np.transpose(2, 0, 1),
        cos_np,
        sin_np,
    )

    # 1. Dask fields + non-trailing lazy Dask DataArray cos/sin (with transposed sin)
    tracker = _LazyTracker()
    with tracker:
        u_da = xr.DataArray(
            tracker.make_array(u_np, (4, 5, 2)), dims=("lat", "lon", "time")
        )
        v_da = xr.DataArray(
            tracker.make_array(v_np, (4, 5, 2)), dims=("lat", "lon", "time")
        )
        cos_da = xr.DataArray(tracker.make_array(cos_np, (2, 5)), dims=("lat", "lon"))
        sin_da_t = xr.DataArray(
            tracker.make_array(sin_np.T, (5, 2)), dims=("lon", "lat")
        )

        u_out, v_out = fp.rotate_vector_field(u_da, v_da, cos_da, sin_da_t)
        assert is_dask_xarray(u_out) and is_dask_xarray(v_out)
        assert u_out.dims == ("lat", "lon", "time")
        assert tracker.scheduler_starts == 0
        assert tracker.producer_calls == 0

        ru, rv = dask.compute(u_out, v_out)
        assert tracker.scheduler_starts == 1
        assert tracker.producer_calls == 4

    np.testing.assert_allclose(ru.values, u_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rv.values, v_ref, rtol=1e-12, atol=1e-12)

    # 2. Eager DataArray fields + non-trailing lazy Dask DataArray cos/sin (vector + tensor)
    tracker2 = _LazyTracker()
    with tracker2:
        u_eager = xr.DataArray(u_np, dims=("lat", "lon", "time"))
        v_eager = xr.DataArray(v_np, dims=("lat", "lon", "time"))
        t11_eager = xr.DataArray(t11_np, dims=("lat", "lon", "time"))
        t12_eager = xr.DataArray(t12_np, dims=("lat", "lon", "time"))
        t22_eager = xr.DataArray(t22_np, dims=("lat", "lon", "time"))
        cos_da2 = xr.DataArray(tracker2.make_array(cos_np, (2, 5)), dims=("lat", "lon"))
        sin_da2 = xr.DataArray(
            tracker2.make_array(sin_np.T, (5, 2)), dims=("lon", "lat")
        )

        lu2, lv2 = fp.rotate_vector_field(u_eager, v_eager, cos_da2, sin_da2)
        l11, l12, l22 = fp.rotate_tensor_field(
            t11_eager, t12_eager, t22_eager, cos_da2, sin_da2
        )
        assert is_dask_xarray(lu2) and is_dask_xarray(lv2)
        assert is_dask_xarray(l11) and is_dask_xarray(l12) and is_dask_xarray(l22)
        assert tracker2.scheduler_starts == 0
        assert tracker2.producer_calls == 0

    ru2, rv2, r11, r12, r22 = dask.compute(lu2, lv2, l11, l12, l22)
    np.testing.assert_allclose(ru2.values, u_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rv2.values, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        r11.values, ref11.transpose(1, 2, 0), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        r12.values, ref12.transpose(1, 2, 0), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        r22.values, ref22.transpose(1, 2, 0), rtol=1e-12, atol=1e-12
    )

    # 3. 1D intermediate-dim lazy Dask DataArray factors on ("time", "lat", "lon")
    ang_1d = rng.uniform(0.0, 2.0 * np.pi, size=(4,))
    c1d, s1d = np.cos(ang_1d), np.sin(ang_1d)
    u_tlx = u_np.transpose(2, 0, 1)
    v_tlx = v_np.transpose(2, 0, 1)
    u_ref_1d = u_tlx * c1d[None, :, None] + v_tlx * s1d[None, :, None]
    v_ref_1d = -u_tlx * s1d[None, :, None] + v_tlx * c1d[None, :, None]

    tracker3 = _LazyTracker()
    with tracker3:
        u_3 = xr.DataArray(
            tracker3.make_array(u_tlx, (2, 4, 5)), dims=("time", "lat", "lon")
        )
        v_3 = xr.DataArray(
            tracker3.make_array(v_tlx, (2, 4, 5)), dims=("time", "lat", "lon")
        )
        c_3 = xr.DataArray(tracker3.make_array(c1d, (2,)), dims=("lat",))
        s_3 = xr.DataArray(tracker3.make_array(s1d, (2,)), dims=("lat",))
        lu3, lv3 = fp.rotate_vector_field(u_3, v_3, c_3, s_3)
        assert is_dask_xarray(lu3) and is_dask_xarray(lv3)
        assert tracker3.scheduler_starts == 0
        assert tracker3.producer_calls == 0

    ru3, rv3 = dask.compute(lu3, lv3)
    np.testing.assert_allclose(ru3.values, u_ref_1d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rv3.values, v_ref_1d, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ntime", [2, 4])
def test_mass_weighted_conservative_noncanonical_dask_eager_sp_parity(
    ntime: int,
) -> None:
    """Non-canonical (lat, time, lev, lon) Dask and eager NumPy match canonical for ntime!=nlat and ntime==nlat."""
    src_grid = parse_grid("LL45.0")
    tgt_grid = parse_grid("LL90.0")
    assert isinstance(src_grid, RegularLatLonGrid) and isinstance(
        tgt_grid, RegularLatLonGrid
    )
    nlat, nlon = src_grid.nlat, src_grid.nlon
    nlev = 3
    rng = np.random.default_rng(193 + ntime)

    ak = np.array([0.0, 15000.0, 35000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.15, 0.55, 1.0], dtype=np.float64)

    q_canon = rng.uniform(240.0, 310.0, size=(ntime, nlev, nlat, nlon))
    # Vary strongly along both time and lat so any silent (time, lat) transpose causes large error.
    t_scale = np.linspace(88000.0, 103000.0, ntime)[:, None, None]
    lat_grad = np.linspace(-4000.0, 4000.0, nlat)[None, :, None]
    lon_grad = np.linspace(-1500.0, 1500.0, nlon)[None, None, :]
    sp_canon = t_scale + lat_grad + lon_grad

    ref = fp.mass_weighted_conservative_interpolate(
        q_canon,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_canon,
        hybrid_coefficients=(ak, bk),
        level_axis=1,
    )

    # Permute to non-canonical (lat, time, lev, lon) with axis=(0, 3), level_axis=2
    q_perm = np.transpose(q_canon, (2, 0, 1, 3)).copy()
    sp_perm = np.transpose(sp_canon, (1, 0, 2)).copy()

    eager_perm = fp.mass_weighted_conservative_interpolate(
        q_perm,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_perm,
        hybrid_coefficients=(ak, bk),
        axis=(0, 3),
        level_axis=2,
    )
    q_perm_dask = da.from_array(q_perm, chunks=(nlat, 1, nlev, nlon))
    dask_perm = fp.mass_weighted_conservative_interpolate(
        q_perm_dask,
        source_grid=src_grid,
        target_grid=tgt_grid,
        surface_pressure=sp_perm,
        hybrid_coefficients=(ak, bk),
        axis=(0, 3),
        level_axis=2,
    ).compute()

    expected_perm = np.transpose(ref, (2, 3, 0, 1))
    np.testing.assert_allclose(eager_perm, expected_perm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dask_perm, expected_perm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dask_perm, eager_perm, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("square_grid", [False, True])
def test_mass_weighted_conservative_eager_and_dask_transposed_da_dp_parity(
    square_grid: bool,
) -> None:
    """Eager NumPy and raw Dask both align transposed DataArray dp (rectangular and square grids)."""
    if square_grid:
        src_grid = _square_ll_grid(4)
        tgt_grid = _square_ll_grid(3)
    else:
        src_grid = parse_grid("LL45.0")
        tgt_grid = parse_grid("LL90.0")
    assert isinstance(src_grid, RegularLatLonGrid) and isinstance(
        tgt_grid, RegularLatLonGrid
    )
    nlat, nlon = src_grid.nlat, src_grid.nlon
    ntime, nlev = 2, 3
    rng = np.random.default_rng(211 + int(square_grid))

    q_np = rng.uniform(250.0, 305.0, size=(ntime, nlev, nlat, nlon))
    dp_np = rng.uniform(5000.0, 25000.0, size=(ntime, nlev, nlat, nlon))
    lats = np.asarray(src_grid.latitudes, dtype=np.float64)
    lons = np.asarray(src_grid.longitudes, dtype=np.float64)

    dp_da_trans = xr.DataArray(
        np.transpose(dp_np, (0, 1, 3, 2)).copy(),
        dims=("time", "level", "longitude", "latitude"),
        coords={
            "time": [0, 1],
            "level": [0, 1, 2],
            "longitude": lons,
            "latitude": lats,
        },
    )

    ref = fp.mass_weighted_conservative_interpolate(
        q_np, source_grid=src_grid, target_grid=tgt_grid, dp=dp_np
    )
    got_eager = fp.mass_weighted_conservative_interpolate(
        q_np, source_grid=src_grid, target_grid=tgt_grid, dp=dp_da_trans
    )
    got_dask = fp.mass_weighted_conservative_interpolate(
        da.from_array(q_np, chunks=(1, nlev, nlat, nlon)),
        source_grid=src_grid,
        target_grid=tgt_grid,
        dp=dp_da_trans,
    ).compute()

    np.testing.assert_allclose(got_eager, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_dask, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_dask, got_eager, rtol=0.0, atol=0.0)


def test_mass_weighted_conservative_raw_dask_rejects_lazy_sp_dp_mask_without_compute() -> (
    None
):
    """Raw Dask mass_weighted_conservative_interpolate rejects Dask sp/dp/mask without computing."""
    dask = pytest.importorskip("dask")
    src_grid = _square_ll_grid(4)
    tgt_grid = _square_ll_grid(3)
    ak = np.array([0.0, 20000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.4, 1.0], dtype=np.float64)
    q_d = da.from_array(
        np.ones((2, 2, 4, 4), dtype=np.float64) * 280.0, chunks=(1, 2, 4, 4)
    )

    calls = {"n": 0}

    def _boom_sp() -> np.ndarray:
        calls["n"] += 1
        return np.full((4, 4), 100000.0, dtype=np.float64)

    def _boom_dp() -> np.ndarray:
        calls["n"] += 1
        return np.full((4, 4), 50000.0, dtype=np.float64)

    def _boom_mask() -> np.ndarray:
        calls["n"] += 1
        return np.ones((4, 4), dtype=bool)

    sp_lazy = da.from_delayed(dask.delayed(_boom_sp)(), shape=(4, 4), dtype=np.float64)
    sp_da_lazy = xr.DataArray(sp_lazy, dims=("latitude", "longitude"))
    dp_lazy = da.from_delayed(dask.delayed(_boom_dp)(), shape=(4, 4), dtype=np.float64)
    dp_da_lazy = xr.DataArray(dp_lazy, dims=("latitude", "longitude"))
    mask_lazy = da.from_delayed(dask.delayed(_boom_mask)(), shape=(4, 4), dtype=bool)
    mask_da_lazy = xr.DataArray(mask_lazy, dims=("latitude", "longitude"))

    for bad_sp in (sp_lazy, sp_da_lazy):
        with pytest.raises(ValueError, match="Dask-backed surface_pressure"):
            fp.mass_weighted_conservative_interpolate(
                q_d,
                source_grid=src_grid,
                target_grid=tgt_grid,
                surface_pressure=bad_sp,
                hybrid_coefficients=(ak, bk),
                level_axis=1,
            )

    for bad_dp in (dp_lazy, dp_da_lazy):
        with pytest.raises(ValueError, match="Dask-backed dp"):
            fp.mass_weighted_conservative_interpolate(
                q_d,
                source_grid=src_grid,
                target_grid=tgt_grid,
                dp=bad_dp,
            )

    for bad_mask in (mask_lazy, mask_da_lazy):
        with pytest.raises(ValueError, match="Dask-backed src_mask"):
            fp.mass_weighted_conservative_interpolate(
                q_d,
                source_grid=src_grid,
                target_grid=tgt_grid,
                dp=np.full((4, 4), 50000.0, dtype=np.float64),
                src_mask=bad_mask,
            )

    assert calls["n"] == 0


def _f16_canonical_coords() -> tuple[np.ndarray, np.ndarray]:
    grid = parse_grid("F16")
    assert isinstance(grid, GaussianGrid)
    lats = np.asarray(_gaussian_latitudes_ecmwf_ro(grid.nlat), dtype=np.float64)
    lons = np.arange(grid.work_nlon, dtype=np.float64) * (360.0 / grid.work_nlon)
    return lats, lons


def _reorient_regular_da(obj: xr.DataArray, variant: str) -> xr.DataArray:
    out = obj
    if "asc_lat" in variant:
        out = out.isel(latitude=slice(None, None, -1))
    if "lon_180" in variant:
        nlon = out.sizes["longitude"]
        half = nlon // 2
        out = out.roll(longitude=half, roll_coords=True)
        lons = np.asarray(out.coords["longitude"].values, dtype=np.float64)
        lons = np.where(lons >= 180.0, lons - 360.0, lons)
        out = out.assign_coords(longitude=lons)
    return out


def _align_to_canonical(obj: xr.DataArray, variant: str) -> xr.DataArray:
    out = obj
    if "lon_180" in variant:
        nlon = out.sizes["longitude"]
        half = nlon // 2
        out = out.roll(longitude=-half, roll_coords=True)
        lons = np.asarray(out.coords["longitude"].values, dtype=np.float64)
        lons = np.mod(lons, 360.0)
        out = out.assign_coords(longitude=lons)
    if "asc_lat" in variant:
        out = out.isel(latitude=slice(None, None, -1))
    return out


def _smooth_f16_scalar_and_wind() -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    lats, lons = _f16_canonical_coords()
    lat2, lon2 = np.meshgrid(np.deg2rad(lats), np.deg2rad(lons), indexing="ij")
    scalar = (
        280.0
        + 15.0 * np.sin(lat2)
        + 8.0 * np.cos(lat2) * np.cos(lon2)
        + 4.0 * np.sin(2.0 * lat2) * np.sin(lon2)
    )
    u = 12.0 * np.cos(lat2) + 5.0 * np.cos(lat2) * np.sin(lon2)
    v = 6.0 * np.sin(2.0 * lat2) * np.cos(lon2) - 4.0 * np.cos(lat2) * np.sin(lat2)
    coords = {"latitude": lats, "longitude": lons}
    s_da = xr.DataArray(scalar, dims=("latitude", "longitude"), coords=coords, name="t")
    u_da = xr.DataArray(u, dims=("latitude", "longitude"), coords=coords, name="u")
    v_da = xr.DataArray(v, dims=("latitude", "longitude"), coords=coords, name="v")
    return s_da, u_da, v_da


def test_regular_grid_orient_zero_copy_fast_path_and_roundtrip() -> None:
    """RegularGridOrient is zero-copy for canonical inputs and exactly invertible otherwise."""
    from fullpos._grid_utils import RegularGridOrient

    ident = RegularGridOrient()
    assert ident.is_identity
    arr = np.arange(32, dtype=np.float64).reshape(4, 8)
    assert ident.to_canonical(arr) is arr
    assert ident.from_canonical(arr) is arr

    rng = np.random.default_rng(11)
    base = rng.normal(size=(2, 4, 8))
    base_seam = np.concatenate([base, base[..., :, :1]], axis=-1)
    for orient, sample in [
        (RegularGridOrient(flip_lat=True), base),
        (RegularGridOrient(flip_lon=True), base),
        (RegularGridOrient(lon_shift=3), base),
        (RegularGridOrient(flip_lat=True, flip_lon=True, lon_shift=5), base),
        (
            RegularGridOrient(flip_lat=True, drop_seam=True, lon_shift=4),
            base_seam,
        ),
    ]:
        canon = orient.to_canonical(sample)
        restored = orient.from_canonical(canon)
        np.testing.assert_array_equal(restored, sample)


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_spectral_filter_regular_gaussian_orientation_and_dask_laziness(
    variant: str,
) -> None:
    """spectral_filter, level_specific, cesaro, and bandpass preserve input orientation & Dask laziness."""
    dask = pytest.importorskip("dask")
    s_canon, _, _ = _smooth_f16_scalar_and_wind()
    s_var = _reorient_regular_da(s_canon, variant)

    ref = fp.spectral_filter(s_canon, grid="F16", ntrunc=12)
    got = fp.spectral_filter(s_var, grid="F16", ntrunc=12)
    np.testing.assert_allclose(
        got.coords["latitude"].values, s_var.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got.coords["longitude"].values, s_var.coords["longitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got, variant).values, ref.values, rtol=1e-11, atol=1e-11
    )

    ref_ces = fp.cesaro_summation_filter(s_canon, grid="F16", ntrunc=12)
    got_ces = fp.cesaro_summation_filter(s_var, grid="F16", ntrunc=12)
    np.testing.assert_allclose(
        _align_to_canonical(got_ces, variant).values,
        ref_ces.values,
        rtol=1e-11,
        atol=1e-11,
    )

    ref_bp = fp.bandpass_spectral_filter(
        s_canon, grid="F16", ntrunc=12, min_n=1, max_n=8
    )
    got_bp = fp.bandpass_spectral_filter(s_var, grid="F16", ntrunc=12, min_n=1, max_n=8)
    np.testing.assert_allclose(
        _align_to_canonical(got_bp, variant).values,
        ref_bp.values,
        rtol=1e-11,
        atol=1e-11,
    )

    # Multi-level level_specific_spectral_filter + Dask laziness check
    s3_canon = xr.concat([s_canon, 0.8 * s_canon + 5.0], dim="level").assign_coords(
        level=[0, 1]
    )
    s3_var = _reorient_regular_da(s3_canon, variant)
    ref_lvl = fp.level_specific_spectral_filter(
        s3_canon, grid="F16", ntrunc=12, cutoffs=[8, 10], level_axis="level"
    )
    got_lvl = fp.level_specific_spectral_filter(
        s3_var, grid="F16", ntrunc=12, cutoffs=[8, 10], level_axis="level"
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_lvl, variant).values,
        ref_lvl.values,
        rtol=1e-11,
        atol=1e-11,
    )

    calls = {"n": 0}

    def _load_slice(idx: int) -> np.ndarray:
        calls["n"] += 1
        return np.asarray(s3_var.isel(level=idx).values, dtype=np.float64)

    d_blocks = [
        da.from_delayed(
            dask.delayed(_load_slice)(i), shape=s_var.shape, dtype=np.float64
        )[None, :, :]
        for i in range(2)
    ]
    s3_dask = xr.DataArray(
        da.concatenate(d_blocks, axis=0),
        dims=s3_var.dims,
        coords=s3_var.coords,
    )
    lazy_out = fp.spectral_filter(s3_dask, grid="F16", ntrunc=12)
    assert hasattr(lazy_out.data, "chunks")
    assert calls["n"] == 0
    comp = lazy_out.compute()
    assert calls["n"] == 2
    ref3 = fp.spectral_filter(s3_canon, grid="F16", ntrunc=12)
    np.testing.assert_allclose(
        _align_to_canonical(comp, variant).values, ref3.values, rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_diagnose_potential_vorticity_regular_orientation_and_coriolis(
    variant: str,
) -> None:
    """diagnose_potential_vorticity preserves positive NH PV sign and input coordinate order."""
    lats, lons = _f16_canonical_coords()
    lat2, lon2 = np.meshgrid(np.deg2rad(lats), np.deg2rad(lons), indexing="ij")
    nlev = 4
    ak = np.array([0.0, 10000.0, 15000.0, 5000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.1, 0.4, 0.75, 1.0], dtype=np.float64)
    levs = np.arange(1, nlev + 1, dtype=np.int64)

    t_prof = np.array([220.0, 245.0, 268.0, 288.0], dtype=np.float64)[:, None, None]
    t_vals = t_prof + 5.0 * np.cos(lat2)[None, :, :] + 1.5 * np.sin(lon2)[None, :, :]
    u_vals = (
        np.array([20.0, 15.0, 8.0, 2.0], dtype=np.float64)[:, None, None]
        * np.cos(lat2)[None, :, :]
    )
    v_vals = (
        np.array([2.0, 1.5, 1.0, 0.5], dtype=np.float64)[:, None, None]
        * np.sin(2.0 * lat2)[None, :, :]
        * np.cos(lon2)[None, :, :]
    )
    q_vals = np.full((nlev, lats.size, lons.size), 1.0e-3, dtype=np.float64)
    sp_vals = 101325.0 + 500.0 * np.cos(lat2) * np.cos(lon2)

    coords_3d = {"hybrid": levs, "latitude": lats, "longitude": lons}
    coords_2d = {"latitude": lats, "longitude": lons}
    u_c = xr.DataArray(
        u_vals, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    v_c = xr.DataArray(
        v_vals, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    t_c = xr.DataArray(
        t_vals, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    q_c = xr.DataArray(
        q_vals, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    sp_c = xr.DataArray(sp_vals, dims=("latitude", "longitude"), coords=coords_2d)

    ref = fp.diagnose_potential_vorticity(
        u=u_c,
        v=v_c,
        temperature=t_c,
        surface_pressure=sp_c,
        hybrid_coefficients=(ak, bk),
        specific_humidity=q_c,
        source_grid="F16",
    )

    u_v = _reorient_regular_da(u_c, variant)
    v_v = _reorient_regular_da(v_c, variant)
    t_v = _reorient_regular_da(t_c, variant)
    q_v = _reorient_regular_da(q_c, variant)
    sp_v = _reorient_regular_da(sp_c, variant)

    got = fp.diagnose_potential_vorticity(
        u=u_v,
        v=v_v,
        temperature=t_v,
        surface_pressure=sp_v,
        hybrid_coefficients=(ak, bk),
        specific_humidity=q_v,
        source_grid="F16",
    )

    np.testing.assert_allclose(
        got.potential_vorticity.coords["latitude"].values,
        u_v.coords["latitude"].values,
    )
    np.testing.assert_allclose(
        got.potential_vorticity.coords["longitude"].values,
        u_v.coords["longitude"].values,
    )
    got_pv_aligned = _align_to_canonical(got.potential_vorticity, variant)
    np.testing.assert_allclose(
        got_pv_aligned.values,
        ref.potential_vorticity.values,
        rtol=1e-11,
        atol=1e-14,
    )
    # Verify physical NH positive / SH negative sign
    nh_mean = float(
        got.potential_vorticity.where(got.potential_vorticity.latitude > 20.0).mean()
    )
    sh_mean = float(
        got.potential_vorticity.where(got.potential_vorticity.latitude < -20.0).mean()
    )
    assert nh_mean > 0.0
    assert sh_mean < 0.0

    # Mismatched u/v and mismatched surface_pressure must raise ValueError
    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.diagnose_potential_vorticity(
            u=u_v,
            v=v_c,
            temperature=t_v,
            surface_pressure=sp_v,
            hybrid_coefficients=(ak, bk),
            specific_humidity=q_v,
            source_grid="F16",
        )
    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.diagnose_potential_vorticity(
            u=u_v,
            v=v_v,
            temperature=t_v,
            surface_pressure=sp_c,
            hybrid_coefficients=(ak, bk),
            specific_humidity=q_v,
            source_grid="F16",
        )


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_vertical_velocity_regular_orientation_and_mismatch(variant: str) -> None:
    """vertical_velocity from (u, v) matches canonical reference and rejects mismatched inputs."""
    _, u2, v2 = _smooth_f16_scalar_and_wind()
    plevs = np.array([20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    scale = xr.DataArray(
        np.array([1.2, 0.8, -0.5, -1.0], dtype=np.float64),
        dims=("pressure",),
        coords={"pressure": plevs},
    )
    u_c = u2 * scale
    v_c = v2 * scale
    u_v = _reorient_regular_da(u_c, variant)
    v_v = _reorient_regular_da(v_c, variant)

    ref = fp.vertical_velocity(u=u_c, v=v_c, grid="F16", pressure=plevs)
    got = fp.vertical_velocity(u=u_v, v=v_v, grid="F16", pressure=plevs)

    np.testing.assert_allclose(
        got.coords["latitude"].values, u_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got.coords["longitude"].values, u_v.coords["longitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got, variant).values, ref.values, rtol=1e-11, atol=1e-12
    )

    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.vertical_velocity(u=u_v, v=v_c, grid="F16", pressure=plevs)


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_nabla_operators_regular_orientation_dask_laziness_and_mismatch(
    variant: str,
) -> None:
    """nabla_divergence, nabla_gradient, nabla_curl, nabla_laplacian handle noncanonical coords & Dask lazily."""
    dask = pytest.importorskip("dask")
    s_c, u_c, v_c = _smooth_f16_scalar_and_wind()
    s_v = _reorient_regular_da(s_c, variant)
    u_v = _reorient_regular_da(u_c, variant)
    v_v = _reorient_regular_da(v_c, variant)

    ref_div = fp.nabla_divergence(u_c, v_c, grid="F16")
    got_div = fp.nabla_divergence(u_v, v_v, grid="F16")
    np.testing.assert_allclose(
        got_div.coords["latitude"].values, u_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got_div.coords["longitude"].values, u_v.coords["longitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_div, variant).values,
        ref_div.values,
        rtol=1e-11,
        atol=1e-12,
    )

    ref_gx, ref_gy = fp.nabla_gradient(s_c, grid="F16")
    got_gx, got_gy = fp.nabla_gradient(s_v, grid="F16")
    np.testing.assert_allclose(
        _align_to_canonical(got_gx, variant).values,
        ref_gx.values,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_gy, variant).values,
        ref_gy.values,
        rtol=1e-11,
        atol=1e-12,
    )

    ref_curl = fp.nabla_curl(u_c, v_c, grid="F16")
    got_curl = fp.nabla_curl(u_v, v_v, grid="F16")
    np.testing.assert_allclose(
        _align_to_canonical(got_curl, variant).values,
        ref_curl.values,
        rtol=1e-11,
        atol=1e-12,
    )

    ref_lap = fp.nabla_laplacian(s_c, grid="F16")
    got_lap = fp.nabla_laplacian(s_v, grid="F16")
    np.testing.assert_allclose(
        _align_to_canonical(got_lap, variant).values,
        ref_lap.values,
        rtol=1e-11,
        atol=1e-12,
    )

    # Dask laziness check
    calls = {"n": 0}

    def _load(arr: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return arr

    u_d = xr.DataArray(
        da.from_delayed(
            dask.delayed(_load)(u_v.values), shape=u_v.shape, dtype=np.float64
        ),
        dims=u_v.dims,
        coords=u_v.coords,
    )
    v_d = xr.DataArray(
        da.from_delayed(
            dask.delayed(_load)(v_v.values), shape=v_v.shape, dtype=np.float64
        ),
        dims=v_v.dims,
        coords=v_v.coords,
    )
    lazy_div = fp.nabla_divergence(u_d, v_d, grid="F16")
    assert hasattr(lazy_div.data, "chunks")
    assert calls["n"] == 0
    comp_div = lazy_div.compute()
    assert calls["n"] == 2
    np.testing.assert_allclose(
        _align_to_canonical(comp_div, variant).values,
        ref_div.values,
        rtol=1e-11,
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.nabla_divergence(u_v, v_c, grid="F16")


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_mass_correction_regular_orientation_dask_and_mismatch(variant: str) -> None:
    """spectral_flux_divergence, solve_spherical_poisson, and diagnose_gpmasscor handle noncanonical coords."""
    s_c, u_c, v_c = _smooth_f16_scalar_and_wind()
    s_v = _reorient_regular_da(s_c, variant)
    u_v = _reorient_regular_da(u_c, variant)
    v_v = _reorient_regular_da(v_c, variant)

    ref_fdiv = fp.spectral_flux_divergence(u_c, v_c, grid="F16")
    got_fdiv = fp.spectral_flux_divergence(u_v, v_v, grid="F16")
    np.testing.assert_allclose(
        got_fdiv.coords["latitude"].values, u_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got_fdiv.coords["longitude"].values, u_v.coords["longitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_fdiv, variant).values,
        ref_fdiv.values,
        rtol=1e-11,
        atol=1e-12,
    )

    # Dask-backed spectral_flux_divergence remains lazy
    u_d = u_v.expand_dims(time=[0, 1]).chunk({"time": 1})
    v_d = v_v.expand_dims(time=[0, 1]).chunk({"time": 1})
    lazy_fdiv = fp.spectral_flux_divergence(u_d, v_d, grid="F16")
    assert hasattr(lazy_fdiv.data, "chunks")
    comp_fdiv = lazy_fdiv.compute()
    np.testing.assert_allclose(
        _align_to_canonical(comp_fdiv.isel(time=0), variant).values,
        ref_fdiv.values,
        rtol=1e-11,
        atol=1e-12,
    )

    # solve_spherical_poisson
    ref_poi = fp.solve_spherical_poisson(s_c - float(s_c.mean()), grid="F16")
    got_poi = fp.solve_spherical_poisson(s_v - float(s_v.mean()), grid="F16")
    np.testing.assert_allclose(
        _align_to_canonical(got_poi["grad_chi_u"], variant).values,
        ref_poi["grad_chi_u"].values,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_poi["grad_chi_v"], variant).values,
        ref_poi["grad_chi_v"].values,
        rtol=1e-11,
        atol=1e-12,
    )

    # diagnose_gpmasscor
    lnsp_c = np.log(101325.0 + 100.0 * (s_c - 280.0)).rename("lnsp")
    lnsp_v = _reorient_regular_da(lnsp_c, variant)
    ref_mc = fp.diagnose_gpmasscor(lnsp_c, grid="F16", mass_target=101300.0)
    got_mc = fp.diagnose_gpmasscor(lnsp_v, grid="F16", mass_target=101300.0)
    np.testing.assert_allclose(
        _align_to_canonical(got_mc["ps_corrected"], variant).values,
        ref_mc["ps_corrected"].values,
        rtol=1e-11,
        atol=1e-10,
    )

    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.spectral_flux_divergence(u_v, v_c, grid="F16")


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_schmidt_transforms_regular_orientation_dask_laziness_and_mismatch(
    variant: str,
) -> None:
    """schmidt_spectral_regrid, vector regrid, fit, and rotate_winds handle noncanonical coords & Dask lazily."""
    dask = pytest.importorskip("dask")
    s_c, u_c, v_c = _smooth_f16_scalar_and_wind()
    s_v = _reorient_regular_da(s_c, variant)
    u_v = _reorient_regular_da(u_c, variant)
    v_v = _reorient_regular_da(v_c, variant)

    # Scalar regrid (target-grid / stretched keeps canonical target coordinates)
    ref_regrid = fp.schmidt_spectral_regrid(
        s_c, source_grid="F16", target_grid="F16", tgt_rstret=1.5
    )
    got_regrid = fp.schmidt_spectral_regrid(
        s_v, source_grid="F16", target_grid="F16", tgt_rstret=1.5
    )
    np.testing.assert_allclose(
        got_regrid.values, ref_regrid.values, rtol=1e-11, atol=1e-11
    )
    assert (
        got_regrid.coords["latitude"].values[0]
        > got_regrid.coords["latitude"].values[-1]
    )

    # Vector regrid
    ref_u, ref_v = fp.schmidt_spectral_regrid_vector(
        u_c, v_c, source_grid="F16", target_grid="F16", tgt_rstret=1.5
    )
    got_u, got_v = fp.schmidt_spectral_regrid_vector(
        u_v, v_v, source_grid="F16", target_grid="F16", tgt_rstret=1.5
    )
    np.testing.assert_allclose(got_u.values, ref_u.values, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(got_v.values, ref_v.values, rtol=1e-11, atol=1e-11)

    # Spectral fit
    ref_fit = fp.schmidt_spectral_fit(s_c, grid="F16")
    got_fit = fp.schmidt_spectral_fit(s_v, grid="F16")
    np.testing.assert_allclose(got_fit.values, ref_fit.values, rtol=1e-11, atol=1e-11)

    # Same-grid schmidt_rotate_winds preserves input orientation
    ref_ru, ref_rv = fp.schmidt_rotate_winds(
        u_c, v_c, grid="F16", rstret=1.5, lon_p=20.0, lat_p=45.0
    )
    got_ru, got_rv = fp.schmidt_rotate_winds(
        u_v, v_v, grid="F16", rstret=1.5, lon_p=20.0, lat_p=45.0
    )
    np.testing.assert_allclose(
        got_ru.coords["latitude"].values, u_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_ru, variant).values,
        ref_ru.values,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_rv, variant).values,
        ref_rv.values,
        rtol=1e-11,
        atol=1e-11,
    )

    # Dask laziness check on schmidt_spectral_regrid
    calls = {"n": 0}

    def _load(arr: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return arr

    s_d = xr.DataArray(
        da.from_delayed(
            dask.delayed(_load)(s_v.values), shape=s_v.shape, dtype=np.float64
        ),
        dims=s_v.dims,
        coords=s_v.coords,
    )
    lazy_regrid = fp.schmidt_spectral_regrid(
        s_d, source_grid="F16", target_grid="F16", tgt_rstret=1.5
    )
    assert hasattr(lazy_regrid.data, "chunks")
    assert calls["n"] == 0
    comp_regrid = lazy_regrid.compute()
    assert calls["n"] == 1
    np.testing.assert_allclose(
        comp_regrid.values, ref_regrid.values, rtol=1e-11, atol=1e-11
    )

    # Mismatched u/v must raise ValueError
    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.schmidt_spectral_regrid_vector(
            u_v, v_c, source_grid="F16", target_grid="F16", tgt_rstret=1.5
        )
    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.schmidt_rotate_winds(
            u_v, v_c, grid="F16", rstret=1.5, lon_p=20.0, lat_p=45.0
        )


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_schmidt_same_grid_unstretched_preserves_input_orientation(
    variant: str,
) -> None:
    """Unstretched, untilted same-grid schmidt_spectral_regrid and vector regrid restore input orientation."""
    dask = pytest.importorskip("dask")
    s_c, u_c, v_c = _smooth_f16_scalar_and_wind()
    s_v = _reorient_regular_da(s_c, variant)
    u_v = _reorient_regular_da(u_c, variant)
    v_v = _reorient_regular_da(v_c, variant)

    # Eager scalar same-grid regrid preserves input coords and orientation
    ref_s = fp.schmidt_spectral_regrid(s_c, source_grid="F16", target_grid="F16")
    got_s = fp.schmidt_spectral_regrid(s_v, source_grid="F16", target_grid="F16")
    np.testing.assert_allclose(
        got_s.coords["latitude"].values, s_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got_s.coords["longitude"].values, s_v.coords["longitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_s, variant).values, ref_s.values, rtol=1e-11, atol=1e-11
    )

    # Eager vector same-grid regrid preserves input coords and orientation
    ref_u, ref_v = fp.schmidt_spectral_regrid_vector(
        u_c, v_c, source_grid="F16", target_grid="F16"
    )
    got_u, got_v = fp.schmidt_spectral_regrid_vector(
        u_v, v_v, source_grid="F16", target_grid="F16"
    )
    np.testing.assert_allclose(
        got_u.coords["latitude"].values, u_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got_u.coords["longitude"].values, u_v.coords["longitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_u, variant).values, ref_u.values, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        _align_to_canonical(got_v, variant).values, ref_v.values, rtol=1e-11, atol=1e-11
    )

    # Lazy Dask same-grid scalar regrid preserves input orientation without eager compute
    calls = {"n": 0}

    def _load(arr: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return arr

    s_d = xr.DataArray(
        da.from_delayed(
            dask.delayed(_load)(s_v.values), shape=s_v.shape, dtype=np.float64
        ),
        dims=s_v.dims,
        coords=s_v.coords,
    )
    lazy_s = fp.schmidt_spectral_regrid(s_d, source_grid="F16", target_grid="F16")
    assert hasattr(lazy_s.data, "chunks")
    assert calls["n"] == 0
    comp_s = lazy_s.compute()
    assert calls["n"] == 1
    np.testing.assert_allclose(
        comp_s.coords["latitude"].values, s_v.coords["latitude"].values
    )
    np.testing.assert_allclose(
        _align_to_canonical(comp_s, variant).values,
        ref_s.values,
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize("variant", ["asc_lat", "lon_180", "asc_lat_lon_180"])
def test_streaming_vertical_velocity_accumulator_regular_orientation(
    variant: str,
) -> None:
    """StreamingVerticalVelocityAccumulator normalizes regular-grid DataArray chunks and rejects mismatches."""
    _, u2d, v2d = _smooth_f16_scalar_and_wind()
    plevs = np.array([20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    scale = xr.DataArray(
        np.array([0.8, 1.0, 1.15, 0.9], dtype=np.float64),
        dims=("level",),
        coords={"level": plevs},
    )
    u3d_c = (scale * u2d).transpose("level", "latitude", "longitude")
    v3d_c = (scale * v2d).transpose("level", "latitude", "longitude")
    u3d_v = _reorient_regular_da(u3d_c, variant)
    v3d_v = _reorient_regular_da(v3d_c, variant)

    acc_c = fp.StreamingVerticalVelocityAccumulator(
        u3d_c.shape, axis=0, pressure=plevs, grid="F16", output="omega"
    )
    ref_omega = acc_c.update(u_chunk=u3d_c, v_chunk=v3d_c)

    acc_v = fp.StreamingVerticalVelocityAccumulator(
        u3d_v.shape, axis=0, pressure=plevs, grid="F16", output="omega"
    )
    got_omega = acc_v.update(u_chunk=u3d_v, v_chunk=v3d_v)

    got_da = xr.DataArray(got_omega, dims=u3d_v.dims, coords=u3d_v.coords)
    np.testing.assert_allclose(
        _align_to_canonical(got_da, variant).values,
        ref_omega,
        rtol=1e-10,
        atol=1e-10,
    )

    acc_bad = fp.StreamingVerticalVelocityAccumulator(
        u3d_v.shape, axis=0, pressure=plevs, grid="F16", output="omega"
    )
    with pytest.raises(ValueError, match="coordinate|orientation"):
        acc_bad.update(u_chunk=u3d_v, v_chunk=v3d_c)

    # Hybrid mode: surface_pressure gradient must honor orientation for both
    # div_chunk=None and div_chunk!=None, plus raw NumPy u_chunk with DataArray v_chunk.
    ak = np.array([0.0, 10000.0, 20000.0, 5000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.1, 0.35, 0.7, 1.0], dtype=np.float64)
    lats_c = u2d.coords["latitude"].values
    lons_c = u2d.coords["longitude"].values
    ps_c = xr.DataArray(
        98000.0
        + 3500.0 * np.sin(np.deg2rad(lats_c))[:, None]
        + 1800.0
        * np.cos(np.deg2rad(lats_c))[:, None]
        * np.sin(np.deg2rad(lons_c))[None, :],
        dims=("latitude", "longitude"),
        coords={"latitude": lats_c, "longitude": lons_c},
    )
    ps_v = _reorient_regular_da(ps_c, variant)
    acc_hc = fp.StreamingVerticalVelocityAccumulator(
        u3d_c.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_c,
        grid="F16",
        output="omega",
    )
    ref_h = acc_hc.update(u_chunk=u3d_c, v_chunk=v3d_c)

    acc_hv = fp.StreamingVerticalVelocityAccumulator(
        u3d_v.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_v,
        grid="F16",
        output="omega",
    )
    got_h = acc_hv.update(u_chunk=u3d_v, v_chunk=v3d_v)
    got_h_da = xr.DataArray(got_h, dims=u3d_v.dims, coords=u3d_v.coords)
    np.testing.assert_allclose(
        _align_to_canonical(got_h_da, variant).values,
        ref_h,
        rtol=1e-10,
        atol=1e-10,
    )

    # Precomputed div_chunk with hybrid (u_chunk, v_chunk) and raw NumPy u_chunk + DataArray v_chunk
    div_c = fp.nabla_divergence(u3d_c.values, v3d_c.values, grid="F16", axis=(1, 2))
    div_v_da = _reorient_regular_da(
        xr.DataArray(div_c, dims=u3d_c.dims, coords=u3d_c.coords), variant
    )
    acc_hd_ref = fp.StreamingVerticalVelocityAccumulator(
        u3d_c.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_c,
        grid="F16",
        output="omega",
    )
    ref_hd = acc_hd_ref.update(div_chunk=div_c, u_chunk=u3d_c, v_chunk=v3d_c)
    acc_hd = fp.StreamingVerticalVelocityAccumulator(
        u3d_v.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_v,
        grid="F16",
        output="omega",
    )
    got_hd = acc_hd.update(
        div_chunk=div_v_da.values, u_chunk=u3d_v.values, v_chunk=v3d_v
    )
    got_hd_da = xr.DataArray(got_hd, dims=u3d_v.dims, coords=u3d_v.coords)
    np.testing.assert_allclose(
        _align_to_canonical(got_hd_da, variant).values,
        ref_hd,
        rtol=1e-10,
        atol=1e-10,
    )

    # Mismatched surface_pressure vs u/v orientation must raise
    acc_hm = fp.StreamingVerticalVelocityAccumulator(
        u3d_v.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_c,
        grid="F16",
        output="omega",
    )
    with pytest.raises(ValueError, match="surface_pressure.*orientation"):
        acc_hm.update(u_chunk=u3d_v, v_chunk=v3d_v)

    # Scalar surface_pressure with non-canonical u/v must return zero gradient
    # instead of calling _find_horiz_axes on a 0-D array.
    acc_hs_ref = fp.StreamingVerticalVelocityAccumulator(
        u3d_c.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=101325.0,
        grid="F16",
        output="omega",
    )
    ref_hs = acc_hs_ref.update(u_chunk=u3d_c, v_chunk=v3d_c)
    acc_hs = fp.StreamingVerticalVelocityAccumulator(
        u3d_v.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=101325.0,
        grid="F16",
        output="omega",
    )
    got_hs = acc_hs.update(u_chunk=u3d_v, v_chunk=v3d_v)
    got_hs_da = xr.DataArray(got_hs, dims=u3d_v.dims, coords=u3d_v.coords)
    np.testing.assert_allclose(
        _align_to_canonical(got_hs_da, variant).values,
        ref_hs,
        rtol=1e-10,
        atol=1e-10,
    )


def _asymmetric_scalar_field(lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Asymmetric field sensitive to both hemisphere flips and longitude shifts."""
    lat_r = np.deg2rad(lats_deg)[:, None]
    lon_r = np.deg2rad(lons_deg)[None, :]
    return (
        280.0
        + 25.0 * np.sin(lat_r)
        + 12.0 * np.cos(lat_r) * np.cos(lon_r)
        + 7.0 * np.cos(lat_r) * np.sin(lon_r)
    )


def _asymmetric_vector_fields(
    lats_deg: np.ndarray, lons_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lat_r = np.deg2rad(lats_deg)[:, None]
    lon_r = np.deg2rad(lons_deg)[None, :]
    u = 15.0 * np.sin(lat_r) + 8.0 * np.cos(lat_r) * np.cos(lon_r)
    v = -10.0 * np.sin(lat_r) + 6.0 * np.cos(lat_r) * np.sin(lon_r)
    return u, v


def _make_canonical_gaussian_axes(name: str) -> tuple[np.ndarray, np.ndarray]:
    grid = parse_grid(name)
    return gaussian_latitudes(grid.nlat), regular_longitudes(grid.work_nlon)


def _make_oriented_da(
    values_canon: np.ndarray,
    lats_canon: np.ndarray,
    lons_canon: np.ndarray,
    *,
    ascending_lat: bool = False,
    lon_neg180: bool = False,
    leading_dims: tuple[str, ...] = (),
    name: str = "field",
    chunks: dict[str, int] | None = None,
) -> xr.DataArray:
    arr = np.asarray(values_canon, dtype=np.float64)
    lats = lats_canon.copy()
    lons = lons_canon.copy()

    if ascending_lat:
        arr = arr[..., ::-1, :].copy()
        lats = lats[::-1].copy()

    if lon_neg180:
        nlon = lons.size
        shift = nlon // 2
        arr = np.roll(arr, shift, axis=-1)
        lons = np.roll(lons, shift)
        lons = np.where(lons >= 180.0, lons - 360.0, lons)

    dims = (*leading_dims, "latitude", "longitude")
    coords: dict[str, np.ndarray] = {"latitude": lats, "longitude": lons}
    for i, d in enumerate(leading_dims):
        coords[d] = np.arange(arr.shape[i])

    out = xr.DataArray(arr, dims=dims, coords=coords, name=name)
    if chunks is not None:
        out = out.chunk(chunks)
    return out


def _wrap_lazy_spy(
    data_arr: xr.DataArray,
    chunks: dict[str, int],
) -> tuple[xr.DataArray, list[int]]:
    """Wrap DataArray in a Dask graph that records block evaluations."""
    calls: list[int] = []
    d_src = data_arr.chunk(chunks).data

    def _spy(blk: np.ndarray) -> np.ndarray:
        calls.append(1)
        return blk

    d_spied = da.map_blocks(
        _spy, d_src, dtype=d_src.dtype, meta=np.empty((), dtype=d_src.dtype)
    )
    return xr.DataArray(
        d_spied, dims=data_arr.dims, coords=data_arr.coords, name=data_arr.name
    ), calls


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("method", ["linear", "bilinear"])
def test_regridder_gaussian_orientation_eager_and_dask(
    ascending_lat: bool, lon_neg180: bool, method: str
) -> None:
    lats, lons = _make_canonical_gaussian_axes("F16")
    base = _asymmetric_scalar_field(lats, lons)
    field_3d = np.stack([base, base * 1.05 + 3.0], axis=0)

    da_canon = _make_oriented_da(field_3d, lats, lons, leading_dims=("time",))
    da_noncanon = _make_oriented_da(
        field_3d,
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        leading_dims=("time",),
    )

    rg = fp.Regridder("F16", "F8", method=method)
    ref = rg.regrid_data_array(da_canon)
    got_eager = rg.regrid_data_array(da_noncanon)

    np.testing.assert_allclose(got_eager.values, ref.values, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(
        got_eager.coords["latitude"].values, ref.coords["latitude"].values
    )
    np.testing.assert_allclose(
        got_eager.coords["longitude"].values, ref.coords["longitude"].values
    )

    # Chunked eager path via Regridder.apply_chunked(..., chunks=...)
    got_chunked = rg.apply_chunked(da_noncanon, chunks={"time": 1})
    np.testing.assert_allclose(got_chunked.values, ref.values, rtol=1e-11, atol=1e-10)

    # Strictly lazy Dask path
    da_lazy, calls = _wrap_lazy_spy(da_noncanon, chunks={"time": 1})
    got_lazy = rg.regrid_data_array(da_lazy)
    assert hasattr(got_lazy.data, "dask")
    assert len(calls) == 0, "Dask graph evaluated prematurely before compute()"
    got_computed = got_lazy.compute()
    assert len(calls) > 0
    np.testing.assert_allclose(got_computed.values, ref.values, rtol=1e-11, atol=1e-10)


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
def test_regridder_regular_latlon_orientation_and_mask(
    ascending_lat: bool, lon_neg180: bool
) -> None:
    src_grid = regular_latlon_grid(resolution=10.0)
    tgt_grid = regular_latlon_grid(resolution=15.0)
    lats = src_grid.lat_values()
    lons = src_grid.lon_values()
    base = _asymmetric_scalar_field(lats, lons)

    mask_canon = np.ones_like(base, dtype=bool)
    mask_canon[: lats.size // 3, : lons.size // 4] = False

    da_canon = _make_oriented_da(base, lats, lons)
    da_noncanon = _make_oriented_da(
        base, lats, lons, ascending_lat=ascending_lat, lon_neg180=lon_neg180
    )
    mask_noncanon_da = _make_oriented_da(
        mask_canon.astype(np.float64),
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        name="mask",
    ).astype(bool)
    mask_noncanon_np = mask_noncanon_da.values

    rg_unmasked = fp.Regridder(src_grid, tgt_grid, method="bilinear")
    ref_unmasked = rg_unmasked.regrid_data_array(da_canon)
    got_unmasked = rg_unmasked.regrid_data_array(da_noncanon)
    np.testing.assert_allclose(
        got_unmasked.values, ref_unmasked.values, rtol=1e-11, atol=1e-10
    )

    rg_ref_m = fp.Regridder(
        src_grid, tgt_grid, method="bilinear", source_mask=mask_canon
    )
    ref_m = rg_ref_m.regrid_data_array(da_canon)
    rg_pos_m = fp.Regridder(
        src_grid, tgt_grid, method="bilinear", source_mask=mask_noncanon_np
    )
    got_pos_m = rg_pos_m.regrid_data_array(da_noncanon)
    np.testing.assert_allclose(
        got_pos_m.values, ref_m.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )

    rg_lbl_m = fp.Regridder(
        src_grid, tgt_grid, method="bilinear", source_mask=mask_noncanon_da
    )
    got_lbl_m = rg_lbl_m.regrid_data_array(da_noncanon)
    np.testing.assert_allclose(
        got_lbl_m.values, ref_m.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
def test_regridder_apply_vector_orientation_and_mismatch(
    ascending_lat: bool, lon_neg180: bool
) -> None:
    lats, lons = _make_canonical_gaussian_axes("F16")
    u_base, v_base = _asymmetric_vector_fields(lats, lons)
    u_3d = np.stack([u_base, u_base * 0.9], axis=0)
    v_3d = np.stack([v_base, v_base * 1.1], axis=0)

    u_canon = _make_oriented_da(u_3d, lats, lons, leading_dims=("time",), name="u")
    v_canon = _make_oriented_da(v_3d, lats, lons, leading_dims=("time",), name="v")
    u_nc = _make_oriented_da(
        u_3d,
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        leading_dims=("time",),
        name="u",
    )
    v_nc = _make_oriented_da(
        v_3d,
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        leading_dims=("time",),
        name="v",
    )

    rg = fp.Regridder("F16", "F8", method="bilinear")
    u_ref, v_ref = rg.apply_vector(u_canon, v_canon)
    u_got, v_got = rg.apply_vector(u_nc, v_nc)
    np.testing.assert_allclose(u_got.values, u_ref.values, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(v_got.values, v_ref.values, rtol=1e-11, atol=1e-10)

    u_chk, v_chk = rg.apply_vector(u_nc, v_nc, chunks={"time": 1})
    np.testing.assert_allclose(u_chk.values, u_ref.values, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(v_chk.values, v_ref.values, rtol=1e-11, atol=1e-10)

    u_lazy, calls_u = _wrap_lazy_spy(u_nc, chunks={"time": 1})
    v_lazy, calls_v = _wrap_lazy_spy(v_nc, chunks={"time": 1})
    u_out_lazy, v_out_lazy = rg.apply_vector(u_lazy, v_lazy)
    assert hasattr(u_out_lazy.data, "dask") and hasattr(v_out_lazy.data, "dask")
    assert len(calls_u) == 0 and len(calls_v) == 0
    np.testing.assert_allclose(
        u_out_lazy.compute().values, u_ref.values, rtol=1e-11, atol=1e-10
    )
    np.testing.assert_allclose(
        v_out_lazy.compute().values, v_ref.values, rtol=1e-11, atol=1e-10
    )

    with pytest.raises(
        ValueError, match="conflicting regular-grid coordinate orientations"
    ):
        rg.apply_vector(u_canon, v_nc)
    with pytest.raises(
        ValueError, match="conflicting regular-grid coordinate orientations"
    ):
        rg.apply_vector(u_nc, v_canon)


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
def test_conservative_interpolate_orientation_eager_dask_and_mask(
    ascending_lat: bool, lon_neg180: bool
) -> None:
    lats, lons = _make_canonical_gaussian_axes("F16")
    base = _asymmetric_scalar_field(lats, lons)
    field_3d = np.stack([base, base * 0.95 + 1.5], axis=0)
    mask_canon = np.ones_like(base, dtype=bool)
    mask_canon[: lats.size // 4, : lons.size // 4] = False

    da_canon = _make_oriented_da(field_3d, lats, lons, leading_dims=("time",))
    da_nc = _make_oriented_da(
        field_3d,
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        leading_dims=("time",),
    )
    mask_nc_da = _make_oriented_da(
        mask_canon.astype(np.float64),
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        name="mask",
    ).astype(bool)

    ref = fp.conservative_interpolate(da_canon, source_grid="F16", target_grid="F8")
    got = fp.conservative_interpolate(da_nc, source_grid="F16", target_grid="F8")
    np.testing.assert_allclose(got.values, ref.values, rtol=1e-11, atol=1e-10)

    ref_m = fp.conservative_interpolate(
        da_canon, source_grid="F16", target_grid="F8", src_mask=mask_canon
    )
    got_pos_m = fp.conservative_interpolate(
        da_nc, source_grid="F16", target_grid="F8", src_mask=mask_nc_da.values
    )
    got_lbl_m = fp.conservative_interpolate(
        da_nc, source_grid="F16", target_grid="F8", src_mask=mask_nc_da
    )
    np.testing.assert_allclose(
        got_pos_m.values, ref_m.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )
    np.testing.assert_allclose(
        got_lbl_m.values, ref_m.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )

    da_lazy, calls = _wrap_lazy_spy(da_nc, chunks={"time": 1})
    got_lazy = fp.conservative_interpolate(
        da_lazy, source_grid="F16", target_grid="F8", src_mask=mask_nc_da.values
    )
    assert hasattr(got_lazy.data, "dask")
    assert len(calls) == 0
    np.testing.assert_allclose(
        got_lazy.compute().values, ref_m.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
def test_gridbox_statistics_orientation_da_ds_dask_and_mask(
    ascending_lat: bool, lon_neg180: bool
) -> None:
    src_grid = regular_latlon_grid(resolution=10.0)
    tgt_grid = regular_latlon_grid(resolution=30.0)
    lats = src_grid.lat_values()
    lons = src_grid.lon_values()
    base = _asymmetric_scalar_field(lats, lons)
    mask_canon = np.ones_like(base, dtype=bool)
    mask_canon[: lats.size // 3, : lons.size // 4] = False

    da_canon = _make_oriented_da(base, lats, lons, name="t")
    da_nc = _make_oriented_da(
        base, lats, lons, ascending_lat=ascending_lat, lon_neg180=lon_neg180, name="t"
    )
    mask_nc_da = _make_oriented_da(
        mask_canon.astype(np.float64),
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        name="mask",
    ).astype(bool)

    ref = fp.gridbox_statistics(
        da_canon,
        source_grid=src_grid,
        target_grid=tgt_grid,
        stat="mean",
        src_mask=mask_canon,
    )
    got_da = fp.gridbox_statistics(
        da_nc,
        source_grid=src_grid,
        target_grid=tgt_grid,
        stat="mean",
        src_mask=mask_nc_da,
    )
    np.testing.assert_allclose(
        got_da.values, ref.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )

    ds_nc = xr.Dataset({"t": da_nc})
    got_ds = fp.gridbox_statistics(
        ds_nc,
        source_grid=src_grid,
        target_grid=tgt_grid,
        stat="mean",
        src_mask=mask_nc_da.values,
    )
    np.testing.assert_allclose(
        got_ds["t"].values, ref.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )

    da_lazy, calls = _wrap_lazy_spy(da_nc, chunks={"latitude": 9, "longitude": 18})
    got_lazy = fp.gridbox_statistics(
        da_lazy,
        source_grid=src_grid,
        target_grid=tgt_grid,
        stat="mean",
        src_mask=mask_nc_da.values,
    )
    assert hasattr(got_lazy.data, "dask")
    assert len(calls) == 0
    np.testing.assert_allclose(
        got_lazy.compute().values, ref.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
def test_masked_regrid_data_array_orientation_eager_dask_and_mask(
    ascending_lat: bool, lon_neg180: bool
) -> None:
    lats, lons = _make_canonical_gaussian_axes("F16")
    base = _asymmetric_scalar_field(lats, lons)
    field_3d = np.stack([base, base * 1.02 - 2.0], axis=0)
    mask_canon = np.ones_like(base, dtype=bool)
    mask_canon[: lats.size // 3, : lons.size // 3] = False

    da_canon = _make_oriented_da(field_3d, lats, lons, leading_dims=("time",))
    da_nc = _make_oriented_da(
        field_3d,
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        leading_dims=("time",),
    )
    mask_nc_da = _make_oriented_da(
        mask_canon.astype(np.float64),
        lats,
        lons,
        ascending_lat=ascending_lat,
        lon_neg180=lon_neg180,
        name="mask",
    ).astype(bool)

    ref = masked_regrid_data_array(
        da_canon, source_grid="F16", target_grid="F8", source_mask=mask_canon
    )
    got_pos = masked_regrid_data_array(
        da_nc, source_grid="F16", target_grid="F8", source_mask=mask_nc_da.values
    )
    got_lbl = masked_regrid_data_array(
        da_nc, source_grid="F16", target_grid="F8", source_mask=mask_nc_da
    )
    np.testing.assert_allclose(
        got_pos.values, ref.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )
    np.testing.assert_allclose(
        got_lbl.values, ref.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )

    da_lazy, calls = _wrap_lazy_spy(da_nc, chunks={"time": 1})
    got_lazy = masked_regrid_data_array(
        da_lazy, source_grid="F16", target_grid="F8", source_mask=mask_nc_da
    )
    assert hasattr(got_lazy.data, "dask")
    assert len(calls) == 0
    np.testing.assert_allclose(
        got_lazy.compute().values, ref.values, rtol=1e-11, atol=1e-10, equal_nan=True
    )


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180"),
    [(True, False), (False, True), (True, True)],
)
def test_remap_model_levels_3d_orientation(
    ascending_lat: bool, lon_neg180: bool
) -> None:
    lats, lons = _make_canonical_gaussian_axes("F16")
    nlev = 4
    ak = np.array([0.0, 10000.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.1, 0.35, 0.7, 1.0], dtype=np.float64)
    t_base = _asymmetric_scalar_field(lats, lons)
    t_3d = np.stack([t_base - 15.0 * (nlev - 1 - k) for k in range(nlev)], axis=0)
    u_base, v_base = _asymmetric_vector_fields(lats, lons)
    u_3d = np.stack([u_base * (1.0 + 0.1 * k) for k in range(nlev)], axis=0)
    v_3d = np.stack([v_base * (1.0 + 0.1 * k) for k in range(nlev)], axis=0)
    sp_2d = (
        101325.0
        + 1500.0 * np.sin(np.deg2rad(lats))[:, None] * np.cos(np.deg2rad(lons))[None, :]
    )

    def _build_ds(*, asc: bool, neg: bool) -> xr.Dataset:
        return xr.Dataset(
            {
                "t": _make_oriented_da(
                    t_3d,
                    lats,
                    lons,
                    ascending_lat=asc,
                    lon_neg180=neg,
                    leading_dims=("hybrid",),
                    name="t",
                ),
                "u": _make_oriented_da(
                    u_3d,
                    lats,
                    lons,
                    ascending_lat=asc,
                    lon_neg180=neg,
                    leading_dims=("hybrid",),
                    name="u",
                ),
                "v": _make_oriented_da(
                    v_3d,
                    lats,
                    lons,
                    ascending_lat=asc,
                    lon_neg180=neg,
                    leading_dims=("hybrid",),
                    name="v",
                ),
                "sp": _make_oriented_da(
                    sp_2d, lats, lons, ascending_lat=asc, lon_neg180=neg, name="sp"
                ),
            }
        )

    ds_canon = _build_ds(asc=False, neg=False)
    ds_nc = _build_ds(asc=ascending_lat, neg=lon_neg180)
    tgt_p = np.array([50000.0, 85000.0], dtype=np.float64)

    ref = fp.remap_model_levels_3d(
        ds_canon,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        source_grid="F16",
        target_grid="F8",
        method="bilinear",
    )
    got = fp.remap_model_levels_3d(
        ds_nc,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        source_grid="F16",
        target_grid="F8",
        method="bilinear",
    )
    for var in ("t", "u", "v"):
        np.testing.assert_allclose(
            got[var].values, ref[var].values, rtol=1e-10, atol=1e-9
        )


def test_canonical_zero_copy_and_explicit_noncanonical_regular_ll() -> None:
    arr_np = np.arange(12.0).reshape(3, 4)
    assert _apply_regular_grid_orient(arr_np, RegularGridOrient()) is arr_np
    arr_da = da.from_array(arr_np, chunks=(3, 4))
    assert _apply_regular_grid_orient(arr_da, RegularGridOrient()) is arr_da

    g_neg = regular_latlon_grid(resolution=10.0, lon_start=-180.0)
    lats_g = g_neg.lat_values()
    lons_g = g_neg.lon_values()
    da_g = xr.DataArray(
        _asymmetric_scalar_field(lats_g, lons_g),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_g, "longitude": lons_g},
    )
    assert _resolve_regular_grid_orient(
        da_g, ("latitude", "longitude"), g_neg
    ).is_identity

    g_red = parse_grid("O16")
    da_red = xr.DataArray(np.ones(g_red.size), dims=("values",))
    assert _resolve_regular_grid_orient(da_red, ("values",), g_red).is_identity


def test_single_axis_labeled_mask_inherits_only_missing_axis_orient() -> None:
    from fullpos._grid_utils import _resolve_mask_orient

    g = parse_grid("F16")
    lats, lons = _make_canonical_gaussian_axes("F16")
    half = lons.size // 2
    fallback_asc_neg = RegularGridOrient(flip_lat=True, lon_shift=half)

    # Canonical latitude-only mask paired with ascending-lat / [-180, 180) field
    mask_lat_canon = xr.DataArray(
        np.ones((lats.size, lons.size), dtype=bool),
        dims=("latitude", "longitude"),
        coords={"latitude": lats},
    )
    resolved_lat_canon = _resolve_mask_orient(
        mask_lat_canon, ("latitude", "longitude"), g, fallback_orient=fallback_asc_neg
    )
    assert resolved_lat_canon == RegularGridOrient(flip_lat=False, lon_shift=half)

    # Ascending latitude-only mask paired with canonical field
    mask_lat_asc = xr.DataArray(
        np.ones((lats.size, lons.size), dtype=bool),
        dims=("latitude", "longitude"),
        coords={"latitude": lats[::-1]},
    )
    resolved_lat_asc = _resolve_mask_orient(
        mask_lat_asc,
        ("latitude", "longitude"),
        g,
        fallback_orient=RegularGridOrient(),
    )
    assert resolved_lat_asc == RegularGridOrient(flip_lat=True)

    # Shifted longitude-only mask paired with ascending-lat field
    lons_neg = np.where(
        np.roll(lons, half) >= 180.0, np.roll(lons, half) - 360.0, np.roll(lons, half)
    )
    mask_lon_neg = xr.DataArray(
        np.ones((lats.size, lons.size), dtype=bool),
        dims=("latitude", "longitude"),
        coords={"longitude": lons_neg},
    )
    resolved_lon_neg = _resolve_mask_orient(
        mask_lon_neg,
        ("latitude", "longitude"),
        g,
        fallback_orient=RegularGridOrient(flip_lat=True),
    )
    assert resolved_lon_neg == RegularGridOrient(flip_lat=True, lon_shift=half)


@pytest.mark.parametrize("use_dask", [False, True])
def test_mass_weighted_conservative_orientation_dp_sp_and_mask(use_dask: bool) -> None:
    lats, lons = _make_canonical_gaussian_axes("F16")
    base = _asymmetric_scalar_field(lats, lons)
    q_3d = np.stack([base, base * 0.8 + 10.0], axis=0)
    dp_3d = np.stack(
        [
            40000.0
            + 100.0 * np.cos(np.deg2rad(lats))[:, None] * np.ones_like(lons)[None, :],
            60000.0
            + 150.0 * np.sin(np.deg2rad(lons))[None, :] * np.ones_like(lats)[:, None],
        ],
        axis=0,
    )
    mask_2d = np.ones_like(base, dtype=bool)
    mask_2d[:6, :12] = False
    chunks = {"hybrid": 1, "latitude": 16, "longitude": 32} if use_dask else None

    q_canon = _make_oriented_da(
        q_3d, lats, lons, leading_dims=("hybrid",), name="q", chunks=chunks
    )
    q_nc = _make_oriented_da(
        q_3d,
        lats,
        lons,
        ascending_lat=True,
        lon_neg180=True,
        leading_dims=("hybrid",),
        name="q",
        chunks=chunks,
    )
    dp_canon = _make_oriented_da(dp_3d, lats, lons, leading_dims=("hybrid",), name="dp")
    dp_nc = _make_oriented_da(
        dp_3d,
        lats,
        lons,
        ascending_lat=True,
        lon_neg180=True,
        leading_dims=("hybrid",),
        name="dp",
    )
    mask_canon = _make_oriented_da(
        mask_2d.astype(np.float64), lats, lons, name="m"
    ).astype(bool)
    mask_nc = _make_oriented_da(
        mask_2d.astype(np.float64),
        lats,
        lons,
        ascending_lat=True,
        lon_neg180=True,
        name="m",
    ).astype(bool)

    ref_dp = fp.mass_weighted_conservative_interpolate(
        q_canon,
        dp=dp_canon,
        src_mask=mask_canon,
        source_grid="F16",
        target_grid="F8",
        missing_policy="renormalize",
    )
    got_dp = fp.mass_weighted_conservative_interpolate(
        q_nc,
        dp=dp_nc,
        src_mask=mask_nc,
        source_grid="F16",
        target_grid="F8",
        missing_policy="renormalize",
    )
    np.testing.assert_allclose(
        got_dp.values, ref_dp.values, rtol=1e-10, atol=1e-9, equal_nan=True
    )

    ak = np.array([0.0, 20000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    sp_2d = (
        98000.0
        + 3000.0 * np.cos(np.deg2rad(lats))[:, None] * np.sin(np.deg2rad(lons))[None, :]
    )
    sp_canon = _make_oriented_da(sp_2d, lats, lons, name="sp")
    sp_nc = _make_oriented_da(
        sp_2d, lats, lons, ascending_lat=True, lon_neg180=True, name="sp"
    )
    ref_sp = fp.mass_weighted_conservative_interpolate(
        q_canon,
        sp=sp_canon,
        a=ak,
        b=bk,
        src_mask=mask_canon,
        source_grid="F16",
        target_grid="F8",
        missing_policy="renormalize",
    )
    got_sp = fp.mass_weighted_conservative_interpolate(
        q_nc,
        sp=sp_nc,
        a=ak,
        b=bk,
        src_mask=mask_nc,
        source_grid="F16",
        target_grid="F8",
        missing_policy="renormalize",
    )
    np.testing.assert_allclose(
        got_sp.values, ref_sp.values, rtol=1e-10, atol=1e-9, equal_nan=True
    )


def test_target_mask_and_target_orography_orientation_normalized() -> None:
    lats_src, lons_src = _make_canonical_gaussian_axes("F16")
    lats_tgt, lons_tgt = _make_canonical_gaussian_axes("F8")
    field = _asymmetric_scalar_field(lats_src, lons_src)
    da_src = _make_oriented_da(field, lats_src, lons_src, name="t2m")

    tm_2d = np.ones((lats_tgt.size, lons_tgt.size), dtype=bool)
    tm_2d[:4, :8] = False
    tm_canon = _make_oriented_da(
        tm_2d.astype(np.float64), lats_tgt, lons_tgt, name="tm"
    ).astype(bool)
    tm_nc = _make_oriented_da(
        tm_2d.astype(np.float64),
        lats_tgt,
        lons_tgt,
        ascending_lat=True,
        lon_neg180=True,
        name="tm",
    ).astype(bool)

    ref_m = masked_regrid_data_array(
        da_src, source_grid="F16", target_grid="F8", target_mask=tm_canon
    )
    got_m = masked_regrid_data_array(
        da_src, source_grid="F16", target_grid="F8", target_mask=tm_nc
    )
    np.testing.assert_allclose(got_m.values, ref_m.values, equal_nan=True)

    # Non-canonical target_orography on target_grid in remap_model_levels_3d
    ak = np.array([0.0, 20000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    t_3d = np.stack([field, field + 12.0], axis=0)
    sp_2d = (
        100000.0
        + 2000.0
        * np.cos(np.deg2rad(lats_src))[:, None]
        * np.ones_like(lons_src)[None, :]
    )
    oro_src_2d = (
        4000.0
        + 2500.0
        * np.cos(np.deg2rad(lats_src))[:, None]
        * np.sin(np.deg2rad(lons_src))[None, :]
    )
    oro_src_canon = _make_oriented_da(oro_src_2d, lats_src, lons_src, name="orog_src")
    oro_src_nc = _make_oriented_da(
        oro_src_2d,
        lats_src,
        lons_src,
        ascending_lat=True,
        lon_neg180=True,
        name="orog_src",
    )
    oro_tgt_2d = (
        5000.0
        + 3000.0
        * np.sin(np.deg2rad(lats_tgt))[:, None]
        * np.cos(np.deg2rad(lons_tgt))[None, :]
    )
    ds_src = xr.Dataset(
        {
            "t": _make_oriented_da(
                t_3d, lats_src, lons_src, leading_dims=("hybrid",), name="t"
            ),
            "sp": _make_oriented_da(sp_2d, lats_src, lons_src, name="sp"),
        }
    )
    oro_canon = _make_oriented_da(oro_tgt_2d, lats_tgt, lons_tgt, name="orog")
    oro_nc = _make_oriented_da(
        oro_tgt_2d,
        lats_tgt,
        lons_tgt,
        ascending_lat=True,
        lon_neg180=True,
        name="orog",
    )
    tgt_p = np.array([50000.0, 85000.0], dtype=np.float64)
    ref_r = fp.remap_model_levels_3d(
        ds_src,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        source_orography=oro_src_canon,
        target_orography=oro_canon,
        source_grid="F16",
        target_grid="F8",
        method="bilinear",
    )
    got_r = fp.remap_model_levels_3d(
        ds_src,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=tgt_p,
        source_orography=oro_src_nc,
        target_orography=oro_nc,
        source_grid="F16",
        target_grid="F8",
        method="bilinear",
    )
    np.testing.assert_allclose(
        got_r["t"].values, ref_r["t"].values, rtol=1e-10, atol=1e-9, equal_nan=True
    )
    np.testing.assert_allclose(
        got_r["sp"].values, ref_r["sp"].values, rtol=1e-10, atol=1e-9, equal_nan=True
    )

    # Non-canonical target_surface_pressure on target_grid with target_hybrid_coefficients
    sp_tgt_2d = (
        97000.0
        + 4000.0
        * np.sin(np.deg2rad(lats_tgt))[:, None]
        * np.cos(np.deg2rad(lons_tgt))[None, :]
    )
    sp_tgt_canon = _make_oriented_da(sp_tgt_2d, lats_tgt, lons_tgt, name="sp_tgt")
    sp_tgt_nc = _make_oriented_da(
        sp_tgt_2d,
        lats_tgt,
        lons_tgt,
        ascending_lat=True,
        lon_neg180=True,
        name="sp_tgt",
    )
    ref_sp_t = fp.remap_model_levels_3d(
        ds_src,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        target_surface_pressure=sp_tgt_canon,
        source_grid="F16",
        target_grid="F8",
        method="bilinear",
    )
    got_sp_t = fp.remap_model_levels_3d(
        ds_src,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        target_surface_pressure=sp_tgt_nc,
        source_grid="F16",
        target_grid="F8",
        method="bilinear",
    )
    np.testing.assert_allclose(
        got_sp_t["t"].values,
        ref_sp_t["t"].values,
        rtol=1e-10,
        atol=1e-9,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        got_sp_t["sp"].values,
        ref_sp_t["sp"].values,
        rtol=1e-10,
        atol=1e-9,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    ("ascending_lat", "lon_neg180", "cyclic_seam", "transpose_hl", "use_dask"),
    [
        (True, False, False, False, False),
        (False, True, False, False, False),
        (True, True, False, False, False),
        (True, True, False, True, False),
        (False, False, True, False, False),
        (True, True, True, False, False),
        (True, True, False, False, True),
        (True, False, True, False, True),
    ],
)
def test_vector_cartesian_transforms_regular_grid_orientations(
    ascending_lat: bool,
    lon_neg180: bool,
    cyclic_seam: bool,
    transpose_hl: bool,
    use_dask: bool,
) -> None:
    """uv_to_cartesian_3d and cartesian_3d_to_uv normalize orientation and preserve caller coords."""
    grid = parse_grid("F8")
    lats = _gaussian_latitudes_ecmwf_ro(2 * grid.n)
    lons = regular_longitudes(4 * grid.n)
    lat2, lon2 = np.meshgrid(lats, lons, indexing="ij")
    u_canon = np.stack(
        [
            8.0 * np.cos(np.deg2rad(lat2)) * np.sin(np.deg2rad(lon2)) + 2.0,
            -5.0 * np.sin(np.deg2rad(lat2)) + 3.0 * np.cos(np.deg2rad(lon2)),
        ],
        axis=0,
    )
    v_canon = np.stack(
        [
            4.0 * np.sin(np.deg2rad(lat2)) * np.cos(np.deg2rad(lon2)) - 1.5,
            6.0 * np.cos(np.deg2rad(lat2)) - 2.0 * np.sin(np.deg2rad(lon2)),
        ],
        axis=0,
    )

    u_ref_da = _make_oriented_da(u_canon, lats, lons, leading_dims=("time",), name="u")
    v_ref_da = _make_oriented_da(v_canon, lats, lons, leading_dims=("time",), name="v")
    vx_ref, vy_ref, vz_ref = fp.uv_to_cartesian_3d(u_ref_da, v_ref_da, grid=grid)

    def _orient_da(vals: np.ndarray, name: str) -> xr.DataArray:
        da_obj = _make_oriented_da(
            vals,
            lats,
            lons,
            ascending_lat=ascending_lat,
            lon_neg180=lon_neg180,
            leading_dims=("time",),
            name=name,
        )
        if cyclic_seam:
            seam_lon = float(da_obj.coords["longitude"].values[0]) + 360.0
            seam_lons = np.concatenate(
                [da_obj.coords["longitude"].values, np.array([seam_lon])]
            )
            seam_vals = np.concatenate([da_obj.values, da_obj.values[..., :1]], axis=-1)
            da_obj = xr.DataArray(
                seam_vals,
                dims=da_obj.dims,
                coords={
                    "time": da_obj.coords["time"].values,
                    "latitude": da_obj.coords["latitude"].values,
                    "longitude": seam_lons,
                },
                name=name,
            )
        if transpose_hl:
            da_obj = da_obj.transpose("time", "longitude", "latitude")
        if use_dask:
            da_obj = da_obj.chunk({"time": 1})
        return da_obj

    u_nc = _orient_da(u_canon, "u")
    v_nc = _orient_da(v_canon, "v")
    vx_got, vy_got, vz_got = fp.uv_to_cartesian_3d(u_nc, v_nc, grid=grid, chunk_size=1)
    if use_dask:
        vx_dref, vy_dref, vz_dref = fp.uv_to_cartesian_3d(
            u_ref_da.chunk({"time": 1}), v_ref_da.chunk({"time": 1}), grid=grid
        )
        assert len(vx_got.data.dask.layers) == len(vx_dref.data.dask.layers)

    expected_vx = _orient_da(vx_ref.values, "vx")
    expected_vy = _orient_da(vy_ref.values, "vy")
    expected_vz = _orient_da(vz_ref.values, "vz")

    for got, exp in (
        (vx_got, expected_vx),
        (vy_got, expected_vy),
        (vz_got, expected_vz),
    ):
        assert got.dims == u_nc.dims
        np.testing.assert_allclose(
            got.coords["latitude"].values, u_nc.coords["latitude"].values
        )
        np.testing.assert_allclose(
            got.coords["longitude"].values, u_nc.coords["longitude"].values
        )
        if use_dask:
            assert isinstance(got.data, da.Array)
        np.testing.assert_allclose(
            np.asarray(got.values), np.asarray(exp.values), rtol=1e-12, atol=1e-12
        )

    u_rt, v_rt = fp.cartesian_3d_to_uv(vx_got, vy_got, vz_got, grid=grid, chunk_size=1)
    if use_dask:
        u_dref, _ = fp.cartesian_3d_to_uv(vx_dref, vy_dref, vz_dref, grid=grid)
        assert len(u_rt.data.dask.layers) == len(u_dref.data.dask.layers)
    elif not transpose_hl:
        vx_named, vy_named, vz_named = fp.uv_to_cartesian_3d(
            u_nc, v_nc, grid=grid, chunks={"time": 1}
        )
        u_named, v_named = fp.cartesian_3d_to_uv(
            vx_named, vy_named, vz_named, grid=grid, chunks={"time": 1}
        )
        np.testing.assert_allclose(
            np.asarray(u_named.values), np.asarray(u_nc.values), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(v_named.values), np.asarray(v_nc.values), rtol=1e-12, atol=1e-12
        )
    for got, exp in ((u_rt, u_nc), (v_rt, v_nc)):
        assert got.dims == u_nc.dims
        np.testing.assert_allclose(
            got.coords["latitude"].values, u_nc.coords["latitude"].values
        )
        np.testing.assert_allclose(
            got.coords["longitude"].values, u_nc.coords["longitude"].values
        )
        if use_dask:
            assert isinstance(got.data, da.Array)
        np.testing.assert_allclose(
            np.asarray(got.values), np.asarray(exp.values), rtol=1e-12, atol=1e-12
        )


def test_vector_cartesian_transforms_reject_conflicting_component_orientations() -> (
    None
):
    """Conflicting regular-grid orientations across vector components raise ValueError."""
    grid = regular_latlon_grid(resolution=30.0)
    lats = grid.lat_values()
    lons = grid.lon_values()
    arr = np.ones((grid.nlat, grid.nlon), dtype=np.float64)

    u_canon = _make_oriented_da(arr, lats, lons, name="u")
    v_asc = _make_oriented_da(arr, lats, lons, ascending_lat=True, name="v")
    v_shift = _make_oriented_da(arr, lats, lons, lon_neg180=True, name="v")

    with pytest.raises(ValueError, match="mismatched"):
        fp.uv_to_cartesian_3d(u_canon, v_asc, grid=grid)
    with pytest.raises(ValueError, match="mismatched"):
        fp.uv_to_cartesian_3d(u_canon, v_shift, grid=grid)

    vx_canon = _make_oriented_da(arr, lats, lons, name="vx")
    vy_canon = _make_oriented_da(arr, lats, lons, name="vy")
    vz_asc = _make_oriented_da(arr, lats, lons, ascending_lat=True, name="vz")
    vz_shift = _make_oriented_da(arr, lats, lons, lon_neg180=True, name="vz")

    with pytest.raises(ValueError, match="mismatched"):
        fp.cartesian_3d_to_uv(vx_canon, vy_canon, vz_asc, grid=grid)
    with pytest.raises(ValueError, match="mismatched"):
        fp.cartesian_3d_to_uv(vx_canon, vy_canon, vz_shift, grid=grid)


@pytest.mark.parametrize("use_dask", [False, True])
def test_target_mask_orientation_alignment_numpy_and_dask(use_dask: bool) -> None:
    """_extract_target_mask_array and _apply_target_mask_to_output align regular-grid masks."""
    from fullpos.interpolation.horizontal import (
        _apply_target_mask_to_output,
        _extract_target_mask_array,
    )

    src_grid = parse_grid("F16")
    tgt_grid = parse_grid("F8")
    src_lats = _gaussian_latitudes_ecmwf_ro(2 * src_grid.n)
    src_lons = regular_longitudes(4 * src_grid.n)
    tgt_lats = _gaussian_latitudes_ecmwf_ro(2 * tgt_grid.n)
    tgt_lons = regular_longitudes(4 * tgt_grid.n)

    lat2_s, lon2_s = np.meshgrid(src_lats, src_lons, indexing="ij")
    field_vals = 285.0 + 0.3 * lat2_s + 5.0 * np.cos(np.deg2rad(lon2_s))
    field_da = _make_oriented_da(field_vals, src_lats, src_lons, name="t2m")
    if use_dask:
        field_da = field_da.chunk({"latitude": 16, "longitude": 32})

    lat2_t, lon2_t = np.meshgrid(tgt_lats, tgt_lons, indexing="ij")
    mask_canon_np = (lat2_t > 10.0) & (lon2_t < 180.0)

    mask_canon_da = xr.DataArray(
        mask_canon_np,
        dims=("latitude", "longitude"),
        coords={"latitude": tgt_lats, "longitude": tgt_lons},
    )
    shift = tgt_lons.size // 2
    mask_nc_vals = np.roll(mask_canon_np[::-1, :], shift, axis=-1)
    lons_neg180 = np.where(
        np.roll(tgt_lons, shift) >= 180.0,
        np.roll(tgt_lons, shift) - 360.0,
        np.roll(tgt_lons, shift),
    )
    mask_nc_da = xr.DataArray(
        mask_nc_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": tgt_lats[::-1].copy(), "longitude": lons_neg180},
    )
    if use_dask:
        mask_canon_da = mask_canon_da.chunk({"latitude": 8, "longitude": 16})
        mask_nc_da = mask_nc_da.chunk({"latitude": 8, "longitude": 16})

    ext_ref = _extract_target_mask_array(
        mask_canon_da,
        (2 * tgt_grid.n, 4 * tgt_grid.n),
        target_grid=tgt_grid,
        keep_lazy=use_dask,
    )
    ext_nc = _extract_target_mask_array(
        mask_nc_da,
        (2 * tgt_grid.n, 4 * tgt_grid.n),
        target_grid=tgt_grid,
        keep_lazy=use_dask,
    )
    if use_dask:
        assert isinstance(ext_nc, da.Array)
    np.testing.assert_array_equal(np.asarray(ext_nc), np.asarray(ext_ref))

    out_ref = fp.horizontal_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        target_mask=mask_canon_da,
    )
    out_nc = fp.horizontal_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        target_mask=mask_nc_da,
    )
    if use_dask:
        assert isinstance(out_nc.data, da.Array)
    np.testing.assert_allclose(
        np.asarray(out_nc.values),
        np.asarray(out_ref.values),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    base_out = fp.horizontal_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
    )
    applied_ref = _apply_target_mask_to_output(
        base_out,
        target_mask=mask_canon_da,
        target_grid=tgt_grid,
        input_obj=field_da,
        source_grid=src_grid,
        is_xarray_mode=True,
    )
    applied_nc = _apply_target_mask_to_output(
        base_out,
        target_mask=mask_nc_da,
        target_grid=tgt_grid,
        input_obj=field_da,
        source_grid=src_grid,
        is_xarray_mode=True,
    )
    if use_dask:
        assert isinstance(applied_nc.data, da.Array)
    np.testing.assert_allclose(
        np.asarray(applied_nc.values),
        np.asarray(applied_ref.values),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_unstructured_lsm_and_weights_regular_grid_orientation_alignment() -> None:
    """knn, fe, voronoi, and Regridder normalize regular-grid DataArray LSMs and weights."""
    src_grid = regular_latlon_grid(resolution=30.0)
    tgt_grid = regular_latlon_grid(resolution=45.0)
    s_lats = src_grid.lat_values()
    s_lons = src_grid.lon_values()
    t_lats = tgt_grid.lat_values()
    t_lons = tgt_grid.lon_values()

    slat2, slon2 = np.meshgrid(s_lats, s_lons, indexing="ij")
    tlat2, tlon2 = np.meshgrid(t_lats, t_lons, indexing="ij")

    field_vals = 290.0 + 0.4 * slat2 + 6.0 * np.sin(np.deg2rad(slon2))
    field_da = _make_oriented_da(field_vals, s_lats, s_lons, name="field")

    src_lsm_np = ((slat2 > 0.0) & (slon2 < 180.0)).astype(np.float64)
    tgt_lsm_np = ((tlat2 > 0.0) & (tlon2 < 180.0)).astype(np.float64)
    src_weights_np = 1.0 + 0.5 * (slat2 > 0.0) + 0.25 * (slon2 < 180.0)
    src_areas_np = 1.0e10 * (
        1.0 + 0.3 * np.cos(np.deg2rad(slat2)) + 0.2 * (slon2 < 180.0)
    )

    src_lsm_canon = _make_oriented_da(src_lsm_np, s_lats, s_lons, name="src_lsm")
    src_lsm_nc = _make_oriented_da(
        src_lsm_np, s_lats, s_lons, ascending_lat=True, lon_neg180=True, name="src_lsm"
    )
    tgt_lsm_canon = _make_oriented_da(tgt_lsm_np, t_lats, t_lons, name="tgt_lsm")
    tgt_lsm_nc = _make_oriented_da(
        tgt_lsm_np, t_lats, t_lons, ascending_lat=True, lon_neg180=True, name="tgt_lsm"
    )
    src_w_canon = _make_oriented_da(src_weights_np, s_lats, s_lons, name="src_weights")
    src_w_nc = _make_oriented_da(
        src_weights_np,
        s_lats,
        s_lons,
        ascending_lat=True,
        lon_neg180=True,
        name="src_weights",
    )
    src_a_canon = _make_oriented_da(src_areas_np, s_lats, s_lons, name="src_areas")
    src_a_nc = _make_oriented_da(
        src_areas_np,
        s_lats,
        s_lons,
        ascending_lat=True,
        lon_neg180=True,
        name="src_areas",
    )

    knn_ref = fp.knn_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        k=4,
        src_lsm=src_lsm_canon,
        tgt_lsm=tgt_lsm_canon,
    )
    knn_nc = fp.knn_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        k=4,
        src_lsm=src_lsm_nc,
        tgt_lsm=tgt_lsm_nc,
    )
    np.testing.assert_allclose(knn_nc.values, knn_ref.values, rtol=1e-12, atol=1e-12)

    vor_w_ref = fp.voronoi_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_lsm=src_lsm_canon,
        tgt_lsm=tgt_lsm_canon,
        src_weights=src_w_canon,
    )
    vor_w_nc = fp.voronoi_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_lsm=src_lsm_nc,
        tgt_lsm=tgt_lsm_nc,
        src_weights=src_w_nc,
    )
    np.testing.assert_allclose(
        vor_w_nc.values, vor_w_ref.values, rtol=1e-12, atol=1e-12
    )

    vor_a_ref = fp.voronoi_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_lsm=src_lsm_canon,
        tgt_lsm=tgt_lsm_canon,
        src_areas=src_a_canon,
    )
    vor_a_nc = fp.voronoi_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_lsm=src_lsm_nc,
        tgt_lsm=tgt_lsm_nc,
        src_areas=src_a_nc,
    )
    np.testing.assert_allclose(
        vor_a_nc.values, vor_a_ref.values, rtol=1e-12, atol=1e-12
    )

    fe_ref = fp.fe_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_lsm=src_lsm_canon,
        tgt_lsm=tgt_lsm_canon,
    )
    fe_nc = fp.fe_interpolate(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        src_lsm=src_lsm_nc,
        tgt_lsm=tgt_lsm_nc,
    )
    np.testing.assert_allclose(fe_nc.values, fe_ref.values, rtol=1e-12, atol=1e-12)

    for method_name, extra_canon, extra_nc in (
        (
            "knn",
            {"k": 4, "src_lsm": src_lsm_canon, "tgt_lsm": tgt_lsm_canon},
            {"k": 4, "src_lsm": src_lsm_nc, "tgt_lsm": tgt_lsm_nc},
        ),
        (
            "voronoi",
            {
                "src_lsm": src_lsm_canon,
                "tgt_lsm": tgt_lsm_canon,
                "src_weights": src_w_canon,
            },
            {
                "src_lsm": src_lsm_nc,
                "tgt_lsm": tgt_lsm_nc,
                "src_weights": src_w_nc,
            },
        ),
        (
            "voronoi",
            {
                "src_lsm": src_lsm_canon,
                "tgt_lsm": tgt_lsm_canon,
                "src_areas": src_a_canon,
            },
            {
                "src_lsm": src_lsm_nc,
                "tgt_lsm": tgt_lsm_nc,
                "src_areas": src_a_nc,
            },
        ),
        (
            "fe",
            {"src_lsm": src_lsm_canon, "tgt_lsm": tgt_lsm_canon},
            {"src_lsm": src_lsm_nc, "tgt_lsm": tgt_lsm_nc},
        ),
    ):
        reg_ref = fp.Regridder(src_grid, tgt_grid, method=method_name, **extra_canon)
        reg_nc = fp.Regridder(src_grid, tgt_grid, method=method_name, **extra_nc)
        rp_r, ci_r, ws_r, sh_r = reg_ref.weights_csr()
        rp_n, ci_n, ws_n, sh_n = reg_nc.weights_csr()
        assert sh_n == sh_r
        np.testing.assert_array_equal(rp_n, rp_r)
        np.testing.assert_array_equal(ci_n, ci_r)
        np.testing.assert_allclose(ws_n, ws_r, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            reg_nc(field_da).values,
            reg_ref(field_da).values,
            rtol=1e-12,
            atol=1e-12,
        )


def test_regular_grid_da_extraction_ast_regression_guard() -> None:
    """Static AST guard ensuring regular-grid DataArray extraction paths normalize orientation."""
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]

    def _parse_func(rel_path: str, func_name: str) -> ast.FunctionDef:
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        matches = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == func_name
            and not any(
                (isinstance(dec, ast.Name) and dec.id == "overload")
                or (isinstance(dec, ast.Attribute) and dec.attr == "overload")
                for dec in node.decorator_list
            )
        ]
        if not matches:
            raise AssertionError(f"function {func_name!r} not found in {rel_path}")
        return matches[-1]

    def _called_names(node: ast.AST) -> set[str]:
        names: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    names.add(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    names.add(child.func.attr)
        return names

    vec_prep = _parse_func(
        "src/fullpos/interpolation/vector.py", "_prepare_da_vector_inputs"
    )
    vec_prep_calls = _called_names(vec_prep)
    assert "_resolve_regular_grid_orient" in vec_prep_calls
    assert "_extract_oriented_regular_da_data" not in vec_prep_calls
    assert "_validate_regular_coord_alignment" in vec_prep_calls

    for fn_name in ("_uv_to_cartesian_3d_array", "_cartesian_3d_to_uv_array"):
        fn_node = _parse_func("src/fullpos/interpolation/vector.py", fn_name)
        calls = _called_names(fn_node)
        assert "_run_cartesian_slab_loop" in calls
        assert "_run_named_eager_slabs" in calls
        assert "to_canonical_into" in calls
        assert "from_canonical" in calls

    for fn_name in ("uv_to_cartesian_3d", "cartesian_3d_to_uv"):
        fn_node = _parse_func("src/fullpos/interpolation/vector.py", fn_name)
        assert "_restore_regular_grid_orient" not in _called_names(fn_node)

    horiz_mask = _parse_func(
        "src/fullpos/interpolation/horizontal.py", "_extract_target_mask_array"
    )
    assert "_extract_oriented_regular_da_data" in _called_names(horiz_mask)
    for child in ast.walk(horiz_mask):
        if (
            isinstance(child, ast.Attribute)
            and isinstance(child.value, ast.Name)
            and child.value.id == "aligned_da"
            and child.attr in {"values", "data"}
        ):
            raise AssertionError(
                f"_extract_target_mask_array accesses unnormalized aligned_da.{child.attr}"
            )

    aux_fn = _parse_func(
        "src/fullpos/interpolation/_grid_utils.py", "_prepare_horiz_aux_or_mask"
    )
    assert "_extract_oriented_regular_da_data" in _called_names(aux_fn)

    surf_mask = _parse_func("src/fullpos/surface.py", "_align_target_mask_da")
    assert "_extract_oriented_regular_da_data" in _called_names(surf_mask)

    regridder_tree = ast.parse(
        (repo_root / "src/fullpos/interpolation/regridder.py").read_text(
            encoding="utf-8"
        )
    )
    for node in ast.walk(regridder_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"_prepare_bool_1d_lsm", "_prepare_1d_f64_weights"}
        ):
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            assert "grid" in kw_names, (
                f"{node.func.id} call at regridder.py:{node.lineno} missing grid= kwarg"
            )

    cgrid_tree = ast.parse(
        (repo_root / "src/fullpos/ocean_cgrid.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(cgrid_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_extract_target_mask_array"
        ):
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            assert "target_grid" in kw_names, (
                f"_extract_target_mask_array call at ocean_cgrid.py:{node.lineno} missing target_grid= kwarg"
            )


def _assert_orient_roundtrip(
    orient: RegularGridOrient,
    src_vals: np.ndarray,
    expected_canon: np.ndarray,
) -> None:
    """Assert to_canonical, to_canonical_into, from_canonical, and from_canonical_into."""
    got = orient.to_canonical(src_vals)
    np.testing.assert_allclose(got, expected_canon, rtol=0.0, atol=1e-12)

    got_into = np.empty_like(expected_canon)
    orient.to_canonical_into(src_vals, got_into)
    np.testing.assert_allclose(got_into, expected_canon, rtol=0.0, atol=1e-12)

    rt = orient.from_canonical(got)
    np.testing.assert_allclose(rt, src_vals, rtol=0.0, atol=1e-12)

    rt_into = np.empty_like(src_vals)
    orient.from_canonical_into(got, rt_into)
    np.testing.assert_allclose(rt_into, src_vals, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("descending_input", [False, True])
@pytest.mark.parametrize("origin_deg", [0.0, 90.0, -180.0, -90.0])
def test_regular_ll_descending_target_shifted_longitude_alignment(
    descending_input: bool,
    origin_deg: float,
) -> None:
    """Descending target RegularLatLonGrid negates relative shift for ascending and descending inputs."""
    lats = np.array([60.0, 30.0, 0.0, -30.0, -60.0], dtype=np.float64)
    g_lons = np.arange(315.0, -1.0, -45.0, dtype=np.float64)
    src_grid = RegularLatLonGrid(
        name="LL_DESC_45",
        nlat=lats.size,
        nlon=g_lons.size,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in g_lons),
    )
    tgt_grid = parse_grid("LL45.0")

    ref_vals = _asymmetric_scalar_field(lats, g_lons)
    da_ref = xr.DataArray(
        ref_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": g_lons},
    )

    in_lons = origin_deg + np.arange(g_lons.size, dtype=np.float64) * 45.0
    if descending_input:
        in_lons = in_lons[::-1].copy()
    in_vals = _asymmetric_scalar_field(lats, in_lons)
    da_in = xr.DataArray(
        in_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": in_lons},
    )

    orient = _resolve_regular_grid_orient(da_in, ("latitude", "longitude"), src_grid)
    lon_2d = np.broadcast_to(in_lons[None, :], in_vals.shape)
    got_lons = orient.to_canonical(lon_2d)[0]
    np.testing.assert_allclose(
        np.mod(got_lons, 360.0), np.mod(g_lons, 360.0), rtol=0.0, atol=1e-12
    )
    _assert_orient_roundtrip(orient, in_vals, ref_vals)

    ref_regrid = fp.regrid(
        da_ref, source_grid=src_grid, target_grid=tgt_grid, method="bilinear"
    )
    got_regrid = fp.regrid(
        da_in, source_grid=src_grid, target_grid=tgt_grid, method="bilinear"
    )
    np.testing.assert_allclose(
        got_regrid.values, ref_regrid.values, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    ("dlon", "target_origin", "input_origin", "expected_shift"),
    [
        (1.0, 0.5, -179.5, 180),
        (1.0, 0.5, -89.5, 270),
        (1.0, 0.5, 0.5, 0),
        (10.0, 5.0, -175.0, 18),
        (10.0, 5.0, 95.0, 9),
    ],
)
def test_regular_ll_half_step_cell_centered_longitude_alignment(
    dlon: float,
    target_origin: float,
    input_origin: float,
    expected_shift: int,
) -> None:
    """Half-step cell-centered global grids resolve exact relative shifts from origin difference."""
    nlon = int(round(360.0 / dlon))
    lats = np.array([60.0, 20.0, -20.0, -60.0], dtype=np.float64)
    g_lons = target_origin + np.arange(nlon, dtype=np.float64) * dlon
    src_grid = RegularLatLonGrid(
        name=f"LL_CC_{dlon}",
        nlat=lats.size,
        nlon=nlon,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in g_lons),
    )
    tgt_grid = parse_grid("LL45.0")

    ref_vals = _asymmetric_scalar_field(lats, g_lons)
    da_ref = xr.DataArray(
        ref_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": g_lons},
    )

    in_lons = input_origin + np.arange(nlon, dtype=np.float64) * dlon
    in_vals = _asymmetric_scalar_field(lats, in_lons)
    da_in = xr.DataArray(
        in_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": in_lons},
    )

    orient = _resolve_regular_grid_orient(da_in, ("latitude", "longitude"), src_grid)
    assert orient.lon_shift == expected_shift
    assert orient.is_identity == (expected_shift == 0)
    _assert_orient_roundtrip(orient, in_vals, ref_vals)

    ref_regrid = fp.regrid(
        da_ref, source_grid=src_grid, target_grid=tgt_grid, method="bilinear"
    )
    got_regrid = fp.regrid(
        da_in, source_grid=src_grid, target_grid=tgt_grid, method="bilinear"
    )
    np.testing.assert_allclose(
        got_regrid.values, ref_regrid.values, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("descending_input", [False, True])
@pytest.mark.parametrize("input_origin", [5.0, -175.0, -85.0, 95.0])
def test_regular_ll_descending_cell_centered_longitude_alignment(
    descending_input: bool,
    input_origin: float,
) -> None:
    """Descending cell-centered target grids align shifted ascending and descending inputs."""
    dlon = 10.0
    nlon = 36
    lats = np.array([60.0, 20.0, -20.0, -60.0], dtype=np.float64)
    g_lons = (5.0 + np.arange(nlon, dtype=np.float64) * dlon)[::-1].copy()
    src_grid = RegularLatLonGrid(
        name="LL_CC_DESC_10",
        nlat=lats.size,
        nlon=nlon,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in g_lons),
    )
    tgt_grid = parse_grid("LL45.0")

    ref_vals = _asymmetric_scalar_field(lats, g_lons)
    da_ref = xr.DataArray(
        ref_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": g_lons},
    )

    in_lons = input_origin + np.arange(nlon, dtype=np.float64) * dlon
    if descending_input:
        in_lons = in_lons[::-1].copy()
    in_vals = _asymmetric_scalar_field(lats, in_lons)
    da_in = xr.DataArray(
        in_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": in_lons},
    )

    orient = _resolve_regular_grid_orient(da_in, ("latitude", "longitude"), src_grid)
    lon_2d = np.broadcast_to(in_lons[None, :], in_vals.shape)
    np.testing.assert_allclose(
        np.mod(orient.to_canonical(lon_2d)[0], 360.0),
        np.mod(g_lons, 360.0),
        rtol=0.0,
        atol=1e-12,
    )
    _assert_orient_roundtrip(orient, in_vals, ref_vals)

    ref_regrid = fp.regrid(
        da_ref, source_grid=src_grid, target_grid=tgt_grid, method="bilinear"
    )
    got_regrid = fp.regrid(
        da_in, source_grid=src_grid, target_grid=tgt_grid, method="bilinear"
    )
    np.testing.assert_allclose(
        got_regrid.values, ref_regrid.values, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("descending_input", [False, True])
@pytest.mark.parametrize(
    ("target_origin", "input_origin"),
    [(0.0, 0.0), (0.0, 90.0), (0.0, -180.0), (5.0, -85.0)],
)
def test_regular_ll_seam_drop_with_descending_target(
    descending_input: bool,
    target_origin: float,
    input_origin: float,
) -> None:
    """Seam-inclusive inputs stay aligned with descending target RegularLatLonGrid."""
    dlon = 45.0
    nlon = 8
    lats = np.array([60.0, 0.0, -60.0], dtype=np.float64)
    g_lons = (target_origin + np.arange(nlon, dtype=np.float64) * dlon)[::-1].copy()
    src_grid = RegularLatLonGrid(
        name="LL_DESC_SEAM",
        nlat=lats.size,
        nlon=nlon,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in g_lons),
    )

    ref_vals = _asymmetric_scalar_field(lats, g_lons)
    in_lons = input_origin + np.arange(nlon + 1, dtype=np.float64) * dlon
    if descending_input:
        in_lons = in_lons[::-1].copy()
    in_vals = _asymmetric_scalar_field(lats, in_lons)
    da_in = xr.DataArray(
        in_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": in_lons},
    )

    orient = _resolve_regular_grid_orient(da_in, ("latitude", "longitude"), src_grid)
    assert orient.drop_seam is True
    lon_2d = np.broadcast_to(in_lons[None, :], in_vals.shape)
    np.testing.assert_allclose(
        np.mod(orient.to_canonical(lon_2d)[0], 360.0),
        np.mod(g_lons, 360.0),
        rtol=0.0,
        atol=1e-12,
    )
    _assert_orient_roundtrip(orient, in_vals, ref_vals)


def test_regular_ll_no_longitude_roll_edge_cases() -> None:
    """No longitude roll is applied for missing coords, regional grids, mismatched nlon, or sub-step offsets."""
    lats = np.array([60.0, 0.0, -60.0], dtype=np.float64)

    # 1. src_lons is None against shifted/descending target grid
    g_desc_shift = RegularLatLonGrid(
        name="LL_DESC_SHIFT",
        nlat=3,
        nlon=8,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in np.arange(135.0, -181.0, -45.0)),
    )
    da_lat_only = xr.DataArray(
        np.ones((3, 8), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": lats[::-1]},
    )
    orient_lat_only = _resolve_regular_grid_orient(
        da_lat_only, ("latitude", "longitude"), g_desc_shift
    )
    assert orient_lat_only == RegularGridOrient(flip_lat=True)

    # 2. Regional target/source axis
    g_regional = RegularLatLonGrid(
        name="LL_REGIONAL",
        nlat=3,
        nlon=4,
        latitudes=tuple(float(x) for x in lats),
        longitudes=(10.0, 20.0, 30.0, 40.0),
    )
    da_regional = xr.DataArray(
        np.ones((3, 4), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={
            "latitude": lats,
            "longitude": np.array([20.0, 30.0, 40.0, 50.0], dtype=np.float64),
        },
    )
    assert _resolve_regular_grid_orient(
        da_regional, ("latitude", "longitude"), g_regional
    ).is_identity

    # 3. Mismatched nlon between source and target
    g_nlon8 = RegularLatLonGrid(
        name="LL_N8",
        nlat=3,
        nlon=8,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in np.arange(0.0, 360.0, 45.0)),
    )
    da_nlon12 = xr.DataArray(
        np.ones((3, 12), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={
            "latitude": lats,
            "longitude": np.arange(-180.0, 180.0, 30.0, dtype=np.float64),
        },
    )
    assert (
        _resolve_regular_grid_orient(
            da_nlon12, ("latitude", "longitude"), g_nlon8
        ).lon_shift
        == 0
    )

    # 4. Mismatched sub-step lattice ([0.5..359.5] vs [0.0..359.0], ascending and descending)
    g_int = RegularLatLonGrid(
        name="LL_INT_10",
        nlat=3,
        nlon=36,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in np.arange(0.0, 360.0, 10.0)),
    )
    da_half = xr.DataArray(
        np.ones((3, 36), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={
            "latitude": lats,
            "longitude": np.arange(5.0, 360.0, 10.0, dtype=np.float64),
        },
    )
    assert _resolve_regular_grid_orient(
        da_half, ("latitude", "longitude"), g_int
    ).is_identity

    g_int_desc = RegularLatLonGrid(
        name="LL_INT_DESC_10",
        nlat=3,
        nlon=36,
        latitudes=tuple(float(x) for x in lats),
        longitudes=tuple(float(x) for x in np.arange(350.0, -1.0, -10.0)),
    )
    da_half_desc = xr.DataArray(
        np.ones((3, 36), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={
            "latitude": lats,
            "longitude": np.arange(355.0, 0.0, -10.0, dtype=np.float64),
        },
    )
    assert _resolve_regular_grid_orient(
        da_half_desc, ("latitude", "longitude"), g_int_desc
    ).is_identity

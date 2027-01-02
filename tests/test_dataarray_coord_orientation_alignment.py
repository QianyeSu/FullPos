"""Regression tests for unified DataArray coordinate and orientation alignment."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._grid_utils import (
    RegularGridOrient,
    apply_regular_orient_forward,
    apply_regular_orient_inverse,
    resolve_regular_grid_orient,
)
from fullpos.grids import (
    GaussianGrid,
    RegularLatLonGrid,
    gaussian_latitudes,
    parse_grid,
)
from fullpos.interpolation._grid_utils import _gaussian_latitudes_ecmwf_ro
from fullpos.interpolation.xarray import regrid_data_array
from fullpos.surface import masked_regrid_values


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
    lats = np.asarray(gaussian_latitudes(grid.nlat), dtype=np.float64)
    lons = np.linspace(0.0, 360.0, grid.work_nlon, endpoint=False, dtype=np.float64)
    return lats, lons


def _reorient_da(
    obj: xr.DataArray,
    *,
    asc_lat: bool = False,
    lon_180: bool = False,
) -> xr.DataArray:
    """Return a copy of ``obj`` re-ordered to ascending latitude and/or [-180, 180) longitude."""
    out = obj
    if asc_lat:
        out = out.isel(latitude=slice(None, None, -1))
    if lon_180:
        nlon = out.sizes["longitude"]
        half = nlon // 2
        out = out.roll(longitude=half, roll_coords=True)
        lons = np.asarray(out.coords["longitude"].values, dtype=np.float64)
        lons = ((lons + 180.0) % 360.0) - 180.0
        out = out.assign_coords(longitude=lons)
    return out


def _align_to_canonical(
    obj: xr.DataArray,
    *,
    asc_lat: bool = False,
    lon_180: bool = False,
) -> xr.DataArray:
    """Invert ``_reorient_da`` so output values can be compared directly against canonical reference."""
    out = obj
    if lon_180:
        nlon = out.sizes["longitude"]
        half = nlon // 2
        out = out.roll(longitude=-half, roll_coords=True)
        lons = np.asarray(out.coords["longitude"].values, dtype=np.float64) % 360.0
        out = out.assign_coords(longitude=lons)
    if asc_lat:
        out = out.isel(latitude=slice(None, None, -1))
    return out


def _assert_same_coords(actual: xr.DataArray, expected: xr.DataArray) -> None:
    np.testing.assert_allclose(
        actual.coords["latitude"].values, expected.coords["latitude"].values
    )
    np.testing.assert_allclose(
        actual.coords["longitude"].values, expected.coords["longitude"].values
    )


def _sample_scalar_f16() -> xr.DataArray:
    lats, lons = _f16_canonical_coords()
    lat2d = np.deg2rad(lats)[:, None]
    lon2d = np.deg2rad(lons)[None, :]
    # Asymmetric in both latitude (hemispheric) and longitude (cos/sin)
    data = (
        np.sin(lat2d)
        + 0.7 * np.cos(lat2d) * np.cos(lon2d)
        + 0.4 * np.sin(2.0 * lat2d) * np.sin(lon2d)
    )
    return xr.DataArray(
        data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="field",
    )


def _sample_wind_f16() -> tuple[xr.DataArray, xr.DataArray]:
    lats, lons = _f16_canonical_coords()
    lat2d = np.deg2rad(lats)[:, None]
    lon2d = np.deg2rad(lons)[None, :]
    # Smooth vector field with non-zero divergence and vorticity
    u_data = 10.0 * np.cos(lat2d) * (1.0 + 0.3 * np.sin(lon2d))
    v_data = 5.0 * np.cos(lat2d) * np.sin(lat2d) * (1.0 + 0.4 * np.cos(lon2d))
    u = xr.DataArray(
        u_data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="u",
    )
    v = xr.DataArray(
        v_data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="v",
    )
    return u, v


# ---------------------------------------------------------------------------
# 1. Shared regular-grid orientation helper unit tests
# ---------------------------------------------------------------------------


def test_regular_grid_orient_zero_copy_and_roundtrip() -> None:
    grid = parse_grid("F16")
    da_canon = _sample_scalar_f16()
    orient_canon = resolve_regular_grid_orient(
        da_canon, ("latitude", "longitude"), grid
    )
    assert orient_canon.is_canonical
    arr = da_canon.values
    assert apply_regular_orient_forward(arr, orient_canon) is arr
    assert apply_regular_orient_inverse(arr, orient_canon) is arr

    # Test combined flip_lat + flip_lon + drop_seam + lon_shift roundtrip
    rng = np.random.default_rng(42)
    base = rng.standard_normal((2, 8, 16))
    seam = np.concatenate([base, base[..., :, :1]], axis=-1)
    orient_all = RegularGridOrient(
        flip_lat=True, flip_lon=True, drop_seam=True, lon_shift=5
    )
    fwd = apply_regular_orient_forward(seam, orient_all)
    assert fwd.shape == (2, 8, 16)
    inv = apply_regular_orient_inverse(fwd, orient_all)
    assert inv.shape == seam.shape
    np.testing.assert_array_equal(inv, seam)


# ---------------------------------------------------------------------------
# 2. Potential vorticity & _auto_coriolis (_vertical/diagnostics.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asc_lat", "lon_180"),
    [(True, False), (False, True), (True, True)],
)
def test_diagnose_potential_vorticity_orientation(asc_lat: bool, lon_180: bool) -> None:
    lats, lons = _f16_canonical_coords()
    nlev = 5
    ak = np.array([0.0, 2000.0, 5000.0, 4000.0, 1000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.1, 0.35, 0.7, 1.0], dtype=np.float64)
    levels = np.arange(1, nlev + 1, dtype=np.int64)

    lat2d = np.deg2rad(lats)[:, None]
    lon2d = np.deg2rad(lons)[None, :]
    # Solid-body + wave wind and statically stable temperature profile
    t_prof = np.linspace(215.0, 290.0, nlev)[:, None, None]
    t_data = t_prof + 4.0 * np.cos(lat2d)[None, :, :] * np.cos(lon2d)[None, :, :]
    u_data = np.broadcast_to(
        15.0 * np.cos(lat2d)[None, :, :] * (1.0 + 0.1 * np.sin(lon2d)[None, :, :]),
        (nlev, len(lats), len(lons)),
    ).copy()
    v_data = np.broadcast_to(
        3.0
        * np.cos(lat2d)[None, :, :]
        * np.sin(lat2d)[None, :, :]
        * np.cos(lon2d)[None, :, :],
        (nlev, len(lats), len(lons)),
    ).copy()
    sp_data = 101325.0 + 500.0 * np.sin(lat2d) * np.cos(lon2d)

    coords_3d = {"hybrid": levels, "latitude": lats, "longitude": lons}
    coords_2d = {"latitude": lats, "longitude": lons}
    u_ref = xr.DataArray(
        u_data, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    v_ref = xr.DataArray(
        v_data, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    t_ref = xr.DataArray(
        t_data, dims=("hybrid", "latitude", "longitude"), coords=coords_3d
    )
    sp_ref = xr.DataArray(sp_data, dims=("latitude", "longitude"), coords=coords_2d)
    q_ref = xr.zeros_like(t_ref)

    ref_diag = fp.diagnose_potential_vorticity(
        u=u_ref,
        v=v_ref,
        temperature=t_ref,
        surface_pressure=sp_ref,
        specific_humidity=q_ref,
        source_grid="F16",
        hybrid_coefficients=(ak, bk),
    )

    # Northern Hemisphere PV must be strictly positive in this stable atmosphere
    nh_ref = ref_diag.potential_vorticity.sel(
        latitude=ref_diag.potential_vorticity.latitude > 20.0
    )
    assert float(nh_ref.mean()) > 0.0

    u_in = _reorient_da(u_ref, asc_lat=asc_lat, lon_180=lon_180)
    v_in = _reorient_da(v_ref, asc_lat=asc_lat, lon_180=lon_180)
    t_in = _reorient_da(t_ref, asc_lat=asc_lat, lon_180=lon_180)
    sp_in = _reorient_da(sp_ref, asc_lat=asc_lat, lon_180=lon_180)
    q_in = _reorient_da(q_ref, asc_lat=asc_lat, lon_180=lon_180)

    out_diag = fp.diagnose_potential_vorticity(
        u=u_in,
        v=v_in,
        temperature=t_in,
        surface_pressure=sp_in,
        specific_humidity=q_in,
        source_grid="F16",
        hybrid_coefficients=(ak, bk),
    )
    _assert_same_coords(out_diag.potential_vorticity, t_in)
    _assert_same_coords(out_diag.potential_temperature, t_in)

    pv_aligned = _align_to_canonical(
        out_diag.potential_vorticity, asc_lat=asc_lat, lon_180=lon_180
    )
    theta_aligned = _align_to_canonical(
        out_diag.potential_temperature, asc_lat=asc_lat, lon_180=lon_180
    )
    np.testing.assert_allclose(
        pv_aligned.values, ref_diag.potential_vorticity.values, rtol=1e-11, atol=1e-14
    )
    np.testing.assert_allclose(
        theta_aligned.values,
        ref_diag.potential_temperature.values,
        rtol=1e-12,
        atol=1e-12,
    )


def test_diagnose_potential_vorticity_mismatched_coords_raises() -> None:
    lats, lons = _f16_canonical_coords()
    nlev = 4
    ak = np.array([0.0, 2000.0, 4000.0, 1000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    levels = np.arange(1, nlev + 1, dtype=np.int64)
    coords_3d = {"hybrid": levels, "latitude": lats, "longitude": lons}
    coords_2d = {"latitude": lats, "longitude": lons}

    u = xr.DataArray(
        np.ones((nlev, len(lats), len(lons))),
        dims=("hybrid", "latitude", "longitude"),
        coords=coords_3d,
    )
    v = xr.DataArray(
        np.zeros((nlev, len(lats), len(lons))),
        dims=("hybrid", "latitude", "longitude"),
        coords=coords_3d,
    )
    t = xr.DataArray(
        np.full((nlev, len(lats), len(lons)), 260.0),
        dims=("hybrid", "latitude", "longitude"),
        coords=coords_3d,
    )
    sp = xr.DataArray(
        np.full((len(lats), len(lons)), 101325.0),
        dims=("latitude", "longitude"),
        coords=coords_2d,
    )
    q = xr.zeros_like(t)

    # Mismatched u vs v
    with pytest.raises(ValueError, match="coordinate"):
        fp.diagnose_potential_vorticity(
            u=u,
            v=_reorient_da(v, asc_lat=True),
            temperature=t,
            surface_pressure=sp,
            specific_humidity=q,
            source_grid="F16",
            hybrid_coefficients=(ak, bk),
        )

    # Mismatched surface_pressure (including with extra leading dim on u/v/t)
    u4 = u.expand_dims(time=[0, 1])
    v4 = v.expand_dims(time=[0, 1])
    t4 = t.expand_dims(time=[0, 1])
    q4 = q.expand_dims(time=[0, 1])
    with pytest.raises(ValueError, match="coordinate"):
        fp.diagnose_potential_vorticity(
            u=u4,
            v=v4,
            temperature=t4,
            surface_pressure=_reorient_da(sp, asc_lat=True),
            specific_humidity=q4,
            source_grid="F16",
            hybrid_coefficients=(ak, bk),
        )


# ---------------------------------------------------------------------------
# 3. Nabla differential operators (operators.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asc_lat", "lon_180"),
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("use_dask", [False, True])
def test_nabla_operators_orientation(
    asc_lat: bool, lon_180: bool, use_dask: bool
) -> None:
    u_ref, v_ref = _sample_wind_f16()
    f_ref = _sample_scalar_f16()
    # Add leading batch dim to test multi-chunk Dask laziness
    u_ref = xr.concat([u_ref, 1.5 * u_ref], dim="level")
    v_ref = xr.concat([v_ref, 0.8 * v_ref], dim="level")
    f_ref = xr.concat([f_ref, 2.0 * f_ref], dim="level")

    div_ref = fp.nabla_divergence(u_ref, v_ref, grid="F16")
    curl_ref = fp.nabla_curl(u_ref, v_ref, grid="F16")
    gx_ref, gy_ref = fp.nabla_gradient(f_ref, grid="F16")
    lap_ref = fp.nabla_laplacian(f_ref, grid="F16")

    u_in = _reorient_da(u_ref, asc_lat=asc_lat, lon_180=lon_180)
    v_in = _reorient_da(v_ref, asc_lat=asc_lat, lon_180=lon_180)
    f_in = _reorient_da(f_ref, asc_lat=asc_lat, lon_180=lon_180)
    if use_dask:
        u_in = u_in.chunk({"level": 1})
        v_in = v_in.chunk({"level": 1})
        f_in = f_in.chunk({"level": 1})

    div_out = fp.nabla_divergence(u_in, v_in, grid="F16")
    curl_out = fp.nabla_curl(u_in, v_in, grid="F16")
    gx_out, gy_out = fp.nabla_gradient(f_in, grid="F16")
    lap_out = fp.nabla_laplacian(f_in, grid="F16")

    if use_dask:
        assert isinstance(div_out.data, da.Array)
        assert isinstance(curl_out.data, da.Array)
        assert isinstance(gx_out.data, da.Array)
        assert isinstance(gy_out.data, da.Array)
        assert isinstance(lap_out.data, da.Array)
        div_out = div_out.compute()
        curl_out = curl_out.compute()
        gx_out = gx_out.compute()
        gy_out = gy_out.compute()
        lap_out = lap_out.compute()

    for out, ref in (
        (div_out, div_ref),
        (curl_out, curl_ref),
        (gx_out, gx_ref),
        (gy_out, gy_ref),
        (lap_out, lap_ref),
    ):
        _assert_same_coords(out, u_in)
        aligned = _align_to_canonical(out, asc_lat=asc_lat, lon_180=lon_180)
        np.testing.assert_allclose(aligned.values, ref.values, rtol=1e-11, atol=1e-13)


def test_nabla_mismatched_uv_raises() -> None:
    u_ref, v_ref = _sample_wind_f16()
    with pytest.raises(ValueError, match="coordinate"):
        fp.nabla_divergence(u_ref, _reorient_da(v_ref, asc_lat=True), grid="F16")
    with pytest.raises(ValueError, match="coordinate"):
        fp.nabla_curl(u_ref, _reorient_da(v_ref, lon_180=True), grid="F16")


# ---------------------------------------------------------------------------
# 4. Mass correction & spectral flux divergence (mass_correction.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asc_lat", "lon_180"),
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("use_dask", [False, True])
def test_mass_correction_and_flux_div_orientation(
    asc_lat: bool, lon_180: bool, use_dask: bool
) -> None:
    u_ref, v_ref = _sample_wind_f16()
    f_ref = _sample_scalar_f16()
    u_ref = xr.concat([u_ref, 1.2 * u_ref], dim="time")
    v_ref = xr.concat([v_ref, 0.9 * v_ref], dim="time")
    f_ref = xr.concat([f_ref, 0.5 * f_ref], dim="time")

    fdiv_ref = fp.spectral_flux_divergence(u_ref, v_ref, grid="F16")
    pois_ref = fp.solve_spherical_poisson(f_ref, grid="F16")

    u_in = _reorient_da(u_ref, asc_lat=asc_lat, lon_180=lon_180)
    v_in = _reorient_da(v_ref, asc_lat=asc_lat, lon_180=lon_180)
    f_in = _reorient_da(f_ref, asc_lat=asc_lat, lon_180=lon_180)
    if use_dask:
        u_in = u_in.chunk({"time": 1})
        v_in = v_in.chunk({"time": 1})
        f_in = f_in.chunk({"time": 1})

    fdiv_out = fp.spectral_flux_divergence(u_in, v_in, grid="F16")
    pois_out = fp.solve_spherical_poisson(f_in, grid="F16")

    if use_dask:
        assert isinstance(fdiv_out.data, da.Array)
        assert isinstance(pois_out["chi"].data, da.Array)
        fdiv_out = fdiv_out.compute()
        pois_out = {k: v.compute() for k, v in pois_out.items()}

    _assert_same_coords(fdiv_out, u_in)
    np.testing.assert_allclose(
        _align_to_canonical(fdiv_out, asc_lat=asc_lat, lon_180=lon_180).values,
        fdiv_ref.values,
        rtol=1e-11,
        atol=1e-13,
    )
    _assert_same_coords(pois_out["chi"], f_in)
    np.testing.assert_allclose(
        _align_to_canonical(pois_out["chi"], asc_lat=asc_lat, lon_180=lon_180).values,
        pois_ref["chi"].values,
        rtol=1e-11,
        atol=1e-13,
    )


def test_spectral_flux_divergence_mismatched_coords_raises() -> None:
    u_ref, v_ref = _sample_wind_f16()
    with pytest.raises(ValueError, match="coordinate"):
        fp.spectral_flux_divergence(
            u_ref, _reorient_da(v_ref, asc_lat=True), grid="F16"
        )
    with pytest.raises(ValueError, match="coordinate"):
        fp.spectral_flux_divergence(
            u_ref, _reorient_da(v_ref, lon_180=True), grid="F16"
        )


# ---------------------------------------------------------------------------
# 5. Continuity vertical velocity (_vertical/vertical_velocity.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asc_lat", "lon_180"),
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("stream_chunks", [None, {"level": 2}])
def test_vertical_velocity_orientation(
    asc_lat: bool, lon_180: bool, stream_chunks: dict[str, int] | None
) -> None:
    u2d, v2d = _sample_wind_f16()
    pressures = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    scale = xr.DataArray(
        np.array([0.5, 1.0, 1.5, 0.8]), dims=("level",), coords={"level": pressures}
    )
    u_ref = (u2d * scale).transpose("level", "latitude", "longitude")
    v_ref = (v2d * scale).transpose("level", "latitude", "longitude")

    omega_ref = fp.vertical_velocity(
        u=u_ref, v=v_ref, grid="F16", pressure=pressures, vertical_dim="level"
    )

    u_in = _reorient_da(u_ref, asc_lat=asc_lat, lon_180=lon_180)
    v_in = _reorient_da(v_ref, asc_lat=asc_lat, lon_180=lon_180)
    omega_out = fp.vertical_velocity(
        u=u_in,
        v=v_in,
        grid="F16",
        pressure=pressures,
        vertical_dim="level",
        chunks=stream_chunks,
    )

    _assert_same_coords(omega_out, u_in)
    aligned = _align_to_canonical(omega_out, asc_lat=asc_lat, lon_180=lon_180)
    np.testing.assert_allclose(aligned.values, omega_ref.values, rtol=1e-11, atol=1e-12)


def test_vertical_velocity_mismatched_coords_raises() -> None:
    u2d, v2d = _sample_wind_f16()
    pressures = np.array([30000.0, 70000.0, 100000.0], dtype=np.float64)
    scale = xr.DataArray(
        np.array([0.5, 1.0, 1.5]), dims=("level",), coords={"level": pressures}
    )
    u_ref = (u2d * scale).transpose("level", "latitude", "longitude")
    v_ref = (v2d * scale).transpose("level", "latitude", "longitude")

    with pytest.raises(ValueError, match="coordinate"):
        fp.vertical_velocity(
            u=u_ref,
            v=_reorient_da(v_ref, asc_lat=True),
            grid="F16",
            pressure=pressures,
            vertical_dim="level",
        )

    # Mismatched surface_pressure in hybrid mode
    ak = np.array([0.0, 2000.0, 1000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    sp = xr.DataArray(
        np.full(u2d.shape, 101325.0),
        dims=("latitude", "longitude"),
        coords=u2d.coords,
    )
    with pytest.raises(ValueError, match="coordinate"):
        fp.vertical_velocity(
            u=u_ref,
            v=v_ref,
            grid="F16",
            hybrid_coefficients=(ak, bk),
            surface_pressure=_reorient_da(sp, asc_lat=True),
            vertical_dim="level",
        )


# ---------------------------------------------------------------------------
# 6. Spectral filters (filters/spectral.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asc_lat", "lon_180"),
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("use_dask", [False, True])
def test_spectral_filter_orientation(
    asc_lat: bool, lon_180: bool, use_dask: bool
) -> None:
    f_ref = _sample_scalar_f16()
    f_ref = xr.concat([f_ref, 1.3 * f_ref], dim="level")

    filt_ref = fp.spectral_filter(f_ref, grid="F16", ntrunc=10)
    lvl_ref = fp.level_specific_spectral_filter(
        f_ref,
        grid="F16",
        cutoffs=[8, 12],
        filter_kind="gaussian",
        level_axis="level",
    )

    f_in = _reorient_da(f_ref, asc_lat=asc_lat, lon_180=lon_180)
    if use_dask:
        f_in = f_in.chunk({"level": 1})

    filt_out = fp.spectral_filter(f_in, grid="F16", ntrunc=10)
    lvl_out = fp.level_specific_spectral_filter(
        f_in,
        grid="F16",
        cutoffs=[8, 12],
        filter_kind="gaussian",
        level_axis="level",
    )

    if use_dask:
        assert isinstance(filt_out.data, da.Array)
        assert isinstance(lvl_out.data, da.Array)
        filt_out = filt_out.compute()
        lvl_out = lvl_out.compute()

    _assert_same_coords(filt_out, f_in)
    np.testing.assert_allclose(
        _align_to_canonical(filt_out, asc_lat=asc_lat, lon_180=lon_180).values,
        filt_ref.values,
        rtol=1e-11,
        atol=1e-12,
    )
    _assert_same_coords(lvl_out, f_in)
    np.testing.assert_allclose(
        _align_to_canonical(lvl_out, asc_lat=asc_lat, lon_180=lon_180).values,
        lvl_ref.values,
        rtol=1e-11,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 7. Schmidt transforms (schmidt.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asc_lat", "lon_180"),
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("use_dask", [False, True])
def test_schmidt_orientation_same_grid_and_stretched(
    asc_lat: bool, lon_180: bool, use_dask: bool
) -> None:
    f_ref = xr.concat([_sample_scalar_f16(), 1.2 * _sample_scalar_f16()], dim="level")
    u2d, v2d = _sample_wind_f16()
    u_ref = xr.concat([u2d, 0.9 * u2d], dim="level")
    v_ref = xr.concat([v2d, 1.1 * v2d], dim="level")

    # Canonical references
    same_ref = fp.schmidt_spectral_regrid(f_ref, source_grid="F16", target_grid="F16")
    stretch_ref = fp.schmidt_spectral_regrid(
        f_ref, source_grid="F16", target_grid="F16", tgt_rstret=2.0
    )
    vec_same_ref = fp.schmidt_spectral_regrid_vector(
        u_ref, v_ref, source_grid="F16", target_grid="F16"
    )
    vec_stretch_ref = fp.schmidt_spectral_regrid_vector(
        u_ref, v_ref, source_grid="F16", target_grid="F16", tgt_rstret=2.0
    )
    fit_ref = fp.schmidt_spectral_fit(f_ref, grid="F16")
    rot_ref = fp.schmidt_rotate_winds(
        u_ref, v_ref, grid="F16", rstret=2.0, lon_p=20.0, lat_p=60.0
    )

    f_in = _reorient_da(f_ref, asc_lat=asc_lat, lon_180=lon_180)
    u_in = _reorient_da(u_ref, asc_lat=asc_lat, lon_180=lon_180)
    v_in = _reorient_da(v_ref, asc_lat=asc_lat, lon_180=lon_180)
    if use_dask:
        f_in = f_in.chunk({"level": 1})
        u_in = u_in.chunk({"level": 1})
        v_in = v_in.chunk({"level": 1})

    same_out = fp.schmidt_spectral_regrid(f_in, source_grid="F16", target_grid="F16")
    stretch_out = fp.schmidt_spectral_regrid(
        f_in, source_grid="F16", target_grid="F16", tgt_rstret=2.0
    )
    vec_same_out = fp.schmidt_spectral_regrid_vector(
        u_in, v_in, source_grid="F16", target_grid="F16"
    )
    vec_stretch_out = fp.schmidt_spectral_regrid_vector(
        u_in, v_in, source_grid="F16", target_grid="F16", tgt_rstret=2.0
    )
    fit_out = fp.schmidt_spectral_fit(f_in, grid="F16")
    rot_out = fp.schmidt_rotate_winds(
        u_in, v_in, grid="F16", rstret=2.0, lon_p=20.0, lat_p=60.0
    )

    if use_dask:
        assert isinstance(same_out.data, da.Array)
        assert isinstance(stretch_out.data, da.Array)
        assert isinstance(vec_same_out[0].data, da.Array)
        assert isinstance(vec_stretch_out[0].data, da.Array)
        assert isinstance(fit_out.data, da.Array)
        assert isinstance(rot_out[0].data, da.Array)
        same_out = same_out.compute()
        stretch_out = stretch_out.compute()
        vec_same_out = (vec_same_out[0].compute(), vec_same_out[1].compute())
        vec_stretch_out = (vec_stretch_out[0].compute(), vec_stretch_out[1].compute())
        fit_out = fit_out.compute()
        rot_out = (rot_out[0].compute(), rot_out[1].compute())

    # Same-grid outputs preserve input orientation and coordinates
    _assert_same_coords(same_out, f_in)
    np.testing.assert_allclose(
        _align_to_canonical(same_out, asc_lat=asc_lat, lon_180=lon_180).values,
        same_ref.values,
        rtol=1e-11,
        atol=1e-12,
    )
    for out_c, ref_c in zip(vec_same_out, vec_same_ref, strict=True):
        _assert_same_coords(out_c, u_in)
        np.testing.assert_allclose(
            _align_to_canonical(out_c, asc_lat=asc_lat, lon_180=lon_180).values,
            ref_c.values,
            rtol=1e-11,
            atol=1e-12,
        )
    for out_r, ref_r in zip(rot_out, rot_ref, strict=True):
        _assert_same_coords(out_r, u_in)
        np.testing.assert_allclose(
            _align_to_canonical(out_r, asc_lat=asc_lat, lon_180=lon_180).values,
            ref_r.values,
            rtol=1e-11,
            atol=1e-12,
        )

    # Stretched outputs keep canonical target coordinates and match canonical values directly
    _assert_same_coords(stretch_out, stretch_ref)
    np.testing.assert_allclose(
        stretch_out.values, stretch_ref.values, rtol=1e-11, atol=1e-12
    )
    for out_s, ref_s in zip(vec_stretch_out, vec_stretch_ref, strict=True):
        _assert_same_coords(out_s, ref_s)
        np.testing.assert_allclose(out_s.values, ref_s.values, rtol=1e-11, atol=1e-12)

    # Spectral fit produces identical spectral coefficients
    np.testing.assert_allclose(fit_out.values, fit_ref.values, rtol=1e-11, atol=1e-12)


def test_schmidt_mismatched_uv_raises() -> None:
    u_ref, v_ref = _sample_wind_f16()
    with pytest.raises(ValueError, match="coordinate"):
        fp.schmidt_spectral_regrid_vector(
            u_ref,
            _reorient_da(v_ref, asc_lat=True),
            source_grid="F16",
            target_grid="F16",
        )
    with pytest.raises(ValueError, match="coordinate"):
        fp.schmidt_rotate_winds(
            u_ref,
            _reorient_da(v_ref, lon_180=True),
            grid="F16",
            rstret=1.5,
        )

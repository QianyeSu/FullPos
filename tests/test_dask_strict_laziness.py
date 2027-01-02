from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._xarray_compat import is_dask_array, is_dask_xarray
from fullpos.grids import GaussianGrid, parse_grid
from fullpos.surface import masked_regrid_data_array, masked_regrid_values


class _ComputeCounter:
    """Dask callback + delayed producer tracker verifying zero eager computes during graph build."""

    def __init__(self) -> None:
        from dask.callbacks import Callback

        self.scheduler_starts = 0
        self.producer_calls = 0

        counter = self

        class _Cb(Callback):
            def _start(self, dsk):
                counter.scheduler_starts += 1

        self._cb = _Cb()

    def __enter__(self) -> _ComputeCounter:
        self._cb.__enter__()
        return self

    def __exit__(self, *args) -> None:
        self._cb.__exit__(*args)

    def make_dask_array(self, arr: np.ndarray, chunks) -> object:
        import dask
        import dask.array as da

        arr_np = np.asarray(arr)

        def _produce() -> np.ndarray:
            self.producer_calls += 1
            return arr_np.copy()

        d_arr = da.from_delayed(
            dask.delayed(_produce)(),
            shape=arr_np.shape,
            dtype=arr_np.dtype,
        )
        return d_arr.rechunk(chunks) if chunks is not None else d_arr


def test_ocean_vertical_interpolate_positive_auto_and_coords_strictly_lazy() -> None:
    dask_da = pytest.importorskip("dask.array")
    rng = np.random.default_rng(101)
    nt, nz, ny, nx = 2, 12, 4, 5
    vals_np = rng.normal(15.0, 2.0, size=(nt, nz, ny, nx))
    src_z_down = np.broadcast_to(
        np.linspace(5.0, 550.0, nz, dtype=np.float64)[None, :, None, None],
        (nt, nz, ny, nx),
    ).copy()
    src_z_up = -src_z_down
    dst_z_1d_down = np.array([10.0, 100.0, 300.0, 500.0], dtype=np.float64)
    dst_z_1d_up = -dst_z_1d_down

    for positive_arg, src_z_np, dst_z_np in (
        ("auto", src_z_down, dst_z_1d_down),
        ("auto", src_z_up, dst_z_1d_up),
        ("down", src_z_down, dst_z_1d_down),
        ("up", src_z_up, dst_z_1d_up),
    ):
        eager = fp.ocean_vertical_interpolate(
            xr.DataArray(vals_np, dims=("time", "z", "y", "x")),
            source_depth=xr.DataArray(src_z_np, dims=("time", "z", "y", "x")),
            target_depth=dst_z_np,
            positive=positive_arg,
            method="linear",
        )

        counter = _ComputeCounter()
        with counter:
            v_d = xr.DataArray(
                counter.make_dask_array(vals_np, chunks=(1, 4, 2, 5)),
                dims=("time", "z", "y", "x"),
            )
            sz_d = xr.DataArray(
                counter.make_dask_array(src_z_np, chunks=(1, 4, 2, 5)),
                dims=("time", "z", "y", "x"),
            )
            dz_d = counter.make_dask_array(dst_z_np, chunks=(2,))
            lazy_out = fp.ocean_vertical_interpolate(
                v_d,
                source_depth=sz_d,
                target_depth=dz_d,
                positive=positive_arg,
                method="linear",
            )
            assert is_dask_xarray(lazy_out)
            assert counter.scheduler_starts == 0
            assert counter.producer_calls == 0
            res = lazy_out.compute()
            assert counter.scheduler_starts == 1
            assert counter.producer_calls >= 3

        np.testing.assert_allclose(
            res.values, eager.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Also verify large multi-D source_depth (> 65536 elements) uses lazy map_blocks minmax path.
    large_z = np.broadcast_to(
        np.linspace(5.0, 200.0, 16, dtype=np.float64)[:, None, None], (16, 64, 65)
    ).copy()
    large_v = np.ones((16, 64, 65), dtype=np.float64) * 10.0
    counter_lg = _ComputeCounter()
    with counter_lg:
        v_lg = xr.DataArray(
            dask_da.from_array(large_v, chunks=(4, 32, 65)), dims=("z", "y", "x")
        )
        z_lg = xr.DataArray(
            counter_lg.make_dask_array(large_z, chunks=(4, 32, 65)),
            dims=("z", "y", "x"),
        )
        out_lg = fp.ocean_vertical_interpolate(
            v_lg,
            source_depth=z_lg,
            target_depth=np.array([25.0, 100.0]),
            positive="auto",
            method="linear",
        )
        assert is_dask_xarray(out_lg)
        assert counter_lg.scheduler_starts == 0
        assert counter_lg.producer_calls == 0
    np.testing.assert_allclose(out_lg.compute().values, 10.0, rtol=1e-12, atol=1e-12)


def test_ocean_conservative_and_nonstreaming_dask_aux_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(102)
    nt, nz, ny, nx = 2, 8, 3, 4
    vals_np = rng.normal(20.0, 1.5, size=(nt, nz, ny, nx))
    src_th_np = np.full((nt, nz, ny, nx), 25.0, dtype=np.float64)
    dst_th_3d = np.full((nt, 4, ny, nx), 50.0, dtype=np.float64)
    src_z_1d = np.linspace(12.5, 187.5, nz, dtype=np.float64)
    dst_z_3d = np.broadcast_to(
        np.linspace(25.0, 175.0, 4, dtype=np.float64)[None, :, None, None],
        (nt, 4, ny, nx),
    ).copy()

    # 1. Conservative streaming with 3D Dask target_thickness + source_thickness + positive="auto"
    eager_cons = fp.ocean_vertical_interpolate(
        xr.DataArray(vals_np, dims=("time", "z", "y", "x")),
        source_thickness=xr.DataArray(src_th_np, dims=("time", "z", "y", "x")),
        target_thickness=xr.DataArray(dst_th_3d, dims=("time", "z", "y", "x")),
        positive="auto",
        method="conservative",
    )
    counter = _ComputeCounter()
    with counter:
        v_d = xr.DataArray(
            counter.make_dask_array(vals_np, chunks=(1, 4, 3, 4)),
            dims=("time", "z", "y", "x"),
        )
        sth_d = xr.DataArray(
            counter.make_dask_array(src_th_np, chunks=(1, 4, 3, 4)),
            dims=("time", "z", "y", "x"),
        )
        dth_d = xr.DataArray(
            counter.make_dask_array(dst_th_3d, chunks=(1, 2, 3, 4)),
            dims=("time", "z", "y", "x"),
        )
        lazy_cons = fp.ocean_vertical_interpolate(
            v_d,
            source_thickness=sth_d,
            target_thickness=dth_d,
            positive="auto",
            method="conservative",
        )
        assert is_dask_xarray(lazy_cons)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0

    np.testing.assert_allclose(
        lazy_cons.compute().values,
        eager_cons.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # 2. Conservative streaming with 1D Dask source_depth + 3D Dask target_depth
    eager_cons_z = fp.ocean_vertical_interpolate(
        xr.DataArray(vals_np, dims=("time", "z", "y", "x")),
        source_depth=xr.DataArray(src_z_1d, dims=("z",)),
        target_depth=xr.DataArray(dst_z_3d, dims=("time", "z", "y", "x")),
        positive="auto",
        method="conservative",
    )
    counter2 = _ComputeCounter()
    with counter2:
        v_d2 = xr.DataArray(
            counter2.make_dask_array(vals_np, chunks=(1, 4, 3, 4)),
            dims=("time", "z", "y", "x"),
        )
        sz_1d_d = xr.DataArray(
            counter2.make_dask_array(src_z_1d, chunks=(4,)), dims=("z",)
        )
        dz_3d_d = xr.DataArray(
            counter2.make_dask_array(dst_z_3d, chunks=(1, 2, 3, 4)),
            dims=("time", "z", "y", "x"),
        )
        lazy_cons_z = fp.ocean_vertical_interpolate(
            v_d2,
            source_depth=sz_1d_d,
            target_depth=dz_3d_d,
            positive="auto",
            method="conservative",
        )
        assert is_dask_xarray(lazy_cons_z)
        assert counter2.scheduler_starts == 0
        assert counter2.producer_calls == 0

    np.testing.assert_allclose(
        lazy_cons_z.compute().values,
        eager_cons_z.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # 3. Non-streaming lazy path (auto_stream=False) with 1D Dask v_data and 1D Dask density levels
    dens_np = np.broadcast_to(
        np.linspace(24.0, 27.5, nz, dtype=np.float64)[None, :, None, None],
        (nt, nz, ny, nx),
    ).copy()
    v_1d_np = np.linspace(10.0, 200.0, nz, dtype=np.float64)
    target_iso = np.array([25.0, 26.0, 27.0], dtype=np.float64)
    eager_iso = fp.ocean_vertical_interpolate(
        xr.DataArray(v_1d_np, dims=("z",)),
        target="isopycnal",
        density=xr.DataArray(dens_np, dims=("time", "z", "y", "x")),
        levels=target_iso,
        auto_stream=False,
    )
    counter3 = _ComputeCounter()
    with counter3:
        v1d_d = xr.DataArray(
            counter3.make_dask_array(v_1d_np, chunks=(4,)), dims=("z",)
        )
        dens_d = xr.DataArray(
            counter3.make_dask_array(dens_np, chunks=(1, 4, 3, 4)),
            dims=("time", "z", "y", "x"),
        )
        lazy_iso = fp.ocean_vertical_interpolate(
            v1d_d,
            target="isopycnal",
            density=dens_d,
            levels=target_iso,
            auto_stream=False,
        )
        assert is_dask_xarray(lazy_iso)
        assert counter3.scheduler_starts == 0
        assert counter3.producer_calls == 0

    np.testing.assert_allclose(
        lazy_iso.compute().values,
        eager_iso.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_regridder_lazy_2d_and_1d_dask_src_mask_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(103)
    src_grid = parse_grid("LL15.0")
    tgt_grid = parse_grid("LL30.0")
    assert isinstance(src_grid, fp.RegularLatLonGrid)
    assert isinstance(tgt_grid, fp.RegularLatLonGrid)
    vals_3d = rng.normal(280.0, 5.0, size=(4, src_grid.nlat, src_grid.nlon))
    mask_2d = np.ones((src_grid.nlat, src_grid.nlon), dtype=bool)
    mask_2d[:2, :] = False
    mask_1d = mask_2d.ravel()

    eager_rg = fp.Regridder(src_grid, tgt_grid, method="bilinear", src_mask=mask_2d)
    eager_out = eager_rg.regrid_values(vals_3d)

    # 1. Regridder.regrid_values with 2D Dask src_mask
    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(
            vals_3d, chunks=(2, src_grid.nlat, src_grid.nlon)
        )
        d_mask_2d = counter.make_dask_array(
            mask_2d, chunks=(src_grid.nlat // 2, src_grid.nlon)
        )
        lazy_rg = fp.Regridder(
            src_grid, tgt_grid, method="bilinear", src_mask=d_mask_2d
        )
        lazy_out = lazy_rg.regrid_values(d_vals)
        assert is_dask_array(lazy_out)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0

    np.testing.assert_allclose(
        lazy_out.compute(), eager_out, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    # 1 call for vals_3d producer + 1 call for static 2D mask producer (shared across both leading chunks)
    assert counter.producer_calls == 2

    # 2. Regridder.regrid_values with 1D Dask src_mask and no leading dims
    eager_2d = eager_rg.regrid_values(vals_3d[0])
    counter_1d = _ComputeCounter()
    with counter_1d:
        d_vals_2d = counter_1d.make_dask_array(
            vals_3d[0], chunks=(src_grid.nlat, src_grid.nlon)
        )
        d_mask_1d = counter_1d.make_dask_array(mask_1d, chunks=(mask_1d.size // 2,))
        lazy_rg_1d = fp.Regridder(
            src_grid, tgt_grid, method="bilinear", src_mask=d_mask_1d
        )
        lazy_out_2d = lazy_rg_1d.regrid_values(d_vals_2d)
        assert is_dask_array(lazy_out_2d)
        assert counter_1d.scheduler_starts == 0
        assert counter_1d.producer_calls == 0

    np.testing.assert_allclose(
        lazy_out_2d.compute(), eager_2d, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3. Regridder.regrid_data_array with 2D Dask src_mask (raw Dask array)
    da_eager = xr.DataArray(
        vals_3d,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(4),
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    eager_da_out = eager_rg.regrid_data_array(da_eager)
    counter_da = _ComputeCounter()
    with counter_da:
        d_da = xr.DataArray(
            counter_da.make_dask_array(
                vals_3d, chunks=(2, src_grid.nlat, src_grid.nlon)
            ),
            dims=("time", "latitude", "longitude"),
            coords=da_eager.coords,
        )
        d_m = counter_da.make_dask_array(
            mask_2d, chunks=(src_grid.nlat // 2, src_grid.nlon)
        )
        lazy_rg_da = fp.Regridder(src_grid, tgt_grid, method="bilinear", src_mask=d_m)
        lazy_da_out = lazy_rg_da.regrid_data_array(d_da)
        assert is_dask_xarray(lazy_da_out)
        assert counter_da.scheduler_starts == 0
        assert counter_da.producer_calls == 0

    np.testing.assert_allclose(
        lazy_da_out.compute().values,
        eager_da_out.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # 4. Regridder.apply_vector with 2D Dask src_mask
    u_3d = rng.normal(5.0, 2.0, size=(4, src_grid.nlat, src_grid.nlon))
    v_3d = rng.normal(-3.0, 2.0, size=(4, src_grid.nlat, src_grid.nlon))
    eu, ev = eager_rg.apply_vector(u_3d, v_3d, src_mask=mask_2d)
    counter_vec = _ComputeCounter()
    with counter_vec:
        du = counter_vec.make_dask_array(u_3d, chunks=(2, src_grid.nlat, src_grid.nlon))
        dv = counter_vec.make_dask_array(v_3d, chunks=(2, src_grid.nlat, src_grid.nlon))
        dm = counter_vec.make_dask_array(
            mask_2d, chunks=(src_grid.nlat // 2, src_grid.nlon)
        )
        lu, lv = eager_rg.apply_vector(du, dv, src_mask=dm)
        assert is_dask_array(lu) and is_dask_array(lv)
        assert counter_vec.scheduler_starts == 0
        assert counter_vec.producer_calls == 0

    np.testing.assert_allclose(lu.compute(), eu, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(lv.compute(), ev, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_rotate_vector_and_tensor_field_dask_factors_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(104)
    nt, ny, nx = 4, 6, 8
    u = rng.normal(size=(nt, ny, nx))
    v = rng.normal(size=(nt, ny, nx))
    txx = rng.normal(size=(nt, ny, nx))
    txy = rng.normal(size=(nt, ny, nx))
    tyy = rng.normal(size=(nt, ny, nx))
    angle = rng.uniform(-np.pi, np.pi, size=(ny, nx))
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    eu, ev = fp.rotate_vector_field(u, v, cos_a, sin_a)
    etxx, etxy, etyy = fp.rotate_tensor_field(txx, txy, tyy, cos_a, sin_a)

    # 1. Dask fields + Dask cos_alpha/sin_alpha
    counter = _ComputeCounter()
    with counter:
        du = counter.make_dask_array(u, chunks=(2, ny, nx))
        dv = counter.make_dask_array(v, chunks=(2, ny, nx))
        dc = counter.make_dask_array(cos_a, chunks=(ny // 2, nx))
        ds = counter.make_dask_array(sin_a, chunks=(ny // 2, nx))
        lu, lv = fp.rotate_vector_field(du, dv, dc, ds)
        assert is_dask_array(lu) and is_dask_array(lv)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0

        import dask

        ru, rv = dask.compute(lu, lv)
        assert counter.scheduler_starts == 1
        assert counter.producer_calls == 4

    np.testing.assert_allclose(ru, eu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rv, ev, rtol=1e-12, atol=1e-12)

    # 2. NumPy fields + Dask cos_alpha/sin_alpha (both vector and tensor stay lazy)
    counter2 = _ComputeCounter()
    with counter2:
        dc2 = counter2.make_dask_array(cos_a, chunks=(ny // 2, nx))
        ds2 = counter2.make_dask_array(sin_a, chunks=(ny // 2, nx))
        lu2, lv2 = fp.rotate_vector_field(u, v, dc2, ds2)
        lxx, lxy, lyy = fp.rotate_tensor_field(txx, txy, tyy, dc2, ds2)
        assert is_dask_array(lu2) and is_dask_array(lv2)
        assert is_dask_array(lxx) and is_dask_array(lxy) and is_dask_array(lyy)
        assert counter2.scheduler_starts == 0
        assert counter2.producer_calls == 0

    ru2, rv2, rxx, rxy, ryy = dask.compute(lu2, lv2, lxx, lxy, lyy)
    np.testing.assert_allclose(ru2, eu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rv2, ev, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rxx, etxx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rxy, etxy, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ryy, etyy, rtol=1e-12, atol=1e-12)


def test_masked_regrid_dask_target_mask_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(105)
    src_grid = parse_grid("LL15.0")
    tgt_grid = parse_grid("LL30.0")
    assert isinstance(src_grid, fp.RegularLatLonGrid)
    assert isinstance(tgt_grid, fp.RegularLatLonGrid)
    vals = rng.normal(290.0, 3.0, size=(4, src_grid.nlat, src_grid.nlon))
    src_mask = np.ones((src_grid.nlat, src_grid.nlon), dtype=bool)
    src_mask[0, :] = False
    tgt_mask = np.ones((tgt_grid.nlat, tgt_grid.nlon), dtype=bool)
    tgt_mask[-1, :] = False

    da_eager = xr.DataArray(
        vals,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(4),
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    sm_da_eager = xr.DataArray(src_mask, dims=("latitude", "longitude"))
    tm_da_eager = xr.DataArray(tgt_mask, dims=("latitude", "longitude"))
    eager_out = masked_regrid_data_array(
        da_eager,
        source_grid=src_grid,
        target_grid=tgt_grid,
        source_mask=sm_da_eager,
        target_mask=tm_da_eager,
        method="bilinear",
    )

    # 1. masked_regrid_data_array with Dask field + Dask target_mask (transposed dims)
    counter = _ComputeCounter()
    with counter:
        d_da = xr.DataArray(
            counter.make_dask_array(vals, chunks=(2, src_grid.nlat, src_grid.nlon)),
            dims=("time", "latitude", "longitude"),
            coords=da_eager.coords,
        )
        d_sm = xr.DataArray(
            counter.make_dask_array(
                src_mask, chunks=(src_grid.nlat // 2, src_grid.nlon)
            ),
            dims=("latitude", "longitude"),
        )
        d_tm = xr.DataArray(
            counter.make_dask_array(
                tgt_mask.T, chunks=(tgt_grid.nlon, tgt_grid.nlat // 2)
            ),
            dims=("longitude", "latitude"),
        )
        lazy_out = masked_regrid_data_array(
            d_da,
            source_grid=src_grid,
            target_grid=tgt_grid,
            source_mask=d_sm,
            target_mask=d_tm,
            method="bilinear",
        )
        assert is_dask_xarray(lazy_out)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        res = lazy_out.compute()
        assert counter.scheduler_starts == 1
        assert counter.producer_calls == 3

    np.testing.assert_allclose(
        res.values, eager_out.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. Eager validation on invalid target_mask shape/dims still runs without computing Dask data
    counter_err = _ComputeCounter()
    with counter_err:
        bad_tm = xr.DataArray(
            counter_err.make_dask_array(np.ones((2, 2), dtype=bool), chunks=(2, 2)),
            dims=("latitude", "longitude"),
        )
        with pytest.raises(ValueError, match="target_mask shape"):
            masked_regrid_data_array(
                d_da,
                source_grid=src_grid,
                target_grid=tgt_grid,
                target_mask=bad_tm,
                method="bilinear",
            )
        assert counter_err.scheduler_starts == 0
        assert counter_err.producer_calls == 0

    # 3. Cross-dimensionality: reduced Gaussian source -> regular lat-lon target with Dask target_mask
    red_grid = parse_grid("O16")
    red_vals = rng.normal(285.0, 2.0, size=(3, red_grid.size))
    eager_red = masked_regrid_values(
        red_vals,
        source_grid=red_grid,
        target_grid=tgt_grid,
        target_mask=tgt_mask,
        method="nearest",
    )
    counter_red = _ComputeCounter()
    with counter_red:
        d_red = counter_red.make_dask_array(red_vals, chunks=(1, red_grid.size))
        d_tm_raw = counter_red.make_dask_array(
            tgt_mask, chunks=(tgt_grid.nlat // 2, tgt_grid.nlon)
        )
        lazy_red = masked_regrid_values(
            d_red,
            source_grid=red_grid,
            target_grid=tgt_grid,
            target_mask=d_tm_raw,
            method="nearest",
        )
        assert is_dask_array(lazy_red)
        assert counter_red.scheduler_starts == 0
        assert counter_red.producer_calls == 0

    np.testing.assert_allclose(
        lazy_red.compute(), eager_red, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_nabla_gradient_dask_src_mask_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    import dask

    rng = np.random.default_rng(106)
    grid = parse_grid("LL15.0")
    assert isinstance(grid, fp.RegularLatLonGrid)
    vals = rng.normal(280.0, 5.0, size=(4, grid.nlat, grid.nlon))
    mask_2d = np.ones((grid.nlat, grid.nlon), dtype=bool)
    mask_2d[0, :] = False
    mask_3d = np.broadcast_to(mask_2d, vals.shape).copy()
    mask_3d[1, -1, :] = False

    eager_gx, eager_gy = fp.nabla_gradient(vals, grid=grid, src_mask=mask_2d)
    eager_gx3, eager_gy3 = fp.nabla_gradient(vals, grid=grid, src_mask=mask_3d)

    # 1. Raw Dask values + raw Dask 2D spatial src_mask
    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(vals, chunks=(2, grid.nlat // 2, grid.nlon))
        d_mask = counter.make_dask_array(mask_2d, chunks=(grid.nlat // 2, grid.nlon))
        lgx, lgy = fp.nabla_gradient(d_vals, grid=grid, src_mask=d_mask)
        assert is_dask_array(lgx) and is_dask_array(lgy)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        rgx, rgy = dask.compute(lgx, lgy)
        assert counter.scheduler_starts == 1
        assert counter.producer_calls == 2

    np.testing.assert_allclose(rgx, eager_gx, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(rgy, eager_gy, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 2. Raw Dask values + raw Dask 3D per-field src_mask
    counter3 = _ComputeCounter()
    with counter3:
        d_vals3 = counter3.make_dask_array(vals, chunks=(2, grid.nlat, grid.nlon))
        d_mask3 = counter3.make_dask_array(
            mask_3d, chunks=(2, grid.nlat // 2, grid.nlon)
        )
        lgx3, lgy3 = fp.nabla_gradient(d_vals3, grid=grid, src_mask=d_mask3)
        assert is_dask_array(lgx3) and is_dask_array(lgy3)
        assert counter3.scheduler_starts == 0
        assert counter3.producer_calls == 0
        rgx3, rgy3 = dask.compute(lgx3, lgy3)
        assert counter3.scheduler_starts == 1
        assert counter3.producer_calls == 2

    np.testing.assert_allclose(rgx3, eager_gx3, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(rgy3, eager_gy3, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 3. Dask DataArray + transposed Dask DataArray src_mask
    da_eager = xr.DataArray(
        vals,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(4),
            "latitude": np.asarray(grid.latitudes),
            "longitude": np.asarray(grid.longitudes),
        },
    )
    eager_da_gx, eager_da_gy = fp.nabla_gradient(
        da_eager,
        grid=grid,
        src_mask=xr.DataArray(mask_2d, dims=("latitude", "longitude")),
    )
    counter_da = _ComputeCounter()
    with counter_da:
        d_da = xr.DataArray(
            counter_da.make_dask_array(vals, chunks=(2, grid.nlat, grid.nlon)),
            dims=("time", "latitude", "longitude"),
            coords=da_eager.coords,
        )
        d_mask_da = xr.DataArray(
            counter_da.make_dask_array(mask_2d.T, chunks=(grid.nlon, grid.nlat // 2)),
            dims=("longitude", "latitude"),
        )
        l_da_gx, l_da_gy = fp.nabla_gradient(d_da, grid=grid, src_mask=d_mask_da)
        assert is_dask_xarray(l_da_gx) and is_dask_xarray(l_da_gy)
        assert counter_da.scheduler_starts == 0
        assert counter_da.producer_calls == 0
        r_da_gx, r_da_gy = dask.compute(l_da_gx, l_da_gy)
        assert counter_da.scheduler_starts == 1
        assert counter_da.producer_calls == 2

    np.testing.assert_allclose(
        r_da_gx.values, eager_da_gx.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        r_da_gy.values, eager_da_gy.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4. Eager NumPy values + Dask src_mask stays lazy
    counter_em = _ComputeCounter()
    with counter_em:
        d_mask_only = counter_em.make_dask_array(
            mask_2d, chunks=(grid.nlat // 2, grid.nlon)
        )
        lgx_em, lgy_em = fp.nabla_gradient(vals, grid=grid, src_mask=d_mask_only)
        assert is_dask_array(lgx_em) and is_dask_array(lgy_em)
        assert counter_em.scheduler_starts == 0
        assert counter_em.producer_calls == 0
        rgx_em, rgy_em = dask.compute(lgx_em, lgy_em)
        assert counter_em.scheduler_starts == 1
        assert counter_em.producer_calls == 1

    np.testing.assert_allclose(rgx_em, eager_gx, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(rgy_em, eager_gy, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 5. Invalid float mask raises TypeError at graph build; non-binary int mask raises ValueError at compute
    counter_err = _ComputeCounter()
    with counter_err:
        d_v = counter_err.make_dask_array(vals, chunks=(2, grid.nlat, grid.nlon))
        bad_float_mask = counter_err.make_dask_array(
            np.ones((grid.nlat, grid.nlon), dtype=np.float64),
            chunks=(grid.nlat // 2, grid.nlon),
        )
        with pytest.raises(TypeError, match="boolean or binary"):
            fp.nabla_gradient(d_v, grid=grid, src_mask=bad_float_mask)
        assert counter_err.scheduler_starts == 0
        assert counter_err.producer_calls == 0

        bad_int_mask = counter_err.make_dask_array(
            np.full((grid.nlat, grid.nlon), 2, dtype=np.int32),
            chunks=(grid.nlat // 2, grid.nlon),
        )
        lgx_bad, _ = fp.nabla_gradient(d_v, grid=grid, src_mask=bad_int_mask)
        assert counter_err.scheduler_starts == 0
        assert counter_err.producer_calls == 0
        with pytest.raises(ValueError, match="binary"):
            lgx_bad.compute()


def test_horizontal_interpolate_dask_target_mask_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(107)
    src_grid = parse_grid("LL15.0")
    tgt_grid = parse_grid("LL30.0")
    assert isinstance(src_grid, fp.RegularLatLonGrid)
    assert isinstance(tgt_grid, fp.RegularLatLonGrid)
    vals = rng.normal(285.0, 4.0, size=(4, src_grid.nlat, src_grid.nlon))
    tgt_mask = np.ones((tgt_grid.nlat, tgt_grid.nlon), dtype=bool)
    tgt_mask[-1, :] = False

    eager_raw = fp.horizontal_interpolate(
        vals,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        target_mask=tgt_mask,
    )

    # 1. Raw Dask array + raw Dask target_mask
    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(vals, chunks=(2, src_grid.nlat, src_grid.nlon))
        d_tm = counter.make_dask_array(
            tgt_mask, chunks=(tgt_grid.nlat // 2, tgt_grid.nlon)
        )
        lazy_raw = fp.horizontal_interpolate(
            d_vals,
            source_grid=src_grid,
            target_grid=tgt_grid,
            method="bilinear",
            target_mask=d_tm,
        )
        assert is_dask_array(lazy_raw)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        res_raw = lazy_raw.compute()
        assert counter.scheduler_starts == 1
        assert counter.producer_calls == 2

    np.testing.assert_allclose(
        res_raw, eager_raw, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. Dask DataArray + transposed Dask DataArray target_mask
    da_eager = xr.DataArray(
        vals,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(4),
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    eager_da = fp.horizontal_interpolate(
        da_eager,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        target_mask=xr.DataArray(tgt_mask, dims=("latitude", "longitude")),
    )
    counter_da = _ComputeCounter()
    with counter_da:
        d_da = xr.DataArray(
            counter_da.make_dask_array(vals, chunks=(2, src_grid.nlat, src_grid.nlon)),
            dims=("time", "latitude", "longitude"),
            coords=da_eager.coords,
        )
        d_tm_da = xr.DataArray(
            counter_da.make_dask_array(
                tgt_mask.T, chunks=(tgt_grid.nlon, tgt_grid.nlat // 2)
            ),
            dims=("longitude", "latitude"),
        )
        lazy_da = fp.horizontal_interpolate(
            d_da,
            source_grid=src_grid,
            target_grid=tgt_grid,
            method="bilinear",
            target_mask=d_tm_da,
        )
        assert is_dask_xarray(lazy_da)
        assert counter_da.scheduler_starts == 0
        assert counter_da.producer_calls == 0
        res_da = lazy_da.compute()
        assert counter_da.scheduler_starts == 1
        assert counter_da.producer_calls == 2

    np.testing.assert_allclose(
        res_da.values, eager_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3. Eager field + Dask target_mask stays lazy
    counter_em = _ComputeCounter()
    with counter_em:
        d_tm_only = counter_em.make_dask_array(
            tgt_mask, chunks=(tgt_grid.nlat // 2, tgt_grid.nlon)
        )
        lazy_em = fp.horizontal_interpolate(
            vals,
            source_grid=src_grid,
            target_grid=tgt_grid,
            method="bilinear",
            target_mask=d_tm_only,
        )
        assert is_dask_array(lazy_em)
        assert counter_em.scheduler_starts == 0
        assert counter_em.producer_calls == 0
        res_em = lazy_em.compute()
        assert counter_em.scheduler_starts == 1
        assert counter_em.producer_calls == 1

    np.testing.assert_allclose(
        res_em, eager_raw, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4. Invalid float target_mask raises TypeError at graph build; non-binary int raises ValueError at compute
    counter_err = _ComputeCounter()
    with counter_err:
        d_v = counter_err.make_dask_array(
            vals, chunks=(2, src_grid.nlat, src_grid.nlon)
        )
        bad_float_tm = counter_err.make_dask_array(
            np.ones((tgt_grid.nlat, tgt_grid.nlon), dtype=np.float64),
            chunks=(tgt_grid.nlat // 2, tgt_grid.nlon),
        )
        with pytest.raises(TypeError, match="boolean or binary"):
            fp.horizontal_interpolate(
                d_v,
                source_grid=src_grid,
                target_grid=tgt_grid,
                method="bilinear",
                target_mask=bad_float_tm,
            )
        assert counter_err.scheduler_starts == 0
        assert counter_err.producer_calls == 0

        bad_int_tm = counter_err.make_dask_array(
            np.full((tgt_grid.nlat, tgt_grid.nlon), 3, dtype=np.int32),
            chunks=(tgt_grid.nlat // 2, tgt_grid.nlon),
        )
        lazy_bad = fp.horizontal_interpolate(
            d_v,
            source_grid=src_grid,
            target_grid=tgt_grid,
            method="bilinear",
            target_mask=bad_int_tm,
        )
        assert counter_err.scheduler_starts == 0
        assert counter_err.producer_calls == 0
        with pytest.raises(ValueError, match="binary"):
            lazy_bad.compute()


def test_caas_filter_dask_weights_and_bounds_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(108)
    grid = parse_grid("LL30.0")
    assert isinstance(grid, fp.RegularLatLonGrid)
    vals = rng.normal(10.0, 2.0, size=(4, grid.nlat, grid.nlon))
    weights = np.abs(rng.normal(1.0, 0.2, size=(grid.nlat, grid.nlon))) + 0.1
    lo = np.full((grid.nlat, grid.nlon), 8.0, dtype=np.float64)
    hi = np.full((grid.nlat, grid.nlon), 12.0, dtype=np.float64)

    eager_raw = fp.caas_filter(vals, weights=weights, lo=lo, hi=hi, bounds="none")

    # 1. Raw Dask array + raw Dask weights/lo/hi (without grid=, exercising shape inference)
    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(vals, chunks=(2, grid.nlat, grid.nlon))
        d_w = counter.make_dask_array(weights, chunks=(grid.nlat // 2, grid.nlon))
        d_lo = counter.make_dask_array(lo, chunks=(grid.nlat // 2, grid.nlon))
        d_hi = counter.make_dask_array(hi, chunks=(grid.nlat // 2, grid.nlon))
        lazy_raw = fp.caas_filter(d_vals, weights=d_w, lo=d_lo, hi=d_hi, bounds="none")
        assert is_dask_array(lazy_raw)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        res_raw = lazy_raw.compute()
        assert counter.scheduler_starts == 1
        assert counter.producer_calls == 4

    np.testing.assert_allclose(res_raw, eager_raw, rtol=1e-12, atol=1e-12)

    # 2. Dask DataArray + transposed Dask DataArray weights/lo/hi
    da_eager = xr.DataArray(
        vals,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(4),
            "latitude": np.asarray(grid.latitudes),
            "longitude": np.asarray(grid.longitudes),
        },
    )
    eager_da = fp.caas_filter(
        da_eager,
        weights=xr.DataArray(weights, dims=("latitude", "longitude")),
        lo=xr.DataArray(lo, dims=("latitude", "longitude")),
        hi=xr.DataArray(hi, dims=("latitude", "longitude")),
        bounds="none",
    )
    counter_da = _ComputeCounter()
    with counter_da:
        d_da = xr.DataArray(
            counter_da.make_dask_array(vals, chunks=(2, grid.nlat, grid.nlon)),
            dims=("time", "latitude", "longitude"),
            coords=da_eager.coords,
        )
        d_w_da = xr.DataArray(
            counter_da.make_dask_array(weights.T, chunks=(grid.nlon, grid.nlat // 2)),
            dims=("longitude", "latitude"),
        )
        d_lo_da = xr.DataArray(
            counter_da.make_dask_array(lo, chunks=(grid.nlat // 2, grid.nlon)),
            dims=("latitude", "longitude"),
        )
        d_hi_da = xr.DataArray(
            counter_da.make_dask_array(hi, chunks=(grid.nlat // 2, grid.nlon)),
            dims=("latitude", "longitude"),
        )
        lazy_da = fp.caas_filter(
            d_da, weights=d_w_da, lo=d_lo_da, hi=d_hi_da, bounds="none"
        )
        assert is_dask_xarray(lazy_da)
        assert counter_da.scheduler_starts == 0
        assert counter_da.producer_calls == 0
        res_da = lazy_da.compute()
        assert counter_da.scheduler_starts == 1
        assert counter_da.producer_calls == 4

    np.testing.assert_allclose(res_da.values, eager_da.values, rtol=1e-12, atol=1e-12)

    # 3. Eager field + Dask weights stays lazy
    counter_em = _ComputeCounter()
    with counter_em:
        d_w_only = counter_em.make_dask_array(
            weights, chunks=(grid.nlat // 2, grid.nlon)
        )
        lazy_em = fp.caas_filter(vals, weights=d_w_only, lo=lo, hi=hi, bounds="none")
        assert is_dask_array(lazy_em)
        assert counter_em.scheduler_starts == 0
        assert counter_em.producer_calls == 0
        res_em = lazy_em.compute()
        assert counter_em.scheduler_starts == 1
        assert counter_em.producer_calls == 1

    np.testing.assert_allclose(res_em, eager_raw, rtol=1e-12, atol=1e-12)


def test_diagnose_gpmasscor_dask_scalar_targets_strictly_lazy() -> None:
    pytest.importorskip("dask.array")
    import dask

    rng = np.random.default_rng(109)
    grid = parse_grid("F8")
    assert isinstance(grid, GaussianGrid)
    nlat, nlon = grid.nlat, grid.work_nlon
    lnsp = np.log(100000.0 + rng.normal(0.0, 400.0, size=(4, nlat, nlon)))
    mass_target_1d = np.array(
        [100100.0, 100200.0, 100300.0, 100400.0], dtype=np.float64
    )
    mass_current_1d = np.array(
        [100000.0, 100050.0, 100100.0, 100150.0], dtype=np.float64
    )

    eager_raw = fp.diagnose_gpmasscor(
        lnsp,
        grid=grid,
        mass_target=mass_target_1d,
        mass_current=mass_current_1d,
        mode="proportional",
    )

    # 1. Raw Dask lnsp + raw Dask mass_target & mass_current
    counter = _ComputeCounter()
    with counter:
        d_lnsp = counter.make_dask_array(lnsp, chunks=(2, nlat, nlon))
        d_mt = counter.make_dask_array(mass_target_1d, chunks=(2,))
        d_mc = counter.make_dask_array(mass_current_1d, chunks=(2,))
        lazy_raw = fp.diagnose_gpmasscor(
            d_lnsp,
            grid=grid,
            mass_target=d_mt,
            mass_current=d_mc,
            mode="proportional",
        )
        assert is_dask_array(lazy_raw["ps_corrected"])
        assert is_dask_array(lazy_raw["dm"])
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        ps_res, dm_res = dask.compute(lazy_raw["ps_corrected"], lazy_raw["dm"])
        assert counter.scheduler_starts == 1
        assert counter.producer_calls == 3

    np.testing.assert_allclose(
        ps_res, eager_raw["ps_corrected"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(dm_res, eager_raw["dm"], rtol=1e-12, atol=1e-12)

    # 2. Eager NumPy lnsp + Dask scalar targets (has_lazy detects scalar_inputs!)
    counter_em = _ComputeCounter()
    with counter_em:
        d_mt_em = counter_em.make_dask_array(mass_target_1d, chunks=(2,))
        d_mc_em = counter_em.make_dask_array(mass_current_1d, chunks=(2,))
        lazy_em = fp.diagnose_gpmasscor(
            lnsp,
            grid=grid,
            mass_target=d_mt_em,
            mass_current=d_mc_em,
            mode="proportional",
        )
        assert is_dask_array(lazy_em["ps_corrected"])
        assert is_dask_array(lazy_em["dm"])
        assert counter_em.scheduler_starts == 0
        assert counter_em.producer_calls == 0
        ps_em, dm_em = dask.compute(lazy_em["ps_corrected"], lazy_em["dm"])
        assert counter_em.scheduler_starts == 1
        assert counter_em.producer_calls == 2

    np.testing.assert_allclose(ps_em, eager_raw["ps_corrected"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dm_em, eager_raw["dm"], rtol=1e-12, atol=1e-12)

    # 3. Dask DataArray lnsp + Dask DataArray mass_target & mass_current
    da_lnsp = xr.DataArray(
        lnsp,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(4),
            "latitude": np.linspace(90.0, -90.0, nlat),
            "longitude": np.linspace(0.0, 360.0, nlon, endpoint=False),
        },
    )
    eager_da = fp.diagnose_gpmasscor(
        da_lnsp,
        grid=grid,
        mass_target=xr.DataArray(mass_target_1d, dims=("time",)),
        mass_current=xr.DataArray(mass_current_1d, dims=("time",)),
        mode="proportional",
    )
    counter_da = _ComputeCounter()
    with counter_da:
        d_da_lnsp = xr.DataArray(
            counter_da.make_dask_array(lnsp, chunks=(2, nlat, nlon)),
            dims=("time", "latitude", "longitude"),
            coords=da_lnsp.coords,
        )
        d_da_mt = xr.DataArray(
            counter_da.make_dask_array(mass_target_1d, chunks=(2,)),
            dims=("time",),
        )
        d_da_mc = xr.DataArray(
            counter_da.make_dask_array(mass_current_1d, chunks=(2,)),
            dims=("time",),
        )
        lazy_da = fp.diagnose_gpmasscor(
            d_da_lnsp,
            grid=grid,
            mass_target=d_da_mt,
            mass_current=d_da_mc,
            mode="proportional",
        )
        assert is_dask_xarray(lazy_da["ps_corrected"])
        assert is_dask_xarray(lazy_da["dm"])
        assert counter_da.scheduler_starts == 0
        assert counter_da.producer_calls == 0
        ps_da, dm_da = dask.compute(lazy_da["ps_corrected"], lazy_da["dm"])
        assert counter_da.scheduler_starts == 1
        assert counter_da.producer_calls == 3

    np.testing.assert_allclose(
        ps_da.values, eager_da["ps_corrected"].values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        dm_da.values, eager_da["dm"].values, rtol=1e-12, atol=1e-12
    )

    # 4. Single-field 2D eager lnsp + 0D scalar Dask mass_target & mass_current
    eager_2d = fp.diagnose_gpmasscor(
        lnsp[0],
        grid=grid,
        mass_target=100100.0,
        mass_current=100000.0,
        mode="proportional",
    )
    counter_0d = _ComputeCounter()
    with counter_0d:
        d_mt_0d = counter_0d.make_dask_array(np.array(100100.0), chunks=None)
        d_mc_0d = counter_0d.make_dask_array(np.array(100000.0), chunks=None)
        lazy_0d = fp.diagnose_gpmasscor(
            lnsp[0],
            grid=grid,
            mass_target=d_mt_0d,
            mass_current=d_mc_0d,
            mode="proportional",
        )
        assert is_dask_array(lazy_0d["ps_corrected"])
        assert is_dask_array(lazy_0d["dm"])
        assert counter_0d.scheduler_starts == 0
        assert counter_0d.producer_calls == 0
        ps_0d, dm_0d = dask.compute(lazy_0d["ps_corrected"], lazy_0d["dm"])
        assert counter_0d.scheduler_starts == 1
        assert counter_0d.producer_calls == 2

    np.testing.assert_allclose(ps_0d, eager_2d["ps_corrected"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dm_0d, eager_2d["dm"], rtol=1e-12, atol=1e-12)

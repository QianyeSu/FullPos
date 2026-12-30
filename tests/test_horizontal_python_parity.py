"""Regression, spy, and parity tests for pure-Python horizontal, mask, HEALPix, area, and CSR paths."""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    caas_filter,
    conservative_interpolate,
    crop_area,
    diagnose_sim_ref_max,
    gridbox_statistics,
    healpix_interpolate,
    horizontal_interpolate,
    knn_interpolate,
    mass_weighted_conservative_interpolate,
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
    regrid,
    regrid_values,
    regrid_vector,
    shift_longitude,
    space_view_grid,
    voronoi_interpolate,
)
from fullpos.area import _HEALPIX_CROP_PLAN_CACHE, _is_global_regular_lons
from fullpos.filters import spectral_filter
from fullpos.grids import healpix_grid, parse_grid, regular_latlon_grid
from fullpos.interpolation.weights_io import _canonicalize_csr_rows
from fullpos.surface import masked_regrid_data_array, masked_regrid_values


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


_HAS_DASK = importlib.util.find_spec("dask") is not None

pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def test_dataset_grid_fallback_all_entrypoints_with_empty_attrs_and_invalid_var_guard() -> (
    None
):
    """Dataset-level fallback infers missing per-var attrs while still rejecting invalid GRIB attrs."""
    g16 = parse_grid("O16")
    rng = np.random.default_rng(101)
    vals_t = 280.0 + rng.normal(scale=2.0, size=(2, g16.size))
    vals_q = vals_t * 0.1

    da_t = xr.DataArray(
        vals_t,
        dims=("time", "values"),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": g16.pl},
    )
    da_q = xr.DataArray(vals_q, dims=("time", "values"), attrs={})
    da_z = xr.DataArray(np.array([1.0, 2.0]), dims=("time",), attrs={})
    ds_o16 = xr.Dataset({"t": da_t, "q": da_q, "z_1d": da_z})

    # 1. api.regrid
    out_regrid = regrid(ds_o16, target_grid="LL10.0", method="linear")
    assert out_regrid["q"].shape == out_regrid["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_regrid["q"].values, out_regrid["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )
    assert out_regrid["z_1d"].shape == (2,)

    # 2. horizontal_interpolate
    out_horiz = horizontal_interpolate(ds_o16, target_grid="LL10.0", method="bilinear")
    assert out_horiz["q"].shape == out_horiz["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_horiz["q"].values, out_horiz["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 3. conservative_interpolate
    out_cons = conservative_interpolate(ds_o16, target_grid="LL10.0")
    assert out_cons["q"].shape == out_cons["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_cons["q"].values, out_cons["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 4. mass_weighted_conservative_interpolate
    dp_1d = np.full((g16.size,), 5000.0, dtype=np.float64)
    out_mw = mass_weighted_conservative_interpolate(
        ds_o16, target_grid="LL10.0", dp=dp_1d
    )
    assert out_mw["q"].shape == out_mw["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_mw["q"].values, out_mw["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 5. caas_filter (must use O16 spherical cell weights for q too)
    out_caas = caas_filter(ds_o16, min_val=0.0)
    ref_q_caas = caas_filter(da_q.assign_attrs(da_t.attrs), min_val=0.0)
    np.testing.assert_allclose(
        out_caas["q"].values, ref_q_caas.values, rtol=1e-12, atol=1e-12
    )

    # 6. gridbox_statistics
    out_gb = gridbox_statistics(ds_o16, target_grid="LL10.0", stat="mean")
    assert out_gb["q"].shape == out_gb["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_gb["q"].values, out_gb["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 7. unstructured knn_interpolate
    out_knn = knn_interpolate(ds_o16, target_grid="LL10.0")
    assert out_knn["q"].shape == out_knn["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_knn["q"].values, out_knn["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 8. healpix_interpolate (no AlignmentError on mixed attrs={})
    h4 = healpix_grid(4)
    hp_vals = 270.0 + rng.normal(scale=1.5, size=(2, h4.npoints))
    da_hp = xr.DataArray(hp_vals, dims=("time", "values"), attrs=h4.to_grib_attrs())
    ds_hp = xr.Dataset(
        {
            "t": da_hp,
            "q": xr.DataArray(hp_vals * 0.1, dims=("time", "values"), attrs={}),
            "z_1d": da_z,
        }
    )
    out_hp = healpix_interpolate(ds_hp, target_grid="LL10.0")
    assert out_hp["q"].shape == out_hp["t"].shape == (2, 18, 36)
    np.testing.assert_allclose(
        out_hp["q"].values, out_hp["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 9. spectral_filter
    f8 = parse_grid("F8")
    f8_vals = rng.normal(size=(2, f8.nlat, f8.work_nlon))
    da_f8 = xr.DataArray(
        f8_vals,
        dims=("time", "latitude", "longitude"),
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    ds_f8 = xr.Dataset(
        {
            "t": da_f8,
            "q": xr.DataArray(
                f8_vals * 0.1, dims=("time", "latitude", "longitude"), attrs={}
            ),
            "z_1d": da_z,
        }
    )
    out_sf = spectral_filter(ds_f8, ntrunc=5)
    np.testing.assert_allclose(
        out_sf["q"].values, out_sf["t"].values * 0.1, rtol=1e-12, atol=1e-12
    )

    # 10. regrid_vector when primary component u has attrs={} and v carries GRIB attrs
    ds_vec = xr.Dataset(
        {
            "u": xr.DataArray(vals_t, dims=("time", "values"), attrs={}),
            "v": xr.DataArray(vals_q, dims=("time", "values"), attrs=da_t.attrs),
        }
    )
    out_vec = regrid_vector(ds_vec, target_grid="LL10.0")
    assert out_vec["u"].shape == out_vec["v"].shape == (2, 18, 36)

    # Invalid per-variable GRIB metadata must still raise ValueError (never silently skipped/overridden)
    ds_bad = xr.Dataset(
        {
            "t": da_t,
            "bad": xr.DataArray(
                vals_q,
                dims=("time", "values"),
                attrs={"GRIB_gridType": "invalid_grid_type"},
            ),
        }
    )
    for fn_call in (
        lambda: regrid(ds_bad, target_grid="LL10.0"),
        lambda: horizontal_interpolate(ds_bad, target_grid="LL10.0"),
        lambda: conservative_interpolate(ds_bad, target_grid="LL10.0"),
        lambda: gridbox_statistics(ds_bad, target_grid="LL10.0"),
        lambda: knn_interpolate(ds_bad, target_grid="LL10.0"),
        lambda: spectral_filter(ds_bad, ntrunc=5),
    ):
        with pytest.raises(ValueError):
            fn_call()


@pytest.mark.parametrize("grid_step", [(30.0, 30.0), (30.0, 60.0)])
def test_sibling_mask_transpose_and_subset_broadcast_parity(
    grid_step: tuple[float, float],
) -> None:
    """Transposed square/rectangular DataArray masks and subset masks match canonical masks."""
    lat_step, lon_step = grid_step
    src = regular_latlon_grid(lat_step=lat_step, lon_step=lon_step)
    tgt = regular_latlon_grid(resolution=45.0)
    nlat, nlon = src.nlat, src.nlon
    rng = np.random.default_rng(202 + nlat + nlon)

    vals = 280.0 + rng.normal(scale=4.0, size=(2, 3, nlat, nlon))
    da = xr.DataArray(
        vals,
        dims=("time", "level", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "level": [10, 20, 30],
            "latitude": src.lat_values(),
            "longitude": src.lon_values(),
        },
    )
    mask_2d = np.ones((nlat, nlon), dtype=bool)
    mask_2d[0, :] = False
    mask_2d[:, 1] = False
    mask_2d_da_ref = xr.DataArray(mask_2d, dims=("latitude", "longitude"))
    mask_2d_da_transposed = mask_2d_da_ref.transpose("longitude", "latitude")

    mask_3d = np.ones((2, nlat, nlon), dtype=bool)
    mask_3d[0, :2, :] = False
    mask_3d[1, :, -1] = False
    mask_3d_da_subset = xr.DataArray(
        mask_3d, dims=("time", "latitude", "longitude")
    ).transpose("longitude", "time", "latitude")
    mask_4d_full = np.broadcast_to(mask_3d[:, None, :, :], vals.shape).copy()

    # 1. horizontal_interpolate (eager & Dask)
    ref_h = horizontal_interpolate(
        da,
        source_grid=src,
        target_grid=tgt,
        method="bilinear",
        source_mask=mask_2d_da_ref,
    )
    got_h = horizontal_interpolate(
        da,
        source_grid=src,
        target_grid=tgt,
        method="bilinear",
        source_mask=mask_2d_da_transposed,
    )
    np.testing.assert_allclose(
        got_h.values, ref_h.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    ref_h_sub = horizontal_interpolate(
        da,
        source_grid=src,
        target_grid=tgt,
        method="bilinear",
        source_mask=mask_4d_full,
    )
    got_h_sub = horizontal_interpolate(
        da,
        source_grid=src,
        target_grid=tgt,
        method="bilinear",
        source_mask=mask_3d_da_subset,
    )
    np.testing.assert_allclose(
        got_h_sub.values, ref_h_sub.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. conservative, gridbox_statistics, knn, voronoi
    for op_fn in (
        lambda m: conservative_interpolate(
            da,
            source_grid=src,
            target_grid=tgt,
            src_mask=m,
            missing_policy="renormalize",
        ),
        lambda m: gridbox_statistics(
            da,
            source_grid=src,
            target_grid=tgt,
            stat="mean",
            src_mask=m,
            missing_policy="renormalize",
        ),
        lambda m: knn_interpolate(
            da,
            source_grid=src,
            target_grid=tgt,
            src_mask=m,
            missing_policy="renormalize",
        ),
        lambda m: voronoi_interpolate(
            da,
            source_grid=src,
            target_grid=tgt,
            src_mask=m,
            missing_policy="renormalize",
        ),
    ):
        r2 = op_fn(mask_2d_da_ref)
        g2 = op_fn(mask_2d_da_transposed)
        np.testing.assert_allclose(
            g2.values, r2.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        r3 = op_fn(mask_4d_full)
        g3 = op_fn(mask_3d_da_subset)
        np.testing.assert_allclose(
            g3.values, r3.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 3. surface.masked_regrid_data_array
    ref_s = masked_regrid_data_array(
        da, source_grid=src, target_grid=tgt, source_mask=mask_2d_da_ref
    )
    got_s = masked_regrid_data_array(
        da, source_grid=src, target_grid=tgt, source_mask=mask_2d_da_transposed
    )
    np.testing.assert_allclose(
        got_s.values, ref_s.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4. Regridder apply_chunked & vector paths
    rg = Regridder(src, tgt, method="bilinear", src_mask=mask_2d_da_transposed)
    rg_ref = Regridder(src, tgt, method="bilinear", src_mask=mask_2d_da_ref)
    np.testing.assert_allclose(
        rg.apply_chunked(da, chunks={"time": 1}).values,
        rg_ref.apply_chunked(da, chunks={"time": 1}).values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    da_t = da.transpose("latitude", "longitude", "level", "time")
    mask_t_np = np.transpose(mask_4d_full, (2, 3, 1, 0)).copy()
    u_ref, v_ref = rg_ref.apply_vector(
        da, da * 0.5, src_mask=mask_4d_full, chunks={"time": 1}
    )
    u_got, v_got = rg_ref.apply_vector(
        da_t, da_t * 0.5, src_mask=mask_t_np, chunks={"time": 1}
    )
    np.testing.assert_allclose(
        u_got.transpose(*u_ref.dims).values,
        u_ref.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        v_got.transpose(*v_ref.dims).values,
        v_ref.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    if _HAS_DASK:
        import dask.array as da_mod

        d_arr = da_mod.from_array(vals, chunks=(1, 2, nlat, nlon))
        ref_d = rg_ref.regrid_values(d_arr).compute()
        got_d = rg.regrid_values(d_arr).compute()
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12, equal_nan=True)

        ref_sd = masked_regrid_values(
            d_arr, source_grid=src, target_grid=tgt, source_mask=mask_2d_da_ref
        ).compute()
        got_sd = masked_regrid_values(
            d_arr, source_grid=src, target_grid=tgt, source_mask=mask_2d_da_transposed
        ).compute()
        np.testing.assert_allclose(
            got_sd, ref_sd, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        # conservative.py 3D Dask dp and src_mask (trailing and non-trailing axis)
        dp_4d = rng.uniform(100.0, 500.0, size=vals.shape)
        ref_mw = mass_weighted_conservative_interpolate(
            vals,
            source_grid=src,
            target_grid=tgt,
            dp=dp_4d,
            src_mask=mask_4d_full,
            axis=(2, 3),
        )
        got_mw_dask = mass_weighted_conservative_interpolate(
            d_arr,
            source_grid=src,
            target_grid=tgt,
            dp=dp_4d,
            src_mask=mask_4d_full,
            axis=(2, 3),
        ).compute()
        np.testing.assert_allclose(
            got_mw_dask, ref_mw, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        vals_nt = np.moveaxis(vals, 1, -1).copy()  # (2, nlat, nlon, 3) -> axis=(1, 2)
        dp_nt = np.moveaxis(dp_4d, 1, -1).copy()
        mask_nt = np.moveaxis(mask_4d_full, 1, -1).copy()
        d_nt = da_mod.from_array(vals_nt, chunks=(1, nlat, nlon, 2))
        ref_nt = mass_weighted_conservative_interpolate(
            vals_nt,
            source_grid=src,
            target_grid=tgt,
            dp=dp_nt,
            src_mask=mask_nt,
            axis=(1, 2),
            level_axis=-1,
        )
        got_nt = mass_weighted_conservative_interpolate(
            d_nt,
            source_grid=src,
            target_grid=tgt,
            dp=dp_nt,
            src_mask=mask_nt,
            axis=(1, 2),
            level_axis=-1,
        ).compute()
        np.testing.assert_allclose(
            got_nt, ref_nt, rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_space_view_operators_1d_batched_axis0_and_mixed_chunk_preservation() -> None:
    """SpaceView operators handle 1D/batched/axis=0/Dask, and mixed (ndarray, dask) keeps chunks."""
    sv = space_view_grid(
        nx=11, ny=11, dx=0.03, sat_lon=0.0, sat_lat=0.0, sweep_axis="y"
    )
    disk = sv.earth_disk_mask()
    assert bool(disk.any()) and not bool(disk.all())
    npts = sv.ny * sv.nx  # 121
    rng = np.random.default_rng(303)
    f_2d = rng.normal(size=(4, sv.ny, sv.nx))
    u_2d = rng.normal(size=(4, sv.ny, sv.nx))
    v_2d = rng.normal(size=(4, sv.ny, sv.nx))

    ref_lap = nabla_laplacian(f_2d, grid=sv)
    ref_gx, ref_gy = nabla_gradient(f_2d, grid=sv, chunk_size=1)
    ref_div = nabla_divergence(u_2d, v_2d, grid=sv, chunk_size=1)
    ref_curl = nabla_curl(u_2d, v_2d, grid=sv, chunk_size=1)

    f_1d = f_2d[0].reshape((npts,))
    f_batch_1d = f_2d.reshape((4, npts))
    u_batch_1d = u_2d.reshape((4, npts))
    v_batch_1d = v_2d.reshape((4, npts))

    np.testing.assert_allclose(
        nabla_laplacian(f_1d, grid=sv),
        ref_lap[0].reshape((npts,)),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        nabla_laplacian(f_batch_1d, grid=sv, chunk_size=1),
        ref_lap.reshape((4, npts)),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    gx_0, gy_0 = nabla_gradient(f_batch_1d.T.copy(), grid=sv, axis=0, chunk_size=1)
    np.testing.assert_allclose(
        gx_0.T, ref_gx.reshape((4, npts)), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        gy_0.T, ref_gy.reshape((4, npts)), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    div_0 = nabla_divergence(
        u_batch_1d.T.copy(), v_batch_1d.T.copy(), grid=sv, axis=0, chunk_size=1
    )
    curl_0 = nabla_curl(
        u_batch_1d.T.copy(), v_batch_1d.T.copy(), grid=sv, axis=0, chunk_size=1
    )
    np.testing.assert_allclose(
        div_0.T, ref_div.reshape((4, npts)), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        curl_0.T, ref_curl.reshape((4, npts)), rtol=1e-12, atol=1e-12, equal_nan=True
    )

    if _HAS_DASK:
        import dask.array as da_mod

        f_d = da_mod.from_array(f_batch_1d, chunks=(1, npts))
        np.testing.assert_allclose(
            nabla_laplacian(f_d, grid=sv).compute(),
            ref_lap.reshape((4, npts)),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

        # All 4 mixed (ndarray, dask) chunk-collapse siblings must keep leading chunks (1, 1, 1, 1)
        src = regular_latlon_grid(resolution=30.0)
        tgt = regular_latlon_grid(resolution=45.0)
        u_np = rng.normal(size=(4, src.nlat, src.nlon))
        v_np = rng.normal(size=(4, src.nlat, src.nlon))
        v_d = da_mod.from_array(v_np, chunks=(1, src.nlat, src.nlon))

        # 1. operators.py
        div_mixed = nabla_divergence(u_np, v_d, grid=src)
        assert div_mixed.chunks[0] == (1, 1, 1, 1)
        np.testing.assert_allclose(
            div_mixed.compute(),
            nabla_divergence(u_np, v_np, grid=src),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

        # 2. regridder.py apply_vector / regrid_vector
        rg_vec = Regridder(src, tgt, method="bilinear")
        uv_mixed_u, uv_mixed_v = rg_vec.apply_vector(u_np, v_d)
        assert uv_mixed_u.chunks[0] == (1, 1, 1, 1)
        assert uv_mixed_v.chunks[0] == (1, 1, 1, 1)
        ref_u_v, ref_v_v = rg_vec.apply_vector(u_np, v_np)
        np.testing.assert_allclose(
            uv_mixed_u.compute(), ref_u_v, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            uv_mixed_v.compute(), ref_v_v, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        rv_u, rv_v = regrid_vector(u_np, v_d, source_grid=src, target_grid=tgt)
        assert rv_u.chunks[0] == (1, 1, 1, 1)
        assert rv_v.chunks[0] == (1, 1, 1, 1)
        np.testing.assert_allclose(
            rv_u.compute(), ref_u_v, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        # 3. surface.py masked_regrid_data_array / masked_regrid_values with ndarray data + Dask mask
        m_np = np.ones((4, src.nlat, src.nlon), dtype=bool)
        m_np[:, 0, :] = False
        m_d = da_mod.from_array(m_np, chunks=(1, src.nlat, src.nlon))
        da_eager = xr.DataArray(u_np, dims=("time", "latitude", "longitude"))
        surf_mixed = masked_regrid_data_array(
            da_eager, source_grid=src, target_grid=tgt, source_mask=m_d
        )
        assert surf_mixed.data.chunks[0] == (1, 1, 1, 1)
        surf_ref = masked_regrid_data_array(
            da_eager, source_grid=src, target_grid=tgt, source_mask=m_np
        )
        np.testing.assert_allclose(
            surf_mixed.compute().values,
            surf_ref.values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        surf_val_mixed = masked_regrid_values(
            u_np, source_grid=src, target_grid=tgt, source_mask=m_d
        )
        assert surf_val_mixed.chunks[0] == (1, 1, 1, 1)
        np.testing.assert_allclose(
            surf_val_mixed.compute(),
            surf_ref.values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

        # 4. surface.py diagnose_sim_ref_max with ndarray refl + Dask geopotential, and Dask orog
        refl_np = rng.uniform(-10.0, 50.0, size=(4, 5, 6, 12))
        geo_np = np.broadcast_to(
            np.linspace(20000.0, 500.0, 5)[None, :, None, None], refl_np.shape
        ).copy()
        orog_np = np.full((4, 6, 12), 100.0)
        geo_d = da_mod.from_array(geo_np, chunks=(1, 5, 6, 12))
        orog_d = da_mod.from_array(orog_np, chunks=(1, 6, 12))

        ref_sim = diagnose_sim_ref_max(
            refl_np, geopotential=geo_np, orography=orog_np, axis=1
        )
        got_sim_g = diagnose_sim_ref_max(
            refl_np, geopotential=geo_d, orography=orog_np, axis=1
        )
        assert got_sim_g.chunks[0] == (1, 1, 1, 1)
        np.testing.assert_allclose(
            got_sim_g.compute(), ref_sim, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        got_sim_o = diagnose_sim_ref_max(
            refl_np, geopotential=geo_np, orography=orog_d, axis=1
        )
        assert got_sim_o.chunks[0] == (1, 1, 1, 1)
        np.testing.assert_allclose(
            got_sim_o.compute(), ref_sim, rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_healpix_masked_routing_missing_value_mask_fallback_and_policy() -> None:
    """HEALPix method='masked' respects missing_value, source_mask, fallback_radius, and missing_policy."""
    g_o16 = parse_grid("O16")
    g_h4 = healpix_grid(4)
    rng = np.random.default_rng(404)

    # Gaussian -> HEALPix
    o16_vals = 280.0 + rng.normal(scale=1.0, size=(2, g_o16.size))
    o16_vals[:, 0] = -9999.0
    o16_mask = np.ones((g_o16.size,), dtype=bool)
    o16_mask[5:10] = False
    out_o2h = regrid_values(
        o16_vals,
        source_grid="O16",
        target_grid="H4",
        method="masked",
        missing_value=-9999.0,
        source_mask=o16_mask,
        fallback_radius=2,
        missing_policy="renormalize",
    )
    assert out_o2h.shape == (2, g_h4.npoints)
    assert float(np.nanmin(out_o2h)) > 200.0

    da_o16 = xr.DataArray(
        o16_vals,
        dims=("time", "values"),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": g_o16.pl},
    )
    out_o2h_da = regrid(
        da_o16,
        target_grid="H4",
        method="masked",
        missing_value=-9999.0,
        source_mask=o16_mask,
        fallback_radius=2,
        missing_policy="renormalize",
    )
    assert out_o2h_da.attrs["fullpos_regrid_method"] == "masked"
    np.testing.assert_allclose(
        out_o2h_da.values, out_o2h, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # HEALPix -> RegularLatLon and HEALPix -> HEALPix
    h4_vals = 285.0 + rng.normal(scale=1.0, size=(2, g_h4.npoints))
    h4_vals[:, 0] = -9999.0
    h4_mask = np.ones((g_h4.npoints,), dtype=bool)
    h4_mask[1:4] = False

    out_h2ll = regrid_values(
        h4_vals,
        source_grid="H4",
        target_grid="LL30.0",
        method="masked",
        missing_value=-9999.0,
        source_mask=h4_mask,
        fallback_radius=1,
        missing_policy="renormalize",
    )
    assert out_h2ll.shape == (2, 6, 12)
    assert float(np.nanmin(out_h2ll)) > 200.0

    da_h4 = xr.DataArray(h4_vals, dims=("time", "values"), attrs=g_h4.to_grib_attrs())
    out_h2h_da = regrid(
        da_h4,
        target_grid="H2",
        method="masked",
        missing_value=-9999.0,
        source_mask=h4_mask,
        fallback_radius=1,
        missing_policy="missing_if_any_missing",
    )
    assert out_h2h_da.attrs["fullpos_regrid_method"] == "masked"
    assert np.isnan(out_h2h_da.values).any()
    assert float(np.nanmin(out_h2h_da.values)) > 200.0

    # H4 -> LL30.0 with 2D target_mask across DataArray, Dataset (with non-horiz var), and axis=0
    t_mask_ll = np.ones((6, 12), dtype=bool)
    t_mask_ll[0, :] = False
    out_h2ll_tm = regrid(
        da_h4,
        target_grid="LL30.0",
        method="masked",
        missing_value=-9999.0,
        source_mask=h4_mask,
        target_mask=t_mask_ll,
    )
    assert out_h2ll_tm.shape == (2, 6, 12)
    assert np.all(np.isnan(out_h2ll_tm.values[:, 0, :]))
    np.testing.assert_allclose(
        out_h2ll_tm.values[:, 1:, :],
        out_h2ll[:, 1:, :],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    ds_h4 = xr.Dataset(
        {"t2m": da_h4, "meta": xr.DataArray(np.array([1.0, 2.0]), dims=("time",))},
        attrs=g_h4.to_grib_attrs(),
    )
    out_ds_tm = regrid(
        ds_h4,
        target_grid="LL30.0",
        method="masked",
        missing_value=-9999.0,
        source_mask=h4_mask,
        target_mask=t_mask_ll,
    )
    np.testing.assert_allclose(
        out_ds_tm["t2m"].values,
        out_h2ll_tm.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_array_equal(out_ds_tm["meta"].values, np.array([1.0, 2.0]))

    out_axis0_tm = regrid_values(
        h4_vals.T.copy(),
        source_grid="H4",
        target_grid="LL30.0",
        method="masked",
        missing_value=-9999.0,
        source_mask=h4_mask,
        target_mask=t_mask_ll,
        axis=0,
    )
    assert out_axis0_tm.shape == (6, 12, 2)
    assert np.all(np.isnan(out_axis0_tm[0, :, :]))
    np.testing.assert_allclose(
        np.moveaxis(out_axis0_tm, -1, 0),
        out_h2ll_tm.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    if _HAS_DASK:
        import dask.array as da_mod

        out_chunks_tm = regrid(
            da_h4,
            target_grid="LL30.0",
            method="masked",
            missing_value=-9999.0,
            source_mask=h4_mask,
            target_mask=t_mask_ll,
            chunks={"time": 1},
        )
        np.testing.assert_allclose(
            out_chunks_tm.values,
            out_h2ll_tm.values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

        out_dask_tm = regrid(
            da_h4.chunk({"time": 1}),
            target_grid="LL30.0",
            method="masked",
            missing_value=-9999.0,
            source_mask=h4_mask,
            target_mask=t_mask_ll,
        )
        assert out_dask_tm.chunks is not None
        assert out_dask_tm.chunks[0] == (1, 1)
        np.testing.assert_allclose(
            out_dask_tm.compute().values,
            out_h2ll_tm.values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

        out_dask_axis0_tm = regrid_values(
            da_mod.from_array(h4_vals.T.copy(), chunks=(g_h4.npoints, 1)),
            source_grid="H4",
            target_grid="LL30.0",
            method="masked",
            missing_value=-9999.0,
            source_mask=h4_mask,
            target_mask=t_mask_ll,
            axis=0,
        )
        assert out_dask_axis0_tm.chunks is not None
        assert out_dask_axis0_tm.chunks[2] == (1, 1)
        np.testing.assert_allclose(
            out_dask_axis0_tm.compute(),
            out_axis0_tm,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


def test_area_regional_shift_explicit_axis_slab_spy_healpix_cache_and_csr_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify regional shift_longitude, explicit-axis budget slabbing via spy, Nested HEALPix cache, and native CSR parity."""
    # 1. _is_global_regular_lons rejects non-monotonic and >360 spans
    assert not _is_global_regular_lons(np.array([0.0, 200.0, 100.0]))
    assert not _is_global_regular_lons(np.array([0.0, 120.0, 240.0, 360.0, 480.0]))
    assert _is_global_regular_lons(np.linspace(0.0, 350.0, 36))
    assert _is_global_regular_lons(np.linspace(0.0, 360.0, 37))

    # 2. Regional RegularLatLonGrid shift_longitude does not roll columns and return_grid=True works
    reg_grid = regular_latlon_grid(
        latitudes=np.array([20.0, 10.0, 0.0]),
        longitudes=np.array([170.0, 175.0, 180.0, 185.0]),
    )
    shifted_reg_grid = shift_longitude(reg_grid, convention="[-180, 180)")
    assert shifted_reg_grid.size == reg_grid.size
    reg_arr = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    sh_reg_arr, sh_reg_out_grid = shift_longitude(
        reg_arr, grid=reg_grid, convention="[-180, 180)", return_grid=True
    )
    np.testing.assert_array_equal(sh_reg_arr, reg_arr)
    assert sh_reg_out_grid.size == reg_grid.size

    # 3. Explicit axis=(1, 2) and axis=(0, 1) obey chunk_size/budget slabbing (spy check)
    import fullpos.area as area_mod
    from fullpos._resource_budget import ResourceBudget

    crop_calls = 0
    crop_block_calls = 0
    shift_calls = 0
    orig_crop_core = area_mod._crop_core
    orig_crop_block = area_mod._crop_block_with_plan
    orig_shift_core = area_mod._shift_core

    def _spy_crop(*args, **kwargs):
        nonlocal crop_calls
        crop_calls += 1
        return orig_crop_core(*args, **kwargs)

    def _spy_crop_block(*args, **kwargs):
        nonlocal crop_block_calls
        crop_block_calls += 1
        return orig_crop_block(*args, **kwargs)

    def _spy_shift(*args, **kwargs):
        nonlocal shift_calls
        shift_calls += 1
        return orig_shift_core(*args, **kwargs)

    monkeypatch.setattr(area_mod, "_crop_core", _spy_crop)
    monkeypatch.setattr(area_mod, "_crop_block_with_plan", _spy_crop_block)
    monkeypatch.setattr(area_mod, "_shift_core", _spy_shift)

    ll = regular_latlon_grid(resolution=30.0)
    arr_3d = np.arange(6 * ll.nlat * ll.nlon, dtype=np.float64).reshape(
        6, ll.nlat, ll.nlon
    )
    arr_tail = np.moveaxis(arr_3d, 0, -1).copy()  # (nlat, nlon, 6)
    box = (60.0, -60.0, -30.0, 90.0)
    tight_budget = ResourceBudget(
        max_mem="16MiB",
        threads_per_worker=1,
        slab_min_chunk_bytes=64,
        slab_target_bytes=512,
    )

    c_ref = crop_area(arr_3d, box, grid=ll, chunk_size=None)
    crop_calls = 0
    crop_block_calls = 0
    c_12 = crop_area(
        arr_3d, box, grid=ll, axis=(1, 2), chunk_size=2, budget=tight_budget
    )
    assert crop_calls >= 2 and crop_block_calls == 2
    np.testing.assert_array_equal(c_12, c_ref)

    crop_block_calls = 0
    c_01 = crop_area(
        arr_tail, box, grid=ll, axis=(0, 1), chunk_size=2, budget=tight_budget
    )
    assert crop_block_calls == 2
    np.testing.assert_array_equal(np.moveaxis(c_01, -1, 0), c_ref)

    # Also test auto chunk_size with tight ResourceBudget on explicit axis
    crop_block_calls = 0
    c_auto = crop_area(
        arr_tail, box, grid=ll, axis=(0, 1), chunk_size="auto", budget=tight_budget
    )
    assert crop_block_calls >= 1
    np.testing.assert_array_equal(np.moveaxis(c_auto, -1, 0), c_ref)

    s_ref = shift_longitude(arr_3d, grid=ll, convention="[-180, 180)", chunk_size=None)
    shift_calls = 0
    s_12 = shift_longitude(
        arr_3d,
        grid=ll,
        convention="[-180, 180)",
        axis=(1, 2),
        chunk_size=2,
        budget=tight_budget,
    )
    assert shift_calls == 3
    np.testing.assert_array_equal(s_12, s_ref)

    s_01 = shift_longitude(
        arr_tail,
        grid=ll,
        convention="[-180, 180)",
        axis=(0, 1),
        chunk_size=2,
        budget=tight_budget,
    )
    assert shift_calls == 6
    np.testing.assert_array_equal(np.moveaxis(s_01, -1, 0), s_ref)

    # 4. Nested HEALPix crop_area plan caching (2nd call skips crop_healpix)
    _HEALPIX_CROP_PLAN_CACHE.clear()
    hn8 = healpix_grid(8, order="nested")
    hn_arr = np.arange(2 * hn8.npoints, dtype=np.float64).reshape(2, hn8.npoints)
    hp_box = (45.0, -30.0, -30.0, 30.0)
    hp_calls = 0
    orig_loader = area_mod._load_native_fn

    def _spy_loader(name: str):
        fn = orig_loader(name)
        if name == "crop_healpix":

            def _wrapped(*a, **kw):
                nonlocal hp_calls
                hp_calls += 1
                return fn(*a, **kw)

            return _wrapped
        return fn

    monkeypatch.setattr(area_mod, "_load_native_fn", _spy_loader)
    out_hn1 = crop_area(hn_arr, hp_box, grid=hn8)
    out_hn2 = crop_area(hn_arr * 2.0, hp_box, grid=hn8)
    assert hp_calls == 1
    np.testing.assert_allclose(out_hn2, out_hn1 * 2.0, rtol=0.0, atol=0.0)

    # 5. weights_io._canonicalize_csr_rows bit-exact parity with _fullpos_rs.finalize_csr_rows
    from fullpos import _fullpos_rs

    rp = np.array([0, 4, 4, 45], dtype=np.uint64)
    ci_row0 = np.array([9, 3, 9, 1], dtype=np.uint32)
    w_row0 = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    ci_row2 = np.array([i % 19 for i in range(41)], dtype=np.uint32)
    w_row2 = np.linspace(0.01, 0.41, 41, dtype=np.float64)
    ci = np.concatenate([ci_row0, ci_row2])
    w = np.concatenate([w_row0, w_row2])

    rp_py, ci_py, w_py = _canonicalize_csr_rows(rp.copy(), ci.copy(), w.copy())
    rp_rs, ci_rs, w_rs = _fullpos_rs.finalize_csr_rows(rp.copy(), ci.copy(), w.copy())
    np.testing.assert_array_equal(rp_py, rp_rs)
    np.testing.assert_array_equal(ci_py, ci_rs)
    np.testing.assert_array_equal(w_py, w_rs)

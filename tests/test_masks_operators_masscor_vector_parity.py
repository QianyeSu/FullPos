from __future__ import annotations

import importlib
import importlib.util

import numpy as np
import pytest
import xarray as xr

from fullpos.grids import curvilinear_grid, regular_latlon_grid
from fullpos.interpolation import vector as vec_mod
from fullpos.interpolation.vector import cartesian_3d_to_uv, uv_to_cartesian_3d
from fullpos.masks import (
    _nearest_lat_indices,
    _nearest_periodic_lon_indices,
    land_sea_mask_to_grid,
)
from fullpos.mass_correction import (
    diagnose_gpmasscor,
    solve_spherical_poisson,
    spectral_flux_divergence,
)
from fullpos.native import load_native_fn
from fullpos.operators import (
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
)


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


# ---------------------------------------------------------------------------
# (a) masks.py: 1-latitude LSM & source_lats/source_lons validation
# ---------------------------------------------------------------------------


def test_land_sea_mask_single_latitude_eager_and_dask() -> None:
    lsm_vals = np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
    lsm = xr.DataArray(
        lsm_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": [0.0], "longitude": [0.0, 90.0, 180.0, 270.0]},
    )

    sea_ll = land_sea_mask_to_grid(lsm, target_grid="LL10.0", kind="sea")
    assert sea_ll.shape == (18, 36)
    expected_cols = (np.mod(sea_ll["longitude"].values, 360.0) % 180.0) < 45.0
    expected_cols |= (np.mod(sea_ll["longitude"].values, 360.0) % 180.0) > 135.0
    np.testing.assert_array_equal(sea_ll.values[0], expected_cols)
    np.testing.assert_array_equal(sea_ll.values[-1], expected_cols)

    sea_ll_slab = land_sea_mask_to_grid(
        lsm, target_grid="LL10.0", kind="sea", chunk_size=4
    )
    np.testing.assert_array_equal(sea_ll_slab.values, sea_ll.values)

    land_o4 = land_sea_mask_to_grid(lsm, target_grid="O4", kind="land")
    assert land_o4.dims == ("values",)
    assert land_o4.shape == (208,)
    assert land_o4.values.dtype == bool
    assert bool(land_o4.values.any()) and not bool(land_o4.values.all())

    if _HAS_DASK:
        import dask.array as da

        lsm_dask = xr.DataArray(
            da.from_array(lsm_vals, chunks=(1, 2)),
            dims=("latitude", "longitude"),
            coords={"latitude": [0.0], "longitude": [0.0, 90.0, 180.0, 270.0]},
        )
        sea_ll_dask = land_sea_mask_to_grid(
            lsm_dask, target_grid="LL10.0", kind="sea", chunk_size=4
        )
        np.testing.assert_array_equal(sea_ll_dask.values, sea_ll.values)
        land_o4_dask = land_sea_mask_to_grid(lsm_dask, target_grid="O4", kind="land")
        np.testing.assert_array_equal(land_o4_dask.values, land_o4.values)


def test_nearest_lat_and_lon_indices_validation() -> None:
    tgt = np.array([-30.0, 0.0, 45.0])
    np.testing.assert_array_equal(
        _nearest_lat_indices(np.array([0.0]), tgt), np.zeros(3, dtype=np.int64)
    )
    np.testing.assert_array_equal(
        _nearest_lat_indices(np.array([0.0]), np.array([])), np.zeros(0, dtype=np.int64)
    )

    for bad_lats in (
        np.array([], dtype=np.float64),
        np.array([0.0, np.nan, 10.0]),
        np.array([0.0, np.inf]),
        np.array([0.0, 20.0, 10.0]),
        np.array([0.0, 0.0]),
        np.array([10.0, 0.0, 0.0]),
    ):
        with pytest.raises(ValueError):
            _nearest_lat_indices(bad_lats, tgt)

    for bad_lons in (
        np.array([], dtype=np.float64),
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
    ):
        with pytest.raises(ValueError):
            _nearest_periodic_lon_indices(bad_lons, tgt)


# ---------------------------------------------------------------------------
# (b) operators.py & mass_correction.py: mixed transposed DataArray + ndarray
# ---------------------------------------------------------------------------


def _square_latlon_fixtures():
    lat12 = np.linspace(82.5, -82.5, 12)
    lon12 = np.arange(12, dtype=np.float64) * 30.0
    grid = regular_latlon_grid(latitudes=lat12, longitudes=lon12)
    lat_r = np.deg2rad(lat12)[:, None]
    lon_r = np.deg2rad(lon12)[None, :]
    u = 10.0 * np.cos(lat_r) * np.sin(lon_r) + 2.0 * np.sin(2.0 * lat_r)
    v = -6.0 * np.sin(lat_r) * np.cos(lon_r) + 3.0 * np.cos(lon_r)
    lnsp = np.log(101325.0 + 1000.0 * (np.sin(lat_r) * np.cos(lon_r)))
    orog = 5000.0 * np.cos(lat_r) * np.sin(lon_r)
    return grid, lat12, lon12, u, v, lnsp, orog


def test_operators_mixed_transposed_dataarray_and_ndarray_square_and_rect() -> None:
    grid, lat12, lon12, u, v, _, _ = _square_latlon_fixtures()
    u_da_t = xr.DataArray(
        u.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    v_da_t = xr.DataArray(
        v.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )

    # 1. Square (12, 12): transposed DataArray u + (12, 12) ndarray v
    div_ref = nabla_divergence(u_da_t, v_da_t, grid=grid)
    div_mix = nabla_divergence(u_da_t, v.T.copy(), grid=grid)
    assert div_mix.dims == ("longitude", "latitude")
    np.testing.assert_allclose(
        div_mix.values, div_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    curl_ref = nabla_curl(u_da_t, v_da_t, grid=grid)
    curl_mix = nabla_curl(u_da_t, v.T.copy(), grid=grid)
    assert curl_mix.dims == ("longitude", "latitude")
    np.testing.assert_allclose(
        curl_mix.values, curl_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. Transposed DataArray + (12, 12) ndarray mask on gradient/laplacian/divergence
    mask = np.ones((12, 12), dtype=bool)
    mask[:3, 2:6] = False
    mask_da_t = xr.DataArray(
        mask.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    gx_ref, gy_ref = nabla_gradient(u_da_t, grid=grid, mask=mask_da_t)
    gx_mix, gy_mix = nabla_gradient(u_da_t, grid=grid, mask=mask.T.copy())
    np.testing.assert_allclose(
        gx_mix.values, gx_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        gy_mix.values, gy_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    lap_ref = nabla_laplacian(u_da_t, grid=grid, mask=mask_da_t)
    lap_mix = nabla_laplacian(u_da_t, grid=grid, mask=mask.T.copy())
    np.testing.assert_allclose(
        lap_mix.values, lap_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3. 3D non-trailing cube (12, 12, 12) with dims=("latitude", "level", "longitude")
    rng = np.random.default_rng(439)
    u3 = rng.standard_normal((12, 12, 12))
    v3 = rng.standard_normal((12, 12, 12))
    u3_perm = np.moveaxis(u3, 0, 1).copy()
    v3_perm = np.moveaxis(v3, 0, 1).copy()
    u3_da = xr.DataArray(
        u3_perm,
        dims=("latitude", "level", "longitude"),
        coords={"latitude": lat12, "longitude": lon12},
    )
    v3_da = xr.DataArray(
        v3_perm,
        dims=("latitude", "level", "longitude"),
        coords={"latitude": lat12, "longitude": lon12},
    )
    div3_ref = nabla_divergence(u3_da, v3_da, grid=grid)
    div3_mix = nabla_divergence(u3_da, v3_perm, grid=grid)
    assert div3_mix.dims == ("latitude", "level", "longitude")
    np.testing.assert_allclose(
        div3_mix.values, div3_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4. Non-square (8, 12): transposed DataArray (12, 8) accepts (12, 8) ndarray and rejects (8, 12)
    rect_grid = regular_latlon_grid(
        latitudes=np.linspace(78.75, -78.75, 8), longitudes=lon12
    )
    ur = rng.standard_normal((8, 12))
    vr = rng.standard_normal((8, 12))
    ur_da_t = xr.DataArray(ur.T.copy(), dims=("longitude", "latitude"))
    vr_da_t = xr.DataArray(vr.T.copy(), dims=("longitude", "latitude"))
    div_rect_ref = nabla_divergence(ur_da_t, vr_da_t, grid=rect_grid)
    div_rect_mix = nabla_divergence(ur_da_t, vr.T.copy(), grid=rect_grid)
    np.testing.assert_allclose(
        div_rect_mix.values, div_rect_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    with pytest.raises(ValueError):
        nabla_divergence(ur_da_t, vr, grid=rect_grid)


def test_mass_correction_mixed_transposed_dataarray_and_ndarray() -> None:
    grid, lat12, lon12, u, v, lnsp, orog = _square_latlon_fixtures()

    # 1. spectral_flux_divergence: square (12, 12) transposed DataArray + ndarray
    fx_da_t = xr.DataArray(
        u.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    fy_da_t = xr.DataArray(
        v.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    sdiv_ref = spectral_flux_divergence(fx_da_t, fy_da_t, grid=grid)
    sdiv_mix = spectral_flux_divergence(fx_da_t, v.T.copy(), grid=grid)
    assert sdiv_mix.dims == ("longitude", "latitude")
    np.testing.assert_allclose(
        sdiv_mix.values, sdiv_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. diagnose_gpmasscor: exact #439 MRE (square 12x12 transposed DataArray + ndarray orog)
    lnsp_da_t = xr.DataArray(
        lnsp.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    orog_da_t = xr.DataArray(
        orog.T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    mc_ref = diagnose_gpmasscor(
        lnsp_da_t, orog=orog_da_t, mass_target=101000.0, grid=grid
    )
    mc_mix = diagnose_gpmasscor(
        lnsp_da_t, orog=orog.T.copy(), mass_target=101000.0, grid=grid
    )
    for k in ("delta_ps", "ps_corrected", "lnsp_corrected", "weights"):
        assert mc_mix[k].dims == ("longitude", "latitude")
        np.testing.assert_allclose(
            mc_mix[k].values, mc_ref[k].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
    np.testing.assert_allclose(
        mc_mix["dm"].values, mc_ref["dm"].values, rtol=1e-12, atol=1e-12
    )

    # 3. 3D transposed DataArray ("longitude", "time", "latitude") + 2D spatial-only (lon, lat) ndarray orog
    lnsp_3 = np.stack([lnsp, lnsp + 0.002, lnsp - 0.001], axis=0)
    lnsp_3_perm = np.moveaxis(lnsp_3, 2, 0).copy()  # (lon, time, lat)
    lnsp_3_da = xr.DataArray(
        lnsp_3_perm,
        dims=("longitude", "time", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    mc3_ref = diagnose_gpmasscor(
        lnsp_3_da, orog=orog_da_t, mass_target=101000.0, grid=grid
    )
    mc3_mix = diagnose_gpmasscor(
        lnsp_3_da, orog=orog.T.copy(), mass_target=101000.0, grid=grid
    )
    for k in ("delta_ps", "ps_corrected", "weights"):
        assert mc3_mix[k].dims == ("longitude", "time", "latitude")
        np.testing.assert_allclose(
            mc3_mix[k].values, mc3_ref[k].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 4. solve_spherical_poisson transposed DataArray sanity
    rhs_da_t = xr.DataArray(
        (u - u.mean()).T.copy(),
        dims=("longitude", "latitude"),
        coords={"longitude": lon12, "latitude": lat12},
    )
    sp_res = solve_spherical_poisson(rhs_da_t, grid=grid)
    assert sp_res["chi"].dims == ("longitude", "latitude")

    if _HAS_DASK:
        import dask.array as da

        lnsp_da_dask = xr.DataArray(
            da.from_array(lnsp.T.copy(), chunks=(6, 6)),
            dims=("longitude", "latitude"),
            coords={"longitude": lon12, "latitude": lat12},
        )
        mc_dask_mix = diagnose_gpmasscor(
            lnsp_da_dask, orog=orog.T.copy(), mass_target=101000.0, grid=grid
        )
        np.testing.assert_allclose(
            mc_dask_mix["delta_ps"].compute().values,
            mc_ref["delta_ps"].values,
            rtol=1e-12,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# (c) curvilinear_rotation_angles: NaN-adjacent one-sided finite differences
# ---------------------------------------------------------------------------


def test_curvilinear_rotation_angles_nan_adjacent_one_sided_tangent() -> None:
    curv_rot = load_native_fn("curvilinear_rotation_angles")
    ny, nx = 5, 5
    iy_idx, ix_idx = np.meshgrid(
        np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij"
    )
    # Sheared non-orthogonal curvilinear grid so e_x is NOT perpendicular to e_y.
    lats_deg = -10.0 + 5.0 * iy_idx + 2.5 * ix_idx
    lons_deg = 20.0 + 5.0 * ix_idx - 2.0 * iy_idx
    lats_rad = np.deg2rad(lats_deg)
    lons_rad = np.deg2rad(lons_deg)

    # Corrupt right neighbor (2, 3) with NaN; node (2, 2) must use backward tangent (p(2,2) - p(2,1))
    lats_nan = lats_rad.copy()
    lons_nan = lons_rad.copy()
    lats_nan[2, 3] = np.nan
    lons_nan[2, 3] = np.nan

    ca_got, sa_got = curv_rot(lats_nan, lons_nan, periodic_x=False)

    # Expected one-sided backward tangent at (2, 2): identical to setting nx=3 so (2, 2) is at right boundary
    ca_ref_bwd, sa_ref_bwd = curv_rot(
        lats_rad[:, :3], lons_rad[:, :3], periodic_x=False
    )
    np.testing.assert_allclose(ca_got[2, 2], ca_ref_bwd[2, 2], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(sa_got[2, 2], sa_ref_bwd[2, 2], rtol=1e-14, atol=1e-14)

    # Also test left neighbor NaN at (2, 1) -> (2, 2) uses forward tangent (p(2,3) - p(2,2))
    lats_nan_l = lats_rad.copy()
    lons_nan_l = lons_rad.copy()
    lats_nan_l[2, 1] = np.nan
    lons_nan_l[2, 1] = np.nan
    ca_got_l, sa_got_l = curv_rot(lats_nan_l, lons_nan_l, periodic_x=False)
    ca_ref_fwd, sa_ref_fwd = curv_rot(
        lats_rad[:, 2:], lons_rad[:, 2:], periodic_x=False
    )
    np.testing.assert_allclose(ca_got_l[2, 2], ca_ref_fwd[2, 0], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(sa_got_l[2, 2], sa_ref_fwd[2, 0], rtol=1e-14, atol=1e-14)

    # Non-trivial sanity: CurvilinearGrid wrapper runs cleanly on sheared coordinates
    cg = curvilinear_grid(lats_deg, lons_deg, periodic_x=False)
    assert cg.ny == ny and cg.nx == nx


# ---------------------------------------------------------------------------
# (d) vector.py: uv_to_cartesian_3d & cartesian_3d_to_uv chunks={...} & dim order
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_DASK, reason="dask not installed")
def test_vector_cartesian_dask_chunks_and_dim_restoration_with_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dask.array as da

    rng = np.random.default_rng(4390)
    u_np = rng.normal(scale=10.0, size=(4, 8, 16))
    v_np = rng.normal(scale=10.0, size=(4, 8, 16))
    t_coord = np.arange(4)

    # Reference eager canonical output
    vx_ref, vy_ref, vz_ref = uv_to_cartesian_3d(u_np, v_np, grid="F4")
    u_rt_ref, v_rt_ref = cartesian_3d_to_uv(vx_ref, vy_ref, vz_ref, grid="F4")

    # 1. Trailing horizontal dims ("t", "latitude", "longitude") with single-chunk Dask input + chunks={"t": 1}
    u_d = xr.DataArray(
        da.from_array(u_np, chunks=(4, 8, 16)),
        dims=("t", "latitude", "longitude"),
        coords={"t": t_coord},
    )
    v_d = xr.DataArray(
        da.from_array(v_np, chunks=(4, 8, 16)),
        dims=("t", "latitude", "longitude"),
        coords={"t": t_coord},
    )

    orig_load = vec_mod._load_vector_fn
    calls = {"uv": 0, "cart": 0}

    def _spy_load(name: str):
        real = orig_load(name)

        def _wrapped(*args, **kwargs):
            if name == "uv_to_cartesian_3d":
                calls["uv"] += 1
            elif name == "cartesian_3d_to_uv":
                calls["cart"] += 1
            return real(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(vec_mod, "_load_vector_fn", _spy_load)

    vx, vy, vz = uv_to_cartesian_3d(u_d, v_d, grid="F4", chunks={"t": 1})
    assert vx.dims == ("t", "latitude", "longitude")
    assert vx.chunks[0] == (1, 1, 1, 1)
    assert vy.chunks[0] == (1, 1, 1, 1)
    assert vz.chunks[0] == (1, 1, 1, 1)
    vx_c, vy_c, vz_c = da.compute(vx, vy, vz)
    np.testing.assert_allclose(
        vx_c.values, vx_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vy_c.values, vy_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vz_c.values, vz_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert calls["uv"] == 4

    # Re-chunk back to chunks={"t": 2} inside cartesian_3d_to_uv
    u_out, v_out = cartesian_3d_to_uv(vx, vy, vz, grid="F4", chunks={"t": 2})
    assert u_out.dims == ("t", "latitude", "longitude")
    assert u_out.chunks[0] == (2, 2)
    assert v_out.chunks[0] == (2, 2)
    u_c, v_c = da.compute(u_out, v_out)
    np.testing.assert_allclose(
        u_c.values, u_rt_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        v_c.values, v_rt_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert calls["cart"] == 2

    # 2. Non-trailing horizontal dims ("latitude", "t", "longitude") -> must restore u.dims AND apply chunks={"t": 1}
    u_nt_np = np.moveaxis(u_np, 1, 0).copy()
    v_nt_np = np.moveaxis(v_np, 1, 0).copy()
    u_nt = xr.DataArray(
        da.from_array(u_nt_np, chunks=(8, 4, 16)),
        dims=("latitude", "t", "longitude"),
        coords={"t": t_coord},
    )
    v_nt = xr.DataArray(
        da.from_array(v_nt_np, chunks=(8, 4, 16)),
        dims=("latitude", "t", "longitude"),
        coords={"t": t_coord},
    )
    calls["uv"] = 0
    calls["cart"] = 0
    vx_nt, vy_nt, vz_nt = uv_to_cartesian_3d(u_nt, v_nt, grid="F4", chunks={"t": 1})
    assert vx_nt.dims == ("latitude", "t", "longitude")
    assert vx_nt.chunksizes["t"] == (1, 1, 1, 1)
    vx_nt_c, vy_nt_c, vz_nt_c = da.compute(vx_nt, vy_nt, vz_nt)
    np.testing.assert_allclose(
        np.moveaxis(vx_nt_c.values, 1, 0),
        vx_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        np.moveaxis(vy_nt_c.values, 1, 0),
        vy_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        np.moveaxis(vz_nt_c.values, 1, 0),
        vz_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert calls["uv"] == 4

    u_nt_out, v_nt_out = cartesian_3d_to_uv(
        vx_nt, vy_nt, vz_nt, grid="F4", chunks={"t": 2}
    )
    assert u_nt_out.dims == ("latitude", "t", "longitude")
    assert u_nt_out.chunksizes["t"] == (2, 2)
    u_nt_c, v_nt_c = da.compute(u_nt_out, v_nt_out)
    np.testing.assert_allclose(
        np.moveaxis(u_nt_c.values, 1, 0),
        u_rt_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        np.moveaxis(v_nt_c.values, 1, 0),
        v_rt_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert calls["cart"] == 2

    # 3. Explicit lats/lons (parsed=None) with non-trailing ("latitude", "t", "longitude") + axis=(0, 2) + chunks={"t": 1}
    from fullpos.grids import gaussian_latitudes, parse_grid, regular_longitudes

    f4 = parse_grid("F4")
    lat2d, lon2d = np.meshgrid(
        gaussian_latitudes(f4.nlat), regular_longitudes(f4.work_nlon), indexing="ij"
    )
    calls["uv"] = 0
    calls["cart"] = 0
    vx_ll, vy_ll, vz_ll = uv_to_cartesian_3d(
        u_nt, v_nt, lats=lat2d, lons=lon2d, axis=(0, 2), chunks={"t": 1}
    )
    assert vx_ll.dims == ("latitude", "t", "longitude")
    assert vx_ll.chunksizes["t"] == (1, 1, 1, 1)
    vx_ll_c, _, _ = da.compute(vx_ll, vy_ll, vz_ll)
    np.testing.assert_allclose(
        np.moveaxis(vx_ll_c.values, 1, 0),
        vx_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert calls["uv"] == 4
    u_ll_out, _ = cartesian_3d_to_uv(
        vx_ll, vy_ll, vz_ll, lats=lat2d, lons=lon2d, axis=(0, 2), chunks={"t": 2}
    )
    assert u_ll_out.dims == ("latitude", "t", "longitude")
    assert u_ll_out.chunksizes["t"] == (2, 2)
    u_ll_c, _ = da.compute(u_ll_out, u_ll_out)
    np.testing.assert_allclose(
        np.moveaxis(u_ll_c.values, 1, 0),
        u_rt_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert calls["cart"] == 2

    # 4. Invalid chunks must be rejected rather than silently ignored
    for bad_chunks in ({"missing_dim": 1}, {"t": 0}, {"t": -1}, {"t": True}):
        with pytest.raises(ValueError):
            uv_to_cartesian_3d(u_d, v_d, grid="F4", chunks=bad_chunks)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cartesian_3d_to_uv(vx, vy, vz, grid="F4", chunks=bad_chunks)  # type: ignore[arg-type]


def test_vector_cartesian_eager_non_trailing_dim_restoration_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(4391)
    u_np = rng.normal(scale=8.0, size=(3, 8, 16))
    v_np = rng.normal(scale=8.0, size=(3, 8, 16))
    vx_ref, vy_ref, vz_ref = uv_to_cartesian_3d(u_np, v_np, grid="F4")

    # Transposed ("longitude", "t", "latitude") eager DataArray
    u_perm = np.transpose(u_np, (2, 0, 1)).copy()
    v_perm = np.transpose(v_np, (2, 0, 1)).copy()
    u_da = xr.DataArray(u_perm, dims=("longitude", "t", "latitude"))
    v_da = xr.DataArray(v_perm, dims=("longitude", "t", "latitude"))

    orig_load = vec_mod._load_vector_fn
    slab_calls = {"uv": 0, "cart": 0}

    def _spy_load(name: str):
        real = orig_load(name)

        def _wrapped(*args, **kwargs):
            if name == "uv_to_cartesian_3d":
                slab_calls["uv"] += 1
            elif name == "cartesian_3d_to_uv":
                slab_calls["cart"] += 1
            return real(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(vec_mod, "_load_vector_fn", _spy_load)

    vx, vy, vz = uv_to_cartesian_3d(u_da, v_da, grid="F4", chunks={"t": 1})
    assert slab_calls["uv"] == 3
    assert vx.dims == ("longitude", "t", "latitude")
    assert vy.dims == ("longitude", "t", "latitude")
    assert vz.dims == ("longitude", "t", "latitude")
    np.testing.assert_allclose(
        np.transpose(vx.values, (1, 2, 0)),
        vx_ref,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    u_rt, v_rt = cartesian_3d_to_uv(vx, vy, vz, grid="F4", chunks={"t": 1})
    assert slab_calls["cart"] == 3
    assert u_rt.dims == ("longitude", "t", "latitude")
    assert v_rt.dims == ("longitude", "t", "latitude")
    np.testing.assert_allclose(
        u_rt.values, u_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        v_rt.values, v_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    with pytest.raises(ValueError):
        uv_to_cartesian_3d(u_da, v_da, grid="F4", chunks={"bad_dim": 1})

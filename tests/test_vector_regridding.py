from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    cartesian_3d_to_uv,
    load_weights,
    regrid_values,
    regrid_vector,
    save_weights,
    uv_to_cartesian_3d,
    vector_interpolate,
)
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    curvilinear_grid,
    healpix_grid,
    lambert_conformal_grid,
    mercator_grid,
    octahedral_pl,
    polar_stereographic_grid,
    regular_latlon_grid,
    rotated_latlon_grid,
    unstructured_grid,
)
from fullpos.interpolation.horizontal import rotate_winds_to_grid


def _cross_polar_wind(lats_deg: np.ndarray, lons_deg: np.ndarray, omega: float = 25.0):
    """Divergence-free solid-body cross-polar flow Omega = (0, omega, 0)."""
    lat = np.deg2rad(lats_deg)
    lon = np.deg2rad(lons_deg)
    u = -omega * np.sin(lat) * np.sin(lon)
    v = -omega * np.cos(lon)
    return u, v


def _zonal_solid_body_wind(lats_deg: np.ndarray, omega: float = 30.0):
    """Pure zonal solid-body super-rotation u = omega * cos(lat), v = 0."""
    lat = np.deg2rad(lats_deg)
    u = omega * np.cos(lat)
    v = np.zeros_like(u)
    return u, v


def test_pep562_lazy_import_vector_exports() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos
blocked = sorted(
    {"numpy", "xarray", "pandas", "dask", "scipy", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports on `import fullpos`: {blocked}"
for sym in ("regrid_vector", "vector_interpolate", "uv_to_cartesian_3d", "cartesian_3d_to_uv"):
    assert sym in fullpos.__all__
    assert callable(getattr(fullpos, sym))
blocked_after = sorted(
    {"xarray", "pandas", "dask", "scipy", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_after, f"unexpected eager imports after resolving vector symbols: {blocked_after}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_uv_cartesian_3d_roundtrip_including_poles(dtype: np.dtype) -> None:
    lats = np.array([-90.0, -89.999, -45.0, 0.0, 45.0, 89.999, 90.0], dtype=np.float64)
    lons = np.array([0.0, 37.5, 90.0, 180.0, 270.0, 315.0, 360.0], dtype=np.float64)
    rng = np.random.default_rng(7)
    u = rng.normal(loc=5.0, scale=15.0, size=(3, 2, lats.size)).astype(dtype)
    v = rng.normal(loc=-3.0, scale=12.0, size=(3, 2, lats.size)).astype(dtype)

    vx, vy, vz = uv_to_cartesian_3d(u, v, lats=lats, lons=lons)
    assert vx.dtype == dtype and vy.dtype == dtype and vz.dtype == dtype
    assert vx.shape == u.shape

    u_rt, v_rt = cartesian_3d_to_uv(vx, vy, vz, lats=lats, lons=lons)
    assert u_rt.dtype == dtype and v_rt.dtype == dtype
    tol = 1.0e-5 if dtype == np.float32 else 1.0e-13
    np.testing.assert_allclose(u_rt, u, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_rt, v, rtol=tol, atol=tol)

    # xarray DataArray round-trip on O8
    u_da = xr.DataArray(
        np.ones((2, 208), dtype=dtype) * 12.0,
        dims=("time", "values"),
        coords={"time": [0, 1]},
        name="u",
    )
    v_da = xr.DataArray(
        np.ones((2, 208), dtype=dtype) * -7.0,
        dims=("time", "values"),
        coords={"time": [0, 1]},
        name="v",
    )
    vx_da, vy_da, vz_da = uv_to_cartesian_3d(u_da, v_da, grid="O4")
    assert isinstance(vx_da, xr.DataArray) and vx_da.dims == ("time", "values")
    u_da_rt, v_da_rt = cartesian_3d_to_uv(vx_da, vy_da, vz_da, grid="O4")
    np.testing.assert_allclose(u_da_rt.values, u_da.values, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_da_rt.values, v_da.values, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cross_polar_and_solid_body_zero_azimuth_distortion_at_poles(
    dtype: np.dtype,
) -> None:
    src = "O16"
    from fullpos.grids import parse_grid
    from fullpos.interpolation.regridder import _target_latlon_rad_1d

    s_lat_rad, s_lon_rad = _target_latlon_rad_1d(parse_grid(src))
    s_lat_deg = np.rad2deg(s_lat_rad)
    s_lon_deg = np.rad2deg(s_lon_rad)

    # 1) Cross-polar solid-body flow onto exact North & South Pole targets
    u_src, v_src = _cross_polar_wind(s_lat_deg, s_lon_deg, omega=20.0)
    u_src = u_src.astype(dtype)
    v_src = v_src.astype(dtype)

    poles = unstructured_grid(
        np.array([90.0, -90.0]),
        np.array([0.0, 0.0]),
        name="poles",
    )
    poles_cap = unstructured_grid(
        np.array([90.0, 80.0, 80.0, 80.0, 80.0, -80.0, -80.0, -80.0, -80.0, -90.0]),
        np.array([0.0, 0.0, 90.0, 180.0, 270.0, 0.0, 90.0, 180.0, 270.0, 0.0]),
        name="poles_cap",
    )

    tol = 1.0e-5 if dtype == np.float32 else 1.0e-13

    for method, tgt_g, kw in [
        ("bilinear", poles, {"polar_mode": "slextpol"}),
        ("voronoi", poles_cap, {}),
        ("knn", poles, {"k": 20, "weighting": "uniform"}),
    ]:
        u_vec, v_vec = regrid_vector(
            u_src,
            v_src,
            source_grid=src,
            target_grid=tgt_g,
            method=method,
            **kw,
        )
        # Scalar regridding of (u, v) fails catastrophically at the poles (cancels to ~0)
        u_sca = regrid_values(
            u_src, source_grid=src, target_grid=tgt_g, method=method, **kw
        )
        v_sca = regrid_values(
            v_src, source_grid=src, target_grid=tgt_g, method=method, **kw
        )
        idx_poles = [0, -1]
        assert np.max(np.hypot(u_sca[idx_poles], v_sca[idx_poles])) < 1.0e-4, (
            f"{method} scalar unexpectedly nonzero"
        )

        # 3D Cartesian vector preserves exact cross-polar azimuth (u == 0, v < 0 at both poles)
        assert np.all(np.abs(u_vec[idx_poles]) <= tol), (
            f"{method} polar zonal leakage: {u_vec[idx_poles]}"
        )
        assert v_vec[0] < -19.0 and v_vec[-1] < -19.0

    # 2) Same-grid / identity-point / nearest solid-body preservation across +-90 deg
    ll_poles = regular_latlon_grid(
        latitudes=np.array([90.0, 45.0, 0.0, -45.0, -90.0]),
        longitudes=np.array([0.0, 90.0, 180.0, 270.0]),
        name="ll_poles",
    )
    la2d, lo2d = np.meshgrid(
        ll_poles.lat_values(), ll_poles.lon_values(), indexing="ij"
    )
    u_cp, v_cp = _cross_polar_wind(la2d, lo2d, omega=25.0)
    u_zb, v_zb = _zonal_solid_body_wind(la2d, omega=30.0)
    u_stack = np.stack([u_cp, u_zb], axis=0).astype(dtype)
    v_stack = np.stack([v_cp, v_zb], axis=0).astype(dtype)

    # Shifted longitude representation of identical pole points -> scalar fails at poles,
    # whereas 3D Cartesian vector preserves exact vector components to machine precision.
    poles_shifted = unstructured_grid(
        np.array([90.0, 90.0, -90.0, -90.0]),
        np.array([0.0, 90.0, 45.0, 180.0]),
        name="poles_shifted",
    )
    u_exact, v_exact = _cross_polar_wind(
        poles_shifted.lats, poles_shifted.lons, omega=25.0
    )
    u_z_exact, v_z_exact = _zonal_solid_body_wind(poles_shifted.lats, omega=30.0)

    u_out, v_out = vector_interpolate(
        u_stack,
        v_stack,
        source_grid=ll_poles,
        target_grid=poles_shifted,
        method="nearest",
    )
    np.testing.assert_allclose(u_out[0], u_exact, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_out[0], v_exact, rtol=tol, atol=tol)
    np.testing.assert_allclose(u_out[1], u_z_exact, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_out[1], v_z_exact, rtol=tol, atol=tol)


def test_all_six_grid_families_and_all_weight_engines_parity() -> None:
    g_oct = "O8"
    g_reg = "F8"
    g_classic = classic_reduced_grid_from_pl(8, octahedral_pl(8))
    g_ll = "LL30.0"
    g_hp = healpix_grid(4, order="nested")
    g_proj = lambert_conformal_grid(
        nx=8, ny=6, dx=50_000.0, dy=50_000.0, lat1=30.0, lat2=60.0, lat0=45.0, lon0=10.0
    )
    curv_lats, curv_lons = np.meshgrid(
        np.linspace(-40.0, 40.0, 7), np.linspace(0.0, 90.0, 9), indexing="ij"
    )
    g_curv = curvilinear_grid(curv_lats, curv_lons, periodic_x=False, name="curv7x9")
    g_unstr = unstructured_grid(
        np.array([-20.0, -20.0, 20.0, 20.0, 0.0]),
        np.array([10.0, 50.0, 50.0, 10.0, 30.0]),
        triangles=np.array(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.uint32
        ),
        cell_areas=np.array([1.0, 1.0, 1.0, 1.0, 0.5]),
        name="tri5",
    )

    cases = [
        (g_oct, g_ll, "bilinear", {}),
        (g_reg, g_hp, "bilinear", {}),
        (g_reg, g_ll, "quadratic12", {"polar_mode": "slextpol"}),
        (g_classic, g_proj, "nearest", {}),
        (g_reg, g_ll, "average", {"average_radius": 2}),
        (g_oct, g_ll, "conservative", {}),
        (g_ll, g_hp, "conservative2", {}),
        (g_unstr, g_ll, "voronoi", {}),
        (g_unstr, g_curv, "knn", {"k": 3, "weighting": "inverse_distance"}),
        (g_curv, g_ll, "fe", {}),
        (g_ll, g_unstr, "bilinear", {}),
    ]

    from fullpos.interpolation.regridder import _target_latlon_rad_1d

    for src, tgt, method, kw in cases:
        rg = Regridder(src, tgt, method=method, **kw)
        s_lat_rad, s_lon_rad = _target_latlon_rad_1d(rg.source_grid)
        u_cp, v_cp = _cross_polar_wind(
            np.rad2deg(s_lat_rad), np.rad2deg(s_lon_rad), omega=18.0
        )
        u_zb, v_zb = _zonal_solid_body_wind(np.rad2deg(s_lat_rad), omega=22.0)
        u_in = np.stack(
            [u_cp.reshape(rg.source_shape), u_zb.reshape(rg.source_shape)], axis=0
        )
        v_in = np.stack(
            [v_cp.reshape(rg.source_shape), v_zb.reshape(rg.source_shape)], axis=0
        )

        u_out, v_out = regrid_vector(
            u_in,
            v_in,
            source_grid=src,
            target_grid=tgt,
            method=method,
            **kw,
        )
        assert u_out.shape == (2, *rg.target_shape)
        assert v_out.shape == (2, *rg.target_shape)

        # Reference via explicit Python 3D Cartesian -> scalar regrid -> back to UV
        vx, vy, vz = uv_to_cartesian_3d(u_in, v_in, grid=rg.source_grid)
        vx_r = rg.regrid_values(vx)
        vy_r = rg.regrid_values(vy)
        vz_r = rg.regrid_values(vz)
        u_ref, v_ref = cartesian_3d_to_uv(vx_r, vy_r, vz_r, grid=rg.target_grid)

        np.testing.assert_allclose(
            u_out, u_ref, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
        )
        np.testing.assert_allclose(
            v_out, v_ref, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
        )


@pytest.mark.parametrize(
    "policy",
    [
        "missing_if_all_missing",
        "missing_if_any_missing",
        "missing_if_heaviest_missing",
        "heaviest",
    ],
)
def test_coupled_uv_nonlinear_missing_value_policies(
    tmp_path: Path, policy: str
) -> None:
    u = np.full((2, 8, 16), 12.0, dtype=np.float64)
    v = np.full((2, 8, 16), -5.0, dtype=np.float64)
    # Field 0: only u is NaN at (2, 4), v is finite!
    u[0, 2, 4] = np.nan
    # Field 1: only v is NaN at (5, 9), u is finite!
    v[1, 5, 9] = np.nan

    u_out, v_out = regrid_vector(
        u,
        v,
        source_grid="F4",
        target_grid="LL45.0",
        method="bilinear",
        polar_mode="slextpol",
        nonlinear=policy,
    )
    # Coupled validity: u_out and v_out MUST have identical NaN masks
    np.testing.assert_array_equal(np.isnan(u_out), np.isnan(v_out))

    # Compare against explicit coupled Cartesian reference on CSR weights
    vx, vy, vz = uv_to_cartesian_3d(u, v, grid="F4")
    assert np.isnan(vx[0, 2, 4]) and np.isnan(vy[0, 2, 4]) and np.isnan(vz[0, 2, 4])
    assert np.isnan(vx[1, 5, 9]) and np.isnan(vy[1, 5, 9]) and np.isnan(vz[1, 5, 9])

    rg_base = Regridder("F4", "LL45.0", method="bilinear", polar_mode="slextpol")
    wpath = tmp_path / "f4_ll45_vec.fpw"
    save_weights(rg_base, wpath)
    rg = load_weights(wpath, mmap=False, nonlinear=policy)
    try:
        u_ref, v_ref = cartesian_3d_to_uv(rg(vx), rg(vy), rg(vz), grid="LL45.0")
    finally:
        rg.close()
    np.testing.assert_allclose(u_out, u_ref, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)
    np.testing.assert_allclose(v_out, v_ref, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)

    # Also test runtime src_mask coupled masking on an active stencil node (col 6 -> 135 deg)
    mask = np.ones((8, 16), dtype=bool)
    mask[3, 6] = False
    u_m, v_m = regrid_vector(
        np.full((8, 16), 8.0),
        np.full((8, 16), 3.0),
        source_grid="F4",
        target_grid="LL45.0",
        method="bilinear",
        nonlinear=policy,
        src_mask=mask,
    )
    np.testing.assert_array_equal(np.isnan(u_m), np.isnan(v_m))
    if policy == "missing_if_any_missing":
        assert np.isnan(u_m).any()


def test_grid_azimuth_rotation_roundtrip_projected_and_curvilinear() -> None:
    proj_grids = [
        lambert_conformal_grid(
            nx=9,
            ny=7,
            dx=25_000.0,
            dy=25_000.0,
            lat1=30.0,
            lat2=60.0,
            lat0=45.0,
            lon0=10.0,
        ),
        mercator_grid(
            nx=8, ny=6, dx=25_000.0, dy=25_000.0, lat_ts=20.0, lat0=0.0, lon0=100.0
        ),
        polar_stereographic_grid(
            nx=9,
            ny=9,
            dx=50_000.0,
            dy=50_000.0,
            lat_ts=60.0,
            lon0=20.0,
            north_pole=True,
        ),
        rotated_latlon_grid(
            nx=9,
            ny=7,
            dlat=1.0,
            dlon=1.0,
            rlat_start=-3.0,
            rlon_start=-4.0,
            south_pole_lat=-35.0,
            south_pole_lon=15.0,
        ),
    ]

    for pg in proj_grids:
        lats_deg, lons_deg, _, _, _ = pg.latlon_and_rotation()
        u_geo, v_geo = _cross_polar_wind(lats_deg, lons_deg, omega=20.0)
        u_grid, v_grid = regrid_vector(
            u_geo,
            v_geo,
            source_grid=pg,
            target_grid=pg,
            method="nearest",
            rotate_to_grid=True,
        )
        u_exp, v_exp = rotate_winds_to_grid(u_geo, v_geo, pg, inverse=False)
        np.testing.assert_allclose(u_grid, u_exp, rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(v_grid, v_exp, rtol=1.0e-12, atol=1.0e-12)

        u_rt, v_rt = regrid_vector(
            u_grid,
            v_grid,
            source_grid=pg,
            target_grid=pg,
            method="nearest",
            rotate_from_grid=True,
            rotate_to_grid=False,
        )
        np.testing.assert_allclose(u_rt, u_geo, rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(v_rt, v_geo, rtol=1.0e-12, atol=1.0e-12)

    # CurvilinearGrid constructed from RotatedLatLon coordinates
    rot_pg = proj_grids[-1]
    r_lats, r_lons, _, _, _ = rot_pg.latlon_and_rotation()
    g_curv = curvilinear_grid(r_lats, r_lons, periodic_x=False, name="rot_curv")
    u_geo, v_geo = _cross_polar_wind(r_lats, r_lons, omega=15.0)
    u_cg, v_cg = regrid_vector(
        u_geo,
        v_geo,
        source_grid=g_curv,
        target_grid=g_curv,
        method="fe",
        rotate_to_grid=True,
    )
    # Vector magnitude must be conserved everywhere
    np.testing.assert_allclose(
        np.hypot(u_cg, v_cg), np.hypot(u_geo, v_geo), rtol=1.0e-12, atol=1.0e-12
    )
    # Interior azimuth must match RotatedLatLon analytical rotation
    u_pg, v_pg = rotate_winds_to_grid(u_geo, v_geo, rot_pg, inverse=False)
    np.testing.assert_allclose(
        u_cg[2:-2, 2:-2], u_pg[2:-2, 2:-2], rtol=1.0e-4, atol=1.0e-4
    )
    np.testing.assert_allclose(
        v_cg[2:-2, 2:-2], v_pg[2:-2, 2:-2], rtol=1.0e-4, atol=1.0e-4
    )
    # Exact round-trip back to geographic
    u_back, v_back = regrid_vector(
        u_cg,
        v_cg,
        source_grid=g_curv,
        target_grid=g_curv,
        method="fe",
        rotate_from_grid=True,
        rotate_to_grid=False,
    )
    np.testing.assert_allclose(u_back, u_geo, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(v_back, v_geo, rtol=1.0e-12, atol=1.0e-12)


def test_regridder_apply_vector_fpw_mmap_dask_and_xarray(tmp_path: Path) -> None:
    dask_array = pytest.importorskip("dask.array")

    rg = Regridder(
        "O8",
        "LL30.0",
        method="bilinear",
        polar_mode="slextpol",
        nonlinear="missing_if_heaviest_missing",
    )
    wpath = tmp_path / "o8_ll30_bilinear.fpw"
    save_weights(rg, wpath)
    rg_mmap = load_weights(wpath, mmap=True, nonlinear="missing_if_heaviest_missing")

    try:
        from fullpos.interpolation.regridder import _target_latlon_rad_1d

        s_lat_rad, s_lon_rad = _target_latlon_rad_1d(rg.source_grid)
        u_base, v_base = _cross_polar_wind(
            np.rad2deg(s_lat_rad), np.rad2deg(s_lon_rad), omega=22.0
        )
        u_np = np.stack([u_base, 0.5 * u_base, -u_base], axis=0)
        v_np = np.stack([v_base, 0.5 * v_base, -v_base], axis=0)
        u_np[1, 10] = np.nan

        u_eager, v_eager = rg.apply_vector(u_np, v_np)
        u_mmap, v_mmap = rg_mmap.apply_vector(u_np, v_np)
        np.testing.assert_allclose(
            u_mmap, u_eager, rtol=1.0e-14, atol=1.0e-14, equal_nan=True
        )
        np.testing.assert_allclose(
            v_mmap, v_eager, rtol=1.0e-14, atol=1.0e-14, equal_nan=True
        )

        # Lazy Dask execution (including non-trailing horizontal axis)
        u_da = dask_array.from_array(u_np.T, chunks=(200, 2))
        v_da = dask_array.from_array(v_np.T, chunks=(200, 2))
        u_lazy, v_lazy = rg_mmap.apply_vector(u_da, v_da, axis=0)
        assert isinstance(u_lazy, dask_array.Array)
        assert isinstance(v_lazy, dask_array.Array)
        u_comp, v_comp = dask_array.compute(u_lazy, v_lazy)
        np.testing.assert_allclose(
            u_comp,
            u_eager.transpose(1, 2, 0),
            rtol=1.0e-14,
            atol=1.0e-14,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            v_comp,
            v_eager.transpose(1, 2, 0),
            rtol=1.0e-14,
            atol=1.0e-14,
            equal_nan=True,
        )

        # xarray DataArray & Dataset with CF metadata & grid_mapping hygiene
        g_proj = polar_stereographic_grid(
            nx=8, ny=8, dx=50_000.0, dy=50_000.0, lat_ts=60.0, lon0=0.0
        )
        da_u = xr.DataArray(
            u_np,
            dims=("time", "values"),
            coords={
                "time": [0, 1, 2],
                "crs": xr.Variable(
                    (), np.int32(0), {"grid_mapping_name": "latitude_longitude"}
                ),
            },
            attrs={
                "units": "m s-1",
                "standard_name": "eastward_wind",
                "GRIB_shortName": "u",
                "GRIB_paramId": 131,
                "GRIB_gridType": "reduced_gg",
                "GRIB_N": 8,
                "GRIB_pl": octahedral_pl(8),
                "grid_mapping": "crs",
            },
            name="u",
        )
        da_v = da_u.copy(data=v_np)
        da_v.name = "v"
        da_v.attrs["standard_name"] = "northward_wind"
        da_v.attrs["GRIB_shortName"] = "v"
        da_v.attrs["GRIB_paramId"] = 132

        ds = xr.Dataset(
            {
                "u": da_u,
                "v": da_v,
                "scalar": xr.DataArray(np.array([1.0, 2.0, 3.0]), dims=("time",)),
            },
            attrs={"Conventions": "CF-1.8", "GRIB_gridType": "reduced_gg"},
        )
        ds_out = regrid_vector(
            ds, target_grid=g_proj, method="bilinear", rotate_to_grid=True
        )
        assert isinstance(ds_out, xr.Dataset)
        assert "u" in ds_out and "v" in ds_out and "scalar" in ds_out
        assert ds_out["u"].dims == ("time", "y", "x")
        assert ds_out["u"].shape == (3, 8, 8)
        assert "crs" not in ds_out.coords
        assert "grid_mapping" not in ds_out["u"].attrs
        assert ds_out["u"].attrs["units"] == "m s-1"
        assert ds_out["u"].attrs["GRIB_paramId"] == 131
        assert ds_out["u"].attrs["GRIB_uvRelativeToGrid"] == 1
        assert ds_out["u"].attrs["fullpos_projection"] == "polar_stereographic"
        assert "cartesian_3d" == ds_out["u"].attrs["fullpos_vector_space"]
        assert "history" in ds_out.attrs

        # Lazy Dask-backed xarray DataArray
        da_u_dask = da_u.chunk({"time": 2, "values": 100})
        da_v_dask = da_v.chunk({"time": 2, "values": 100})
        u_da_lazy, v_da_lazy = rg_mmap.apply_vector(da_u_dask, da_v_dask)
        assert u_da_lazy.chunks is not None and v_da_lazy.chunks is not None
        np.testing.assert_allclose(
            u_da_lazy.compute().values,
            u_eager,
            rtol=1.0e-14,
            atol=1.0e-14,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            v_da_lazy.compute().values,
            v_eager,
            rtol=1.0e-14,
            atol=1.0e-14,
            equal_nan=True,
        )
    finally:
        rg_mmap.close()

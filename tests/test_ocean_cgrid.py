"""Comprehensive tests for Arakawa-C staggered ocean grid operators and regridding (Issue #26)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fullpos import (
    ArakawaCGrid,
    agrid_to_cgrid,
    cgrid_divergence,
    cgrid_to_agrid,
    cgrid_vorticity,
    regrid_staggered_vector,
)
from fullpos.grids import (
    curvilinear_grid,
    healpix_grid,
    lambert_conformal_grid,
    unstructured_grid,
)


def _make_orca_cgrid(
    ny: int = 16,
    nx: int = 24,
    *,
    north_fold: str = "F",
    with_coastlines: bool = True,
    lat_south: float = -70.0,
) -> ArakawaCGrid:
    """Build a synthetic tripolar ORCA-like Arakawa-C ocean grid with coastlines & island."""
    t_lat = np.zeros((ny, nx), dtype=np.float64)
    t_lon = np.zeros((ny, nx), dtype=np.float64)
    tmask = np.ones((ny, nx), dtype=bool)

    for j in range(ny):
        frac = j / float(ny - 1)
        lat_base = lat_south + (86.0 - lat_south) * frac
        for i in range(nx):
            if north_fold == "F" and j == ny - 1:
                i_sym = min(i, nx - 1 - i)
                ang = 180.0 * (i_sym + 0.5) / (nx / 2)
                sign = -1.0 if i < nx // 2 else 1.0
                t_lat[j, i] = 86.0
                t_lon[j, i] = (ang + (1.0 if sign > 0 else -1.0)) % 360.0
            elif north_fold == "T" and j == ny - 1:
                i_sym = (nx - i) % nx
                i_eff = min(i, i_sym)
                t_lat[j, i] = 86.0
                t_lon[j, i] = (360.0 * i_eff / nx) % 360.0
            else:
                lon = 360.0 * i / nx
                lon_r = np.deg2rad(lon)
                t_lat[j, i] = lat_base + 1.2 * frac * np.sin(2.0 * lon_r)
                t_lon[j, i] = (lon + 0.8 * frac * np.cos(2.0 * lon_r)) % 360.0

    if with_coastlines:
        tmask[0, :] = False  # Southern continent rim
        tmask[ny // 3 : ny // 3 + 2, nx // 3 : nx // 3 + 3] = False  # Mid-latitude island

    return ArakawaCGrid(
        t_lat,
        t_lon,
        tmask=tmask if with_coastlines else None,
        periodic_x=True,
        north_fold=north_fold,
        name=f"orca_syn_{north_fold}",
    )


def _cross_polar_geo(lat_deg: np.ndarray, lon_deg: np.ndarray, omega: float = 20.0):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    u = -omega * np.sin(lat) * np.sin(lon)
    v = -omega * np.cos(lon)
    return u, v


def test_pep562_lazy_import_and_exports() -> None:
    """``import fullpos`` must keep numpy/xarray/ocean_cgrid/_fullpos_rs unloaded."""
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "dask", "scipy", "fullpos.ocean", "fullpos.ocean_cgrid", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
syms = (
    "ArakawaCGrid",
    "cgrid_divergence",
    "cgrid_vorticity",
    "cgrid_to_agrid",
    "agrid_to_cgrid",
    "regrid_staggered_vector",
)
assert "ArakawaCGrid" in fullpos.__all__
for s in syms:
    assert s in fullpos._OBJECT_EXPORTS or s in fullpos._DEPRECATED_EXPORTS
assert "ocean_cgrid" in fullpos._LAZY_SUBMODULES
assert fullpos.ArakawaCGrid is fullpos.ocean.ArakawaCGrid
assert fullpos.regrid_staggered_vector is fullpos.ocean.regrid_staggered_vector
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("north_fold", ["none", "F", "T"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_discrete_div_curl_identities_and_gauss_theorem(
    north_fold: str, dtype: np.dtype
) -> None:
    """Verify div(curl(psi)) == 0, curl(grad(phi)) == 0, and Gauss divergence theorem."""
    ny, nx = 16, 24
    cg = _make_orca_cgrid(ny, nx, north_fold=north_fold, with_coastlines=True)

    # 1. Exact divergence-free streamfunction psi at F-points (zero on dry/coastal F-points)
    f_lat_r = np.deg2rad(cg.f_lat)
    f_lon_r = np.deg2rad(cg.f_lon)
    psi = np.where(
        cg.fmask,
        np.sin(2.0 * f_lat_r) * np.cos(3.0 * f_lon_r + 0.4),
        0.0,
    )
    if north_fold == "F":
        for i in range(nx):
            im = (2 * nx - 2 - i) % nx
            if i < im:
                psi[-1, im] = psi[-1, i]
    elif north_fold == "T":
        for i in range(nx):
            im = (nx - 1 - i) % nx
            psi[-1, i] = psi[-2, im]

    u_psi = np.full((2, ny, nx), 1.0e6, dtype=np.float64)
    v_psi = np.full((2, ny, nx), 1.0e6, dtype=np.float64)
    for k in range(2):
        scale = float(k + 1)
        psi_s = np.vstack([np.zeros((1, nx)), psi[:-1, :]])
        psi_w = np.roll(psi, 1, axis=1)
        u_psi[k, cg.umask] = (-scale * (psi - psi_s) / cg.e2u)[cg.umask]
        v_psi[k, cg.vmask] = (scale * (psi - psi_w) / cg.e1v)[cg.vmask]

    u_in = u_psi.astype(dtype)
    v_in = v_psi.astype(dtype)
    div = cgrid_divergence(u_in, v_in, cg)
    assert div.dtype == dtype
    assert div.shape == (2, ny, nx)
    assert np.all(np.isnan(div[:, ~cg.tmask]))
    tol_div = 1.0e-14 if dtype == np.float64 else 1.0e-8
    assert float(np.max(np.abs(div[:, cg.tmask]))) < tol_div

    # 2. Exact irrotational potential phi at T-points -> curl(grad(phi)) == 0
    t_lat_r = np.deg2rad(cg.t_lat)
    t_lon_r = np.deg2rad(cg.t_lon)
    phi = np.where(cg.tmask, np.cos(t_lat_r) * np.sin(2.0 * t_lon_r + 0.2), 1.0e6)
    if north_fold == "T":
        for i in range(nx):
            im = (nx - i) % nx
            if i < im and cg.tmask[-1, i]:
                phi[-1, im] = phi[-1, i]

    u_phi = np.full((ny, nx), 1.0e6, dtype=np.float64)
    v_phi = np.full((ny, nx), 1.0e6, dtype=np.float64)
    phi_e = np.roll(phi, -1, axis=1)
    u_phi[cg.umask] = ((phi_e - phi) / cg.e1u)[cg.umask]
    phi_n = np.zeros_like(phi)
    phi_n[:-1, :] = phi[1:, :]
    if north_fold == "F":
        phi_n[-1, :] = phi[-1, ::-1]
    elif north_fold == "T":
        for i in range(nx):
            phi_n[-1, i] = phi[-2, (nx - i) % nx]
    v_phi[cg.vmask] = ((phi_n - phi) / cg.e2v)[cg.vmask]

    vort_free = cgrid_vorticity(u_phi.astype(dtype), v_phi.astype(dtype), cg, coastline="free_slip")
    assert vort_free.dtype == dtype
    tol_vort = 1.0e-14 if dtype == np.float64 else 1.0e-9
    assert float(np.max(np.abs(vort_free[cg.fmask]))) < tol_vort

    # Coastline options: free_slip gives 0 on coastal F-points, no_slip gives non-zero shear,
    # masked gives NaN on all !fmask; dry sentinel 1e6 never leaks!
    vort_noslip = cgrid_vorticity(u_phi.astype(dtype), v_phi.astype(dtype), cg, coastline="no_slip")
    vort_masked = cgrid_vorticity(u_phi.astype(dtype), v_phi.astype(dtype), cg, coastline="masked")
    assert np.all(np.isfinite(vort_free[cg.fmask]))
    assert np.all(np.isnan(vort_masked[~cg.fmask]))
    assert float(np.nanmax(np.abs(vort_noslip))) < 1.0e-2  # 1e6 sentinel did NOT leak

    # 3. Discrete Gauss divergence theorem: sum_{wet} div * e1t * e2t == 0
    rng = np.random.default_rng(123)
    u_rand = np.where(cg.umask, rng.normal(0.0, 1.5, size=(ny, nx)), 1.0e6)
    v_rand = np.where(cg.vmask, rng.normal(0.0, 1.5, size=(ny, nx)), 1.0e6)
    if north_fold == "F":
        for i in range(nx // 2):
            im = nx - 1 - i
            if cg.vmask[-1, i] and cg.vmask[-1, im]:
                v_rand[-1, im] = -v_rand[-1, i] * (cg.e1v[-1, i] / cg.e1v[-1, im])
            else:
                v_rand[-1, i] = 0.0
                v_rand[-1, im] = 0.0
    elif north_fold == "none":
        v_rand[-1, :] = 0.0

    div_r = cgrid_divergence(u_rand.astype(dtype), v_rand.astype(dtype), cg)
    row_w = np.ones((ny, nx), dtype=np.float64)
    if north_fold == "T":
        row_w[-1, :] = 0.5
    gauss_sum = float(np.sum(np.where(cg.tmask, div_r * cg.e1t * cg.e2t * row_w, 0.0)))
    l1_flux = float(np.sum(np.where(cg.tmask, np.abs(div_r) * cg.e1t * cg.e2t * row_w, 0.0)))
    tol_gauss = 1.0e-13 if dtype == np.float64 else 1.0e-5
    assert abs(gauss_sum) <= tol_gauss * max(l1_flux, 1.0)


def test_e3_volume_transport_and_zero_coastline_bleed() -> None:
    """Verify optional e3u/e3v/e3t weighting and zero cross-coastline sentinel bleeding."""
    cg = _make_orca_cgrid(10, 16, north_fold="F", with_coastlines=True)
    rng = np.random.default_rng(9)
    e3t = 10.0 + rng.uniform(0.0, 5.0, size=cg.shape)
    e3u = 0.5 * (e3t + np.roll(e3t, -1, axis=1))
    e3v = np.where(np.arange(cg.ny)[:, None] < cg.ny - 1, 0.5 * (e3t + np.roll(e3t, -1, axis=0)), e3t)

    u = np.where(cg.umask, 0.8, 1.0e6)
    v = np.where(cg.vmask, -0.4, -1.0e6)
    div_vol = cgrid_divergence(u, v, cg, e3u=e3u, e3v=e3v, e3t=e3t)
    assert np.all(np.isnan(div_vol[~cg.tmask]))
    assert float(np.max(np.abs(div_vol[cg.tmask]))) < 1.0e-4  # no 1e6 bleed

    # cgrid_to_agrid zero bleeding with both zero_flux and wet_only
    ua_zf, va_zf = cgrid_to_agrid(u, v, cg, coastline_mode="zero_flux")
    ua_wo, va_wo = cgrid_to_agrid(u, v, cg, coastline_mode="wet_only")
    assert np.all(np.isnan(ua_zf[~cg.tmask])) and np.all(np.isnan(va_zf[~cg.tmask]))
    assert float(np.max(np.abs(ua_zf[cg.tmask]))) <= 0.8 + 1.0e-14
    assert float(np.max(np.abs(va_zf[cg.tmask]))) <= 0.4 + 1.0e-14
    # wet_only preserves constant velocity even right next to coastlines
    np.testing.assert_allclose(ua_wo[cg.tmask], 0.8, atol=1.0e-13)
    np.testing.assert_allclose(va_wo[cg.tmask], -0.4, atol=1.0e-13)


@pytest.mark.parametrize("north_fold", ["F", "T"])
def test_tripolar_agrid_to_cgrid_north_fold_symmetry_and_rotation(north_fold: str) -> None:
    """Verify geographic -> C-grid projection preserves tripolar north-fold sign symmetry."""
    cg = _make_orca_cgrid(14, 24, north_fold=north_fold, with_coastlines=False)
    ug, vg = _cross_polar_geo(cg.t_lat, cg.t_lon, omega=20.0)
    uc, vc = agrid_to_cgrid(ug, vg, cg, geographic=True)

    if north_fold == "F":
        # v[-1, nx-1-i] == -v[-1, i] across F-pivot seam
        np.testing.assert_allclose(vc[-1, ::-1], -vc[-1, :], atol=1.0e-12)
    else:
        # T-pivot: u[-1, nx-1-i] == -u[-1, i], v[-1, i] == -v[-2, (nx-i)%nx]
        np.testing.assert_allclose(uc[-1, ::-1], -uc[-1, :], atol=1.0e-12)
        for i in range(cg.nx):
            im = (cg.nx - i) % cg.nx
            np.testing.assert_allclose(vc[-1, i], -vc[-2, im], atol=1.0e-12)

    # Roundtrip C -> A (geographic) -> compare with input cross-polar wind across ALL rows including top fold j=ny-1
    ug_rt, vg_rt = cgrid_to_agrid(uc, vc, cg, rotate_to_geographic=True)
    sl = (slice(1, None), slice(None))
    np.testing.assert_allclose(ug_rt[sl], ug[sl], atol=1.6)
    np.testing.assert_allclose(vg_rt[sl], vg[sl], atol=1.6)
    # Specifically verify top fold row & pivots (j = ny - 1, i = 0, nx // 2)
    np.testing.assert_allclose(ug_rt[-1, :], ug[-1, :], atol=1.6)
    np.testing.assert_allclose(vg_rt[-1, :], vg[-1, :], atol=1.6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_regrid_staggered_vector_cross_polar_c2a_c2c_and_conservation(dtype: np.dtype) -> None:
    """Test C->A (all FullPos grid families), C->C, zero land bleeding, and conservation."""
    src_cg = _make_orca_cgrid(18, 36, north_fold="F", with_coastlines=True)
    ug, vg = _cross_polar_geo(src_cg.t_lat, src_cg.t_lon, omega=25.0)
    ug[~src_cg.tmask] = 1.0e6
    vg[~src_cg.tmask] = -1.0e6
    uc, vc = agrid_to_cgrid(ug, vg, src_cg, geographic=True, dry_value=1.0e6)
    uc = uc.astype(dtype)
    vc = vc.astype(dtype)

    # Multi-frame batching (2, ny, nx) with non-trailing axis=(1, 2) test
    uc2 = np.stack([uc, 0.5 * uc], axis=0)
    vc2 = np.stack([vc, 0.5 * vc], axis=0)

    # 1. C -> A across LL, O*, H*, ProjectedGrid, CurvilinearGrid, UnstructuredGrid
    targets = [
        ("LL30.0", "conservative"),
        ("O8", "conservative"),
        (healpix_grid(4), "conservative"),
        (
            lambert_conformal_grid(
                nx=8, ny=6, dx=100_000.0, dy=100_000.0, lat1=30.0, lat2=60.0, lat0=45.0, lon0=10.0
            ),
            "conservative",
        ),
        (
            curvilinear_grid(
                *np.meshgrid(np.linspace(-50.0, 50.0, 8), np.linspace(0.0, 330.0, 12), indexing="ij"),
                periodic_x=True,
            ),
            "fe",
        ),
        (
            unstructured_grid(np.array([0.0, 30.0, -30.0]), np.array([10.0, 100.0, 220.0])),
            "knn",
        ),
    ]
    for tgt, meth in targets:
        uo, vo = regrid_staggered_vector(
            uc2,
            vc2,
            source_grid=src_cg,
            target_grid=tgt,
            method=meth,
            coastline_mode="wet_only",
        )
        assert uo.dtype == dtype and vo.dtype == dtype
        assert uo.shape[0] == 2 and vo.shape == uo.shape
        # Zero 1e6 sentinel bleeding anywhere!
        finite = np.isfinite(uo)
        assert finite.any()
        assert float(np.max(np.abs(uo[finite]))) < 100.0
        assert float(np.max(np.abs(vo[finite]))) < 100.0
        np.testing.assert_array_equal(np.isfinite(uo), np.isfinite(vo))

    # 2. C -> C (fine ORCA C-grid -> coarser ORCA C-grid) preserving cross-polar flow & zero bleed
    tgt_cg = _make_orca_cgrid(12, 24, north_fold="F", with_coastlines=True)
    uc_t, vc_t = regrid_staggered_vector(
        uc2,
        vc2,
        source_grid=src_cg,
        target_grid=tgt_cg,
        method="conservative",
        coastline_mode="wet_only",
    )
    assert uc_t.dtype == dtype and vc_t.dtype == dtype
    assert uc_t.shape == (2, tgt_cg.ny, tgt_cg.nx)
    assert np.all(np.isnan(uc_t[:, ~tgt_cg.umask]))
    assert np.all(np.isnan(vc_t[:, ~tgt_cg.vmask]))
    assert float(np.nanmax(np.abs(uc_t))) < 100.0
    assert float(np.nanmax(np.abs(vc_t))) < 100.0
    # North-fold continuity on target C-grid
    if dtype == np.float64:
        for i in range(tgt_cg.nx // 2):
            im = tgt_cg.nx - 1 - i
            if tgt_cg.vmask[-1, i] and tgt_cg.vmask[-1, im]:
                np.testing.assert_allclose(vc_t[0, -1, im], -vc_t[0, -1, i], atol=1.0e-12)

    # 3. Volume/tracer transport & global 3D vector integral conservation on all-wet global C-grid -> F16
    cg_wet = _make_orca_cgrid(18, 36, north_fold="F", with_coastlines=False, lat_south=-88.0)
    ug_w, vg_w = _cross_polar_geo(cg_wet.t_lat, cg_wet.t_lon, omega=20.0)
    uc_w, vc_w = agrid_to_cgrid(ug_w, vg_w, cg_wet, geographic=True)
    # Regrid conservatively onto F16
    u_f16, v_f16 = regrid_staggered_vector(
        uc_w, vc_w, source_grid=cg_wet, target_grid="F16", method="conservative"
    )
    assert np.all(np.isfinite(u_f16)) and np.all(np.isfinite(v_f16))
    # Compare global area-weighted 3D Cartesian vector momentum
    from fullpos import grid_cell_areas, uv_to_cartesian_3d

    ua_src, va_src = cgrid_to_agrid(uc_w, vc_w, cg_wet, rotate_to_geographic=True)
    vx_s, vy_s, vz_s = uv_to_cartesian_3d(ua_src, va_src, lats=cg_wet.t_lat, lons=cg_wet.t_lon)
    vx_t, vy_t, vz_t = uv_to_cartesian_3d(u_f16, v_f16, grid="F16")
    a_s = cg_wet.cell_areas
    a_t = np.asarray(grid_cell_areas("F16")).reshape(vx_t.shape)
    mean_s = np.array([np.sum(a_s * c) / np.sum(a_s) for c in (vx_s, vy_s, vz_s)])
    mean_t = np.array([np.sum(a_t * c) / np.sum(a_t) for c in (vx_t, vy_t, vz_t)])
    np.testing.assert_allclose(mean_t, mean_s, atol=0.35)


def test_xarray_cf_metadata_and_validation_errors() -> None:
    """Verify xarray DataArray/Dataset CF metadata, grid_mapping, history, and validation."""
    xr = pytest.importorskip("xarray")
    cg = _make_orca_cgrid(10, 16, north_fold="F", with_coastlines=True)

    nt, nz = 2, 3
    u_data = np.where(cg.umask, 0.5, np.nan)[None, None, :, :] * np.ones((nt, nz, 1, 1))
    v_data = np.where(cg.vmask, -0.3, np.nan)[None, None, :, :] * np.ones((nt, nz, 1, 1))
    crs_var = ((), np.int32(0), {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'})
    ds = xr.Dataset(
        {
            "uo": (("time", "deptht", "y", "x"), u_data, {"units": "m s-1", "grid_mapping": "crs"}),
            "vo": (("time", "deptht", "y", "x"), v_data, {"units": "m s-1", "grid_mapping": "crs"}),
        },
        coords={
            "time": [0, 1],
            "deptht": [5.0, 20.0, 50.0],
            "latitude": (("y", "x"), cg.t_lat),
            "longitude": (("y", "x"), cg.t_lon),
            "e1t": (("y", "x"), cg.e1t),
            "e2t": (("y", "x"), cg.e2t),
            "tmask": (("y", "x"), cg.tmask),
            "crs": crs_var,
        },
        attrs={"Conventions": "CF-1.8"},
    )

    cg_xr = ArakawaCGrid.from_xarray(ds, periodic_x=True, north_fold="F")
    assert cg_xr.shape == cg.shape

    div_da = cgrid_divergence(ds, grid=cg_xr)
    assert isinstance(div_da, xr.DataArray)
    assert div_da.dims == ("time", "deptht", "y", "x")
    assert div_da.attrs["units"] == "s-1"
    assert div_da.attrs["grid_mapping"] == "crs"
    assert "crs" in div_da.coords
    assert "cgrid_divergence" in div_da.attrs["history"]

    vort_da = cgrid_vorticity(ds["uo"], ds["vo"], grid=cg_xr)
    assert isinstance(vort_da, xr.DataArray)
    assert vort_da.attrs["units"] == "s-1"
    assert "cgrid_vorticity" in vort_da.attrs["history"]

    ds_a = cgrid_to_agrid(ds, grid=cg_xr, rotate_to_geographic=True)
    assert isinstance(ds_a, xr.Dataset)
    assert ds_a.attrs["GRIB_uvRelativeToGrid"] == 0
    assert "crs" in ds_a.coords

    ds_ll = regrid_staggered_vector(ds, source_grid=cg_xr, target_grid="LL30.0", method="conservative")
    assert isinstance(ds_ll, xr.Dataset)
    assert ds_ll["uo"].dims == ("time", "deptht", "latitude", "longitude")
    assert ds_ll.attrs["GRIB_gridType"] == "regular_ll"
    assert "regrid" in ds_ll.attrs["history"]

    # Validation checks
    with pytest.raises(ValueError, match="periodic_x=True"):
        ArakawaCGrid(cg.t_lat, cg.t_lon, periodic_x=False, north_fold="T")
    with pytest.raises(ValueError, match="north_fold"):
        ArakawaCGrid(cg.t_lat, cg.t_lon, periodic_x=True, north_fold="X")
    with pytest.raises(ValueError, match="method"):
        regrid_staggered_vector(u_data[0, 0], v_data[0, 0], source_grid=cg, target_grid="LL30.0", method="bogus")

    # Zero-length leading batch dimension (n_outer == 0)
    z0 = np.empty((0, cg.ny, cg.nx), dtype=np.float64)
    assert cgrid_divergence(z0, z0, cg).shape == (0, cg.ny, cg.nx)
    assert cgrid_vorticity(z0, z0, cg).shape == (0, cg.ny, cg.nx)
    ua0, va0 = cgrid_to_agrid(z0, z0, cg)
    assert ua0.shape == (0, cg.ny, cg.nx) and va0.shape == (0, cg.ny, cg.nx)
    uc0, vc0 = agrid_to_cgrid(z0, z0, cg)
    assert uc0.shape == (0, cg.ny, cg.nx) and vc0.shape == (0, cg.ny, cg.nx)
    ur0, vr0 = regrid_staggered_vector(z0, z0, source_grid=cg, target_grid="LL30.0", method="conservative")
    assert ur0.shape == (0, *ds_ll["uo"].shape[-2:]) and vr0.shape == ur0.shape


def test_cgrid_staggered_ds_coords_cache_eq_and_non_trailing_e3() -> None:
    """Cover staggered Dataset coords, full CSR cache fingerprints, __eq__, and non-trailing e3."""
    xr = pytest.importorskip("xarray")
    cg = _make_orca_cgrid(12, 24, north_fold="F", with_coastlines=True)
    tgt_cg = _make_orca_cgrid(10, 18, north_fold="F", with_coastlines=True)

    # 1. Staggered xr.Dataset outputs in agrid_to_cgrid and C->C regrid_staggered_vector
    ug, vg = _cross_polar_geo(cg.t_lat, cg.t_lon, omega=15.0)
    ds_a = xr.Dataset(
        {"uo": (("y", "x"), ug), "vo": (("y", "x"), vg)},
        coords={"latitude": (("y", "x"), cg.t_lat), "longitude": (("y", "x"), cg.t_lon)},
    )
    ds_c = agrid_to_cgrid(ds_a, grid=cg, geographic=True)
    assert isinstance(ds_c, xr.Dataset)
    np.testing.assert_allclose(ds_c.coords["latitude_u"].values, cg.u_lat)
    np.testing.assert_allclose(ds_c.coords["longitude_u"].values, cg.u_lon)
    np.testing.assert_allclose(ds_c.coords["latitude_v"].values, cg.v_lat)
    np.testing.assert_allclose(ds_c.coords["longitude_v"].values, cg.v_lon)

    ds_cc = regrid_staggered_vector(ds_c, source_grid=cg, target_grid=tgt_cg, method="conservative")
    assert isinstance(ds_cc, xr.Dataset)
    np.testing.assert_allclose(ds_cc.coords["latitude_u"].values, tgt_cg.u_lat)
    np.testing.assert_allclose(ds_cc.coords["longitude_u"].values, tgt_cg.u_lon)
    np.testing.assert_allclose(ds_cc.coords["latitude_v"].values, tgt_cg.v_lat)
    np.testing.assert_allclose(ds_cc.coords["longitude_v"].values, tgt_cg.v_lon)

    # 2. ArakawaCGrid.__eq__ covers staggered masks, metrics, and coordinates
    umask_alt = cg.umask.copy()
    umask_alt[3, 5] = not umask_alt[3, 5]
    cg_diff_mask = ArakawaCGrid(
        cg.t_lat, cg.t_lon, tmask=cg.tmask, umask=umask_alt, periodic_x=True, north_fold="F", name=cg.name
    )
    assert cg != cg_diff_mask
    e1t_alt = cg.e1t.copy()
    e1t_alt[3, 5] *= 1.5
    cg_diff_e1t = ArakawaCGrid(
        cg.t_lat, cg.t_lon, tmask=cg.tmask, e1t=e1t_alt, periodic_x=True, north_fold="F", name=cg.name
    )
    assert cg != cg_diff_e1t

    # 3. CSR cache full hashing: interior t_lat perturbation & e1t voronoi perturbation must not collide
    lat_pert = cg.t_lat.copy()
    lat_pert[5, 7] += 1.2
    cg_pert = ArakawaCGrid(lat_pert, cg.t_lon, tmask=cg.tmask, periodic_x=True, north_fold="F")
    uc, vc = agrid_to_cgrid(ug, vg, cg, geographic=True)
    u_c1, _ = regrid_staggered_vector(uc, vc, source_grid=cg, target_grid="LL30.0", method="conservative")
    u_c2, _ = regrid_staggered_vector(uc, vc, source_grid=cg_pert, target_grid="LL30.0", method="conservative")
    assert not np.allclose(np.nan_to_num(u_c1), np.nan_to_num(u_c2))

    # Voronoi weighting depends on e1t*e2t even with identical t_lat/t_lon
    e1t_vor = cg.e1t.copy()
    e1t_vor[4, 4] *= 50.0
    cg_vor = ArakawaCGrid(cg.t_lat, cg.t_lon, tmask=cg.tmask, e1t=e1t_vor, periodic_x=True, north_fold="F")
    u_v1, _ = regrid_staggered_vector(uc, vc, source_grid=cg, target_grid="LL45.0", method="voronoi")
    u_v2, _ = regrid_staggered_vector(uc, vc, source_grid=cg_vor, target_grid="LL45.0", method="voronoi")
    assert not np.allclose(np.nan_to_num(u_v1), np.nan_to_num(u_v2))

    # 4. Non-trailing DataArray dims ("y", "x", "z") with 3D NumPy e3u/e3v/e3t
    nz = 3
    u_yxz = np.broadcast_to(uc[:, :, None], (cg.ny, cg.nx, nz)).copy()
    v_yxz = np.broadcast_to(vc[:, :, None], (cg.ny, cg.nx, nz)).copy()
    e3_yxz = 10.0 + np.arange(nz, dtype=np.float64)[None, None, :] * np.ones((cg.ny, cg.nx, 1))
    da_u = xr.DataArray(u_yxz, dims=("y", "x", "z"))
    da_v = xr.DataArray(v_yxz, dims=("y", "x", "z"))
    da_u_ref = da_u.transpose("z", "y", "x")
    da_v_ref = da_v.transpose("z", "y", "x")
    e3_zyx = np.moveaxis(e3_yxz, 2, 0).copy()

    div_ref = cgrid_divergence(da_u_ref, da_v_ref, cg, e3u=e3_zyx, e3v=e3_zyx, e3t=e3_zyx)
    div_yxz = cgrid_divergence(da_u, da_v, cg, e3u=e3_yxz, e3v=e3_yxz, e3t=e3_yxz)
    assert div_yxz.dims == ("z", "y", "x") and div_yxz.shape == (nz, cg.ny, cg.nx)
    np.testing.assert_allclose(div_yxz.values, div_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)

    ua_ref, va_ref = cgrid_to_agrid(da_u_ref, da_v_ref, cg, e3u=e3_zyx, e3v=e3_zyx)
    ua_yxz, va_yxz = cgrid_to_agrid(da_u, da_v, cg, e3u=e3_yxz, e3v=e3_yxz)
    assert ua_yxz.dims == ("z", "y", "x") and ua_yxz.shape == (nz, cg.ny, cg.nx)
    assert va_yxz.dims == ("z", "y", "x") and va_yxz.shape == (nz, cg.ny, cg.nx)
    np.testing.assert_allclose(ua_yxz.values, ua_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)
    np.testing.assert_allclose(va_yxz.values, va_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)

    ur_ref, vr_ref = regrid_staggered_vector(
        da_u_ref, da_v_ref, source_grid=cg, target_grid="LL30.0", method="conservative", e3u=e3_zyx, e3v=e3_zyx
    )
    ur_yxz, vr_yxz = regrid_staggered_vector(
        da_u, da_v, source_grid=cg, target_grid="LL30.0", method="conservative", e3u=e3_yxz, e3v=e3_yxz
    )
    assert ur_yxz.dims[0] == "z" and ur_yxz.shape[0] == nz
    assert vr_yxz.dims == ur_yxz.dims and vr_yxz.shape == ur_yxz.shape
    np.testing.assert_allclose(ur_yxz.values, ur_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)
    np.testing.assert_allclose(vr_yxz.values, vr_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True)

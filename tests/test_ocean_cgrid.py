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
        tmask[ny // 3 : ny // 3 + 2, nx // 3 : nx // 3 + 3] = (
            False  # Mid-latitude island
        )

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
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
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
for s in syms:
    assert s in fullpos.__all__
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

    vort_free = cgrid_vorticity(
        u_phi.astype(dtype), v_phi.astype(dtype), cg, coastline="free_slip"
    )
    assert vort_free.dtype == dtype
    tol_vort = 1.0e-14 if dtype == np.float64 else 1.0e-9
    assert float(np.max(np.abs(vort_free[cg.fmask]))) < tol_vort

    # Coastline options: free_slip gives 0 on coastal F-points, no_slip gives non-zero shear,
    # masked gives NaN on all !fmask; dry sentinel 1e6 never leaks!
    vort_noslip = cgrid_vorticity(
        u_phi.astype(dtype), v_phi.astype(dtype), cg, coastline="no_slip"
    )
    vort_masked = cgrid_vorticity(
        u_phi.astype(dtype), v_phi.astype(dtype), cg, coastline="masked"
    )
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
    l1_flux = float(
        np.sum(np.where(cg.tmask, np.abs(div_r) * cg.e1t * cg.e2t * row_w, 0.0))
    )
    tol_gauss = 1.0e-13 if dtype == np.float64 else 1.0e-5
    assert abs(gauss_sum) <= tol_gauss * max(l1_flux, 1.0)


def test_e3_volume_transport_and_zero_coastline_bleed() -> None:
    """Verify optional e3u/e3v/e3t weighting and zero cross-coastline sentinel bleeding."""
    cg = _make_orca_cgrid(10, 16, north_fold="F", with_coastlines=True)
    rng = np.random.default_rng(9)
    e3t = 10.0 + rng.uniform(0.0, 5.0, size=cg.shape)
    e3u = 0.5 * (e3t + np.roll(e3t, -1, axis=1))
    e3v = np.where(
        np.arange(cg.ny)[:, None] < cg.ny - 1,
        0.5 * (e3t + np.roll(e3t, -1, axis=0)),
        e3t,
    )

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
def test_tripolar_agrid_to_cgrid_north_fold_symmetry_and_rotation(
    north_fold: str,
) -> None:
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
def test_regrid_staggered_vector_cross_polar_c2a_c2c_and_conservation(
    dtype: np.dtype,
) -> None:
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
                nx=8,
                ny=6,
                dx=100_000.0,
                dy=100_000.0,
                lat1=30.0,
                lat2=60.0,
                lat0=45.0,
                lon0=10.0,
            ),
            "conservative",
        ),
        (
            curvilinear_grid(
                *np.meshgrid(
                    np.linspace(-50.0, 50.0, 8),
                    np.linspace(0.0, 330.0, 12),
                    indexing="ij",
                ),
                periodic_x=True,
            ),
            "fe",
        ),
        (
            unstructured_grid(
                np.array([0.0, 30.0, -30.0]), np.array([10.0, 100.0, 220.0])
            ),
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
                np.testing.assert_allclose(
                    vc_t[0, -1, im], -vc_t[0, -1, i], atol=1.0e-12
                )

    # 3. Volume/tracer transport & global 3D vector integral conservation on all-wet global C-grid -> F16
    cg_wet = _make_orca_cgrid(
        18, 36, north_fold="F", with_coastlines=False, lat_south=-88.0
    )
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
    vx_s, vy_s, vz_s = uv_to_cartesian_3d(
        ua_src, va_src, lats=cg_wet.t_lat, lons=cg_wet.t_lon
    )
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
    v_data = np.where(cg.vmask, -0.3, np.nan)[None, None, :, :] * np.ones(
        (nt, nz, 1, 1)
    )
    crs_var = (
        (),
        np.int32(0),
        {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'},
    )
    ds = xr.Dataset(
        {
            "uo": (
                ("time", "deptht", "y", "x"),
                u_data,
                {"units": "m s-1", "grid_mapping": "crs"},
            ),
            "vo": (
                ("time", "deptht", "y", "x"),
                v_data,
                {"units": "m s-1", "grid_mapping": "crs"},
            ),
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

    ds_ll = regrid_staggered_vector(
        ds, source_grid=cg_xr, target_grid="LL30.0", method="conservative"
    )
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
        regrid_staggered_vector(
            u_data[0, 0],
            v_data[0, 0],
            source_grid=cg,
            target_grid="LL30.0",
            method="bogus",
        )

    # Zero-length leading batch dimension (n_outer == 0)
    z0 = np.empty((0, cg.ny, cg.nx), dtype=np.float64)
    assert cgrid_divergence(z0, z0, cg).shape == (0, cg.ny, cg.nx)
    assert cgrid_vorticity(z0, z0, cg).shape == (0, cg.ny, cg.nx)
    ua0, va0 = cgrid_to_agrid(z0, z0, cg)
    assert ua0.shape == (0, cg.ny, cg.nx) and va0.shape == (0, cg.ny, cg.nx)
    uc0, vc0 = agrid_to_cgrid(z0, z0, cg)
    assert uc0.shape == (0, cg.ny, cg.nx) and vc0.shape == (0, cg.ny, cg.nx)
    ur0, vr0 = regrid_staggered_vector(
        z0, z0, source_grid=cg, target_grid="LL30.0", method="conservative"
    )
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
        coords={
            "latitude": (("y", "x"), cg.t_lat),
            "longitude": (("y", "x"), cg.t_lon),
        },
    )
    ds_c = agrid_to_cgrid(ds_a, grid=cg, geographic=True)
    assert isinstance(ds_c, xr.Dataset)
    np.testing.assert_allclose(ds_c.coords["latitude_u"].values, cg.u_lat)
    np.testing.assert_allclose(ds_c.coords["longitude_u"].values, cg.u_lon)
    np.testing.assert_allclose(ds_c.coords["latitude_v"].values, cg.v_lat)
    np.testing.assert_allclose(ds_c.coords["longitude_v"].values, cg.v_lon)

    ds_cc = regrid_staggered_vector(
        ds_c, source_grid=cg, target_grid=tgt_cg, method="conservative"
    )
    assert isinstance(ds_cc, xr.Dataset)
    np.testing.assert_allclose(ds_cc.coords["latitude_u"].values, tgt_cg.u_lat)
    np.testing.assert_allclose(ds_cc.coords["longitude_u"].values, tgt_cg.u_lon)
    np.testing.assert_allclose(ds_cc.coords["latitude_v"].values, tgt_cg.v_lat)
    np.testing.assert_allclose(ds_cc.coords["longitude_v"].values, tgt_cg.v_lon)

    # 2. ArakawaCGrid.__eq__ covers staggered masks, metrics, and coordinates
    umask_alt = cg.umask.copy()
    umask_alt[3, 5] = not umask_alt[3, 5]
    cg_diff_mask = ArakawaCGrid(
        cg.t_lat,
        cg.t_lon,
        tmask=cg.tmask,
        umask=umask_alt,
        periodic_x=True,
        north_fold="F",
        name=cg.name,
    )
    assert cg != cg_diff_mask
    e1t_alt = cg.e1t.copy()
    e1t_alt[3, 5] *= 1.5
    cg_diff_e1t = ArakawaCGrid(
        cg.t_lat,
        cg.t_lon,
        tmask=cg.tmask,
        e1t=e1t_alt,
        periodic_x=True,
        north_fold="F",
        name=cg.name,
    )
    assert cg != cg_diff_e1t

    # 3. CSR cache full hashing: interior t_lat perturbation & e1t voronoi perturbation must not collide
    lat_pert = cg.t_lat.copy()
    lat_pert[5, 7] += 1.2
    cg_pert = ArakawaCGrid(
        lat_pert, cg.t_lon, tmask=cg.tmask, periodic_x=True, north_fold="F"
    )
    uc, vc = agrid_to_cgrid(ug, vg, cg, geographic=True)
    u_c1, _ = regrid_staggered_vector(
        uc, vc, source_grid=cg, target_grid="LL30.0", method="conservative"
    )
    u_c2, _ = regrid_staggered_vector(
        uc, vc, source_grid=cg_pert, target_grid="LL30.0", method="conservative"
    )
    assert not np.allclose(np.nan_to_num(u_c1), np.nan_to_num(u_c2))

    # Voronoi weighting depends on e1t*e2t even with identical t_lat/t_lon
    e1t_vor = cg.e1t.copy()
    e1t_vor[4, 4] *= 50.0
    cg_vor = ArakawaCGrid(
        cg.t_lat, cg.t_lon, tmask=cg.tmask, e1t=e1t_vor, periodic_x=True, north_fold="F"
    )
    u_v1, _ = regrid_staggered_vector(
        uc, vc, source_grid=cg, target_grid="LL45.0", method="voronoi"
    )
    u_v2, _ = regrid_staggered_vector(
        uc, vc, source_grid=cg_vor, target_grid="LL45.0", method="voronoi"
    )
    assert not np.allclose(np.nan_to_num(u_v1), np.nan_to_num(u_v2))

    # 4. Non-trailing DataArray dims ("y", "x", "z") with 3D NumPy e3u/e3v/e3t
    nz = 3
    u_yxz = np.broadcast_to(uc[:, :, None], (cg.ny, cg.nx, nz)).copy()
    v_yxz = np.broadcast_to(vc[:, :, None], (cg.ny, cg.nx, nz)).copy()
    e3_yxz = 10.0 + np.arange(nz, dtype=np.float64)[None, None, :] * np.ones(
        (cg.ny, cg.nx, 1)
    )
    da_u = xr.DataArray(u_yxz, dims=("y", "x", "z"))
    da_v = xr.DataArray(v_yxz, dims=("y", "x", "z"))
    da_u_ref = da_u.transpose("z", "y", "x")
    da_v_ref = da_v.transpose("z", "y", "x")
    e3_zyx = np.moveaxis(e3_yxz, 2, 0).copy()

    div_ref = cgrid_divergence(
        da_u_ref, da_v_ref, cg, e3u=e3_zyx, e3v=e3_zyx, e3t=e3_zyx
    )
    div_yxz = cgrid_divergence(da_u, da_v, cg, e3u=e3_yxz, e3v=e3_yxz, e3t=e3_yxz)
    assert div_yxz.dims == ("z", "y", "x") and div_yxz.shape == (nz, cg.ny, cg.nx)
    np.testing.assert_allclose(
        div_yxz.values, div_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
    )

    ua_ref, va_ref = cgrid_to_agrid(da_u_ref, da_v_ref, cg, e3u=e3_zyx, e3v=e3_zyx)
    ua_yxz, va_yxz = cgrid_to_agrid(da_u, da_v, cg, e3u=e3_yxz, e3v=e3_yxz)
    assert ua_yxz.dims == ("z", "y", "x") and ua_yxz.shape == (nz, cg.ny, cg.nx)
    assert va_yxz.dims == ("z", "y", "x") and va_yxz.shape == (nz, cg.ny, cg.nx)
    np.testing.assert_allclose(
        ua_yxz.values, ua_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        va_yxz.values, va_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
    )

    ur_ref, vr_ref = regrid_staggered_vector(
        da_u_ref,
        da_v_ref,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3_zyx,
        e3v=e3_zyx,
    )
    ur_yxz, vr_yxz = regrid_staggered_vector(
        da_u,
        da_v,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3_yxz,
        e3v=e3_yxz,
    )
    assert ur_yxz.dims[0] == "z" and ur_yxz.shape[0] == nz
    assert vr_yxz.dims == ur_yxz.dims and vr_yxz.shape == ur_yxz.shape
    np.testing.assert_allclose(
        ur_yxz.values, ur_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        vr_yxz.values, vr_ref.values, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
    )


def test_cgrid_dataarray_alignment_geometry_dims_operators_and_e3() -> None:
    """Verify canonical DataArray alignment across ArakawaCGrid, dim extraction, operators, and e3."""
    xr = pytest.importorskip("xarray")
    dask_da = pytest.importorskip("dask.array")
    from fullpos.ocean_cgrid import (
        _extract_cgrid_da_dims,
        _prepare_e3,
        _prepare_e3_data,
    )

    # 1. Square ArakawaCGrid with transposed t_lon("x", "y"), metric, and mask DataArrays
    n = 4
    yy, xx = np.meshgrid(
        np.linspace(10.0, 22.0, n), np.linspace(100.0, 112.0, n), indexing="ij"
    )
    t_lat_np = yy + 0.15 * np.sin(np.deg2rad(xx))
    t_lon_np = xx + 0.25 * np.cos(np.deg2rad(yy))
    e1t_np = (
        np.full((n, n), 1.0e5, dtype=np.float64)
        + np.arange(n * n, dtype=np.float64).reshape(n, n) * 100.0
    )
    tmask_np = np.ones((n, n), dtype=bool)
    tmask_np[0, -1] = False

    t_lat_da = xr.DataArray(t_lat_np, dims=("y", "x"))
    t_lon_da = xr.DataArray(t_lon_np, dims=("y", "x"))
    e1t_da = xr.DataArray(e1t_np, dims=("y", "x"))
    tmask_da = xr.DataArray(tmask_np, dims=("y", "x"))

    cg_ref = ArakawaCGrid(t_lat_da, t_lon_da, e1t=e1t_da, tmask=tmask_da)
    cg_trans = ArakawaCGrid(
        t_lat_da,
        t_lon_da.transpose("x", "y"),
        e1t=e1t_da.transpose("x", "y"),
        tmask=tmask_da.transpose("x", "y"),
    )
    np.testing.assert_array_equal(cg_trans.t_lat, cg_ref.t_lat)
    np.testing.assert_array_equal(cg_trans.t_lon, cg_ref.t_lon)
    np.testing.assert_array_equal(cg_trans.e1t, cg_ref.e1t)
    np.testing.assert_array_equal(cg_trans.tmask, cg_ref.tmask)
    assert cg_trans == cg_ref

    with pytest.raises(ValueError, match="incompatible"):
        ArakawaCGrid(t_lat_da, xr.DataArray(t_lon_np, dims=("lat", "lon")))
    with pytest.raises(ValueError, match="incompatible"):
        ArakawaCGrid(t_lat_da, t_lon_da, tmask=xr.DataArray(tmask_np, dims=("j", "i")))

    # 2. Cubic (N, N, N) dim extraction identifies ("y", "x") by name before shape fallback
    cubic = xr.DataArray(np.zeros((n, n, n), dtype=np.float64), dims=("y", "x", "z"))
    hdims, leading = _extract_cgrid_da_dims(cubic, (n, n))
    assert hdims == ("y", "x")
    assert leading == ["z"]

    cubic_custom = xr.DataArray(
        np.zeros((n, n, n), dtype=np.float64), dims=("a", "b", "z")
    )
    hdims_c, leading_c = _extract_cgrid_da_dims(
        cubic_custom, (n, n), grid_hdims=("a", "b")
    )
    assert hdims_c == ("a", "b")
    assert leading_c == ["z"]

    # 3. Transposed v("x", "y") with u("y", "x") across C-grid operators (NumPy and Dask)
    rng = np.random.default_rng(77)
    u_np = rng.normal(0.0, 1.0, size=(n, n))
    v_np = rng.normal(0.0, 1.0, size=(n, n))
    u_da = xr.DataArray(u_np, dims=("y", "x"))
    v_da = xr.DataArray(v_np, dims=("y", "x"))
    v_da_t = v_da.transpose("x", "y")

    div_ref = cgrid_divergence(u_da, v_da, cg_ref)
    div_got = cgrid_divergence(u_da, v_da_t, cg_ref)
    np.testing.assert_allclose(
        div_got.values, div_ref.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )

    vort_ref = cgrid_vorticity(u_da, v_da, cg_ref)
    vort_got = cgrid_vorticity(u_da, v_da_t, cg_ref)
    np.testing.assert_allclose(
        vort_got.values, vort_ref.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )

    ua_ref, va_ref = cgrid_to_agrid(u_da, v_da, cg_ref)
    ua_got, va_got = cgrid_to_agrid(u_da, v_da_t, cg_ref)
    np.testing.assert_allclose(
        ua_got.values, ua_ref.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        va_got.values, va_ref.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )

    uc_ref, vc_ref = agrid_to_cgrid(u_da, v_da, cg_ref)
    uc_got, vc_got = agrid_to_cgrid(u_da, v_da_t, cg_ref)
    np.testing.assert_allclose(
        uc_got.values, uc_ref.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vc_got.values, vc_ref.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )

    # Lazy Dask execution for transposed (u, v)
    u_dask = xr.DataArray(dask_da.from_array(u_np, chunks=(2, 2)), dims=("y", "x"))
    v_dask_t = xr.DataArray(dask_da.from_array(v_np.T, chunks=(2, 2)), dims=("x", "y"))
    div_lazy = cgrid_divergence(u_dask, v_dask_t, cg_ref)
    assert isinstance(div_lazy.data, dask_da.Array)
    np.testing.assert_allclose(
        div_lazy.compute().values,
        div_ref.values,
        rtol=1.0e-12,
        atol=1.0e-12,
        equal_nan=True,
    )

    # Conflicting labeled horizontal dims raise ValueError
    with pytest.raises(ValueError, match="conflict"):
        cgrid_divergence(u_da, xr.DataArray(v_np, dims=("lat", "lon")), cg_ref)

    # 4. Alias-dimension e3 validation & alignment in _prepare_e3_data and _prepare_e3
    nz = 3
    e3_bad = xr.DataArray(
        np.ones((nz + 1, n, n), dtype=np.float64), dims=("deptht", "y", "x")
    )
    with pytest.raises(ValueError, match="must match"):
        _prepare_e3_data(
            e3_bad,
            shape=(n, n),
            leading_shape=(nz,),
            axis=(-2, -1),
            da_leading_dims=["z"],
            da_hdims=("y", "x"),
        )
    with pytest.raises(ValueError, match="must match"):
        _prepare_e3(
            e3_bad,
            shape=(n, n),
            leading_shape=(nz,),
            axis=(-2, -1),
            da_leading_dims=["z"],
            da_hdims=("y", "x"),
        )

    e3_bad_2d = xr.DataArray(np.ones((n + 1, n), dtype=np.float64), dims=("lat", "lon"))
    with pytest.raises(ValueError, match="must match"):
        _prepare_e3_data(
            e3_bad_2d,
            shape=(n, n),
            leading_shape=(nz,),
            axis=(-2, -1),
            da_leading_dims=["z"],
            da_hdims=("y", "x"),
        )
    with pytest.raises(ValueError, match="must match"):
        _prepare_e3(
            e3_bad_2d,
            shape=(n, n),
            leading_shape=(nz,),
            axis=(-2, -1),
            da_leading_dims=["z"],
            da_hdims=("y", "x"),
        )

    # Valid alias leading dim with transposed horizontal dims aligns cleanly (NumPy & Dask)
    e3_good_np = rng.uniform(5.0, 15.0, size=(nz, n, n))
    e3_alias = xr.DataArray(
        np.transpose(e3_good_np, (2, 1, 0)), dims=("x", "y", "deptht")
    )
    out_np = _prepare_e3(
        e3_alias,
        shape=(n, n),
        leading_shape=(nz,),
        axis=(-2, -1),
        da_leading_dims=["z"],
        da_hdims=("y", "x"),
    )
    assert out_np is not None
    np.testing.assert_array_equal(out_np, e3_good_np)

    e3_alias_dask = xr.DataArray(
        dask_da.from_array(np.transpose(e3_good_np, (2, 1, 0)), chunks=(2, 2, 2)),
        dims=("x", "y", "deptht"),
    )
    out_dask = _prepare_e3_data(
        e3_alias_dask,
        shape=(n, n),
        leading_shape=(nz,),
        axis=(-2, -1),
        da_leading_dims=["z"],
        da_hdims=("y", "x"),
    )
    assert isinstance(out_dask, dask_da.Array)
    np.testing.assert_array_equal(out_dask.compute(), e3_good_np)


@pytest.mark.parametrize("shape", [(4, 5), (4, 4)])
def test_cgrid_staggered_mom6_and_roms_dimensions_and_from_xarray(
    shape: tuple[int, int],
) -> None:
    """Verify MOM6 and ROMS staggered C-grid dim conventions across constructors and operators."""
    xr = pytest.importorskip("xarray")
    dask_da = pytest.importorskip("dask.array")

    ny, nx = shape
    nz = 3
    yy, xx = np.meshgrid(
        np.linspace(12.0, 24.0, ny), np.linspace(110.0, 126.0, nx), indexing="ij"
    )
    t_lat = yy + 0.1 * np.sin(np.deg2rad(xx))
    t_lon = xx + 0.15 * np.cos(np.deg2rad(yy))
    u_lat = t_lat + 0.05
    u_lon = t_lon + 0.25
    v_lat = t_lat + 0.25
    v_lon = t_lon + 0.05
    f_lat = t_lat + 0.25
    f_lon = t_lon + 0.25

    rng = np.random.default_rng(131 + ny * 10 + nx)
    e1t = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e2t = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e1u = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e2u = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e1v = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e2v = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e1f = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    e2f = 1.0e5 + rng.uniform(0.0, 1.0e3, size=shape)
    tmask = np.ones(shape, dtype=bool)
    tmask[0, -1] = False
    umask = np.ones(shape, dtype=bool)
    umask[0, -1] = False
    vmask = np.ones(shape, dtype=bool)
    vmask[-1, 0] = False
    fmask = np.ones(shape, dtype=bool)
    fmask[0, 0] = False

    cg_ref = ArakawaCGrid(
        t_lat,
        t_lon,
        u_lat=u_lat,
        u_lon=u_lon,
        v_lat=v_lat,
        v_lon=v_lon,
        f_lat=f_lat,
        f_lon=f_lon,
        e1t=e1t,
        e2t=e2t,
        e1u=e1u,
        e2u=e2u,
        e1v=e1v,
        e2v=e2v,
        e1f=e1f,
        e2f=e2f,
        tmask=tmask,
        umask=umask,
        vmask=vmask,
        fmask=fmask,
    )

    u_np = rng.normal(0.0, 0.8, size=(nz, ny, nx))
    v_np = rng.normal(0.0, 0.8, size=(nz, ny, nx))
    e3u_np = rng.uniform(5.0, 20.0, size=(nz, ny, nx))
    e3v_np = rng.uniform(5.0, 20.0, size=(nz, ny, nx))
    e3t_np = rng.uniform(5.0, 20.0, size=(nz, ny, nx))

    div_ref = cgrid_divergence(u_np, v_np, cg_ref, e3u=e3u_np, e3v=e3v_np, e3t=e3t_np)
    vort_ref = cgrid_vorticity(u_np, v_np, cg_ref)
    ua_ref, va_ref = cgrid_to_agrid(u_np, v_np, cg_ref, e3u=e3u_np, e3v=e3v_np)
    uc_ref, vc_ref = agrid_to_cgrid(ua_ref, va_ref, cg_ref)
    ur_ref, vr_ref = regrid_staggered_vector(
        u_np,
        v_np,
        source_grid=cg_ref,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3u_np,
        e3v=e3v_np,
    )

    conventions = (
        (
            "mom6",
            ("yh", "xh"),
            ("yh", "xq"),
            ("yq", "xh"),
            ("yq", "xq"),
            (
                "geolat",
                "geolon",
                "geolat_u",
                "geolon_u",
                "geolat_v",
                "geolon_v",
                "geolat_c",
                "geolon_c",
            ),
        ),
        (
            "roms",
            ("eta_rho", "xi_rho"),
            ("eta_u", "xi_u"),
            ("eta_v", "xi_v"),
            ("eta_psi", "xi_psi"),
            (
                "lat_rho",
                "lon_rho",
                "lat_u",
                "lon_u",
                "lat_v",
                "lon_v",
                "lat_psi",
                "lon_psi",
            ),
        ),
    )

    for _tag, t_dims, u_dims, v_dims, f_dims, coord_names in conventions:
        tlat_k, tlon_k, ulat_k, ulon_k, vlat_k, vlon_k, flat_k, flon_k = coord_names
        # Direct constructor with staggered dims + transposed staggered coord/metric/mask arrays
        cg_direct = ArakawaCGrid(
            xr.DataArray(t_lat, dims=t_dims),
            xr.DataArray(t_lon.T, dims=(t_dims[1], t_dims[0])),
            u_lat=xr.DataArray(u_lat, dims=u_dims),
            u_lon=xr.DataArray(u_lon.T, dims=(u_dims[1], u_dims[0])),
            v_lat=xr.DataArray(v_lat.T, dims=(v_dims[1], v_dims[0])),
            v_lon=xr.DataArray(v_lon, dims=v_dims),
            f_lat=xr.DataArray(f_lat, dims=f_dims),
            f_lon=xr.DataArray(f_lon.T, dims=(f_dims[1], f_dims[0])),
            e1t=xr.DataArray(e1t, dims=t_dims),
            e2t=xr.DataArray(e2t.T, dims=(t_dims[1], t_dims[0])),
            e1u=xr.DataArray(e1u.T, dims=(u_dims[1], u_dims[0])),
            e2u=xr.DataArray(e2u, dims=u_dims),
            e1v=xr.DataArray(e1v, dims=v_dims),
            e2v=xr.DataArray(e2v.T, dims=(v_dims[1], v_dims[0])),
            e1f=xr.DataArray(e1f, dims=f_dims),
            e2f=xr.DataArray(e2f.T, dims=(f_dims[1], f_dims[0])),
            tmask=xr.DataArray(tmask, dims=t_dims),
            umask=xr.DataArray(umask.T, dims=(u_dims[1], u_dims[0])),
            vmask=xr.DataArray(vmask.T, dims=(v_dims[1], v_dims[0])),
            fmask=xr.DataArray(fmask.T, dims=(f_dims[1], f_dims[0])),
        )
        assert cg_direct == cg_ref

        # from_xarray with native MOM6 / ROMS staggered Dataset layout
        ds_grid = xr.Dataset(
            data_vars={
                "e1t": (t_dims, e1t),
                "e2t": (t_dims, e2t),
                "e1u": (u_dims, e1u),
                "e2u": (u_dims, e2u),
                "e1v": (v_dims, e1v),
                "e2v": (v_dims, e2v),
                "e1f": (f_dims, e1f),
                "e2f": (f_dims, e2f),
                "tmask": (t_dims, tmask),
                "umask": (u_dims, umask),
                "vmask": (v_dims, vmask),
                "fmask": (f_dims, fmask),
            },
            coords={
                tlat_k: (t_dims, t_lat),
                tlon_k: (t_dims, t_lon),
                ulat_k: (u_dims, u_lat),
                ulon_k: (u_dims, u_lon),
                vlat_k: (v_dims, v_lat),
                vlon_k: (v_dims, v_lon),
                flat_k: (f_dims, f_lat),
                flon_k: (f_dims, f_lon),
            },
        )
        cg_xr = ArakawaCGrid.from_xarray(ds_grid)
        assert cg_xr == cg_ref

        # Staggered DataArray operators (canonical + transposed + lazy Dask + Dataset)
        u_da = xr.DataArray(u_np, dims=("z", *u_dims))
        v_da = xr.DataArray(v_np, dims=("z", *v_dims))
        u_da_t = u_da.transpose(u_dims[1], u_dims[0], "z")
        v_da_t = v_da.transpose(v_dims[1], v_dims[0], "z")
        e3u_da = xr.DataArray(e3u_np, dims=("z", *u_dims))
        e3v_da = xr.DataArray(e3v_np, dims=("z", *v_dims))
        e3t_da_t = xr.DataArray(
            np.transpose(e3t_np, (2, 1, 0)), dims=(t_dims[1], t_dims[0], "z")
        )

        div_got = cgrid_divergence(
            u_da, v_da, cg_xr, e3u=e3u_da, e3v=e3v_da, e3t=e3t_da_t
        )
        div_got_t = cgrid_divergence(
            u_da_t, v_da_t, cg_xr, e3u=e3u_da, e3v=e3v_da, e3t=e3t_da_t
        )
        np.testing.assert_allclose(
            div_got.values, div_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            div_got_t.values, div_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )

        vort_got = cgrid_vorticity(u_da_t, v_da_t, cg_xr)
        np.testing.assert_allclose(
            vort_got.values, vort_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )

        ua_got, va_got = cgrid_to_agrid(u_da_t, v_da_t, cg_xr, e3u=e3u_da, e3v=e3v_da)
        np.testing.assert_allclose(
            ua_got.values, ua_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            va_got.values, va_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )

        uc_got, vc_got = agrid_to_cgrid(
            xr.DataArray(ua_ref, dims=("z", *t_dims)),
            xr.DataArray(va_ref, dims=("z", *t_dims)).transpose(
                "z", t_dims[1], t_dims[0]
            ),
            cg_xr,
        )
        np.testing.assert_allclose(
            uc_got.values, uc_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            vc_got.values, vc_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )

        ds_vec = xr.Dataset({"u": u_da, "v": v_da})
        ds_regrid = regrid_staggered_vector(
            ds_vec,
            source_grid=cg_xr,
            target_grid="LL30.0",
            method="conservative",
            e3u=e3u_da,
            e3v=e3v_da,
        )
        np.testing.assert_allclose(
            ds_regrid["u"].values, ur_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            ds_regrid["v"].values, vr_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )

        # Lazy Dask staggered pair stays lazy and matches eager
        u_dask = xr.DataArray(
            dask_da.from_array(u_np, chunks=(2, ny, nx)), dims=("z", *u_dims)
        )
        v_dask = xr.DataArray(
            dask_da.from_array(np.transpose(v_np, (0, 2, 1)), chunks=(2, nx, ny)),
            dims=("z", v_dims[1], v_dims[0]),
        )
        div_dask = cgrid_divergence(
            u_dask, v_dask, cg_xr, e3u=e3u_da, e3v=e3v_da, e3t=e3t_da_t
        )
        assert isinstance(div_dask.data, dask_da.Array)
        np.testing.assert_allclose(
            div_dask.compute().values,
            div_ref,
            rtol=1.0e-12,
            atol=1.0e-12,
            equal_nan=True,
        )

        # Staggered operator works even when grid was constructed from plain NumPy arrays
        div_np_grid = cgrid_divergence(
            u_da_t, v_da_t, cg_ref, e3u=e3u_da, e3v=e3v_da, e3t=e3t_da_t
        )
        np.testing.assert_allclose(
            div_np_grid.values, div_ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )

    # Mismatched axis lengths on rectangular staggered grids still raise ValueError
    if ny != nx:
        cg_mom6 = ArakawaCGrid(
            xr.DataArray(t_lat, dims=("yh", "xh")),
            xr.DataArray(t_lon, dims=("yh", "xh")),
            u_lat=xr.DataArray(u_lat, dims=("yh", "xq")),
            u_lon=xr.DataArray(u_lon, dims=("yh", "xq")),
        )
        with pytest.raises(ValueError, match="must have shape"):
            ArakawaCGrid(
                xr.DataArray(t_lat, dims=("yh", "xh")),
                xr.DataArray(t_lon, dims=("yh", "xh")),
                u_lat=xr.DataArray(np.zeros((nx, ny)), dims=("yh", "xq")),
                u_lon=xr.DataArray(np.zeros((nx, ny)), dims=("yh", "xq")),
            )
        with pytest.raises(ValueError, match="expected"):
            cgrid_divergence(
                xr.DataArray(np.zeros((nz, ny, nx)), dims=("z", "xq", "yh")),
                xr.DataArray(np.zeros((nz, ny, nx)), dims=("z", "yq", "xh")),
                cg_mom6,
            )


@pytest.mark.parametrize("uv_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("e3_rank", ["2d", "3d"])
def test_cgrid_e3_float32_parity_and_mixed_precision(
    uv_dtype: type[np.floating],
    e3_rank: str,
) -> None:
    """Float32 e3 inputs match float64-widened reference bit-for-bit across all operators."""
    ny, nx, nz = 8, 12, 5
    lats = np.linspace(-50.0, 50.0, ny)
    lons = np.linspace(0.0, 360.0 - 360.0 / nx, nx)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    tmask = np.ones((ny, nx), dtype=bool)
    tmask[2:4, 4:6] = False
    cg = ArakawaCGrid(la, lo, tmask=tmask, periodic_x=True)

    rng = np.random.default_rng(2026)
    u = rng.normal(0.0, 0.8, size=(nz, ny, nx)).astype(uv_dtype)
    v = rng.normal(0.0, 0.6, size=(nz, ny, nx)).astype(uv_dtype)

    e3_shape = (ny, nx) if e3_rank == "2d" else (nz, ny, nx)
    e3u_f32 = np.ascontiguousarray(
        rng.uniform(5.0, 20.0, size=e3_shape), dtype=np.float32
    )
    e3v_f32 = np.ascontiguousarray(
        rng.uniform(5.0, 20.0, size=e3_shape), dtype=np.float32
    )
    e3t_f32 = np.ascontiguousarray(
        rng.uniform(5.0, 20.0, size=e3_shape), dtype=np.float32
    )
    e3u_f64 = e3u_f32.astype(np.float64)
    e3v_f64 = e3v_f32.astype(np.float64)
    e3t_f64 = e3t_f32.astype(np.float64)

    # All-f32 e3 vs f64-widened reference (both monolithic and slabbed)
    div_ref = cgrid_divergence(u, v, cg, e3u=e3u_f64, e3v=e3v_f64, e3t=e3t_f64)
    div_f32 = cgrid_divergence(u, v, cg, e3u=e3u_f32, e3v=e3v_f32, e3t=e3t_f32)
    div_slab = cgrid_divergence(
        u, v, cg, e3u=e3u_f32, e3v=e3v_f32, e3t=e3t_f32, chunk_size=2
    )
    assert div_f32.dtype == np.dtype(uv_dtype)
    np.testing.assert_array_equal(div_f32, div_ref)
    np.testing.assert_allclose(
        div_slab, div_ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ua_ref, va_ref = cgrid_to_agrid(u, v, cg, e3u=e3u_f64, e3v=e3v_f64)
    ua_f32, va_f32 = cgrid_to_agrid(u, v, cg, e3u=e3u_f32, e3v=e3v_f32)
    ua_slab, va_slab = cgrid_to_agrid(u, v, cg, e3u=e3u_f32, e3v=e3v_f32, chunk_size=2)
    assert ua_f32.dtype == np.dtype(uv_dtype) and va_f32.dtype == np.dtype(uv_dtype)
    np.testing.assert_array_equal(ua_f32, ua_ref)
    np.testing.assert_array_equal(va_f32, va_ref)
    np.testing.assert_allclose(ua_slab, ua_ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(va_slab, va_ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    ru_ref, rv_ref = regrid_staggered_vector(
        u,
        v,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3u_f64,
        e3v=e3v_f64,
    )
    ru_f32, rv_f32 = regrid_staggered_vector(
        u,
        v,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3u_f32,
        e3v=e3v_f32,
    )
    assert ru_f32.dtype == np.dtype(uv_dtype) and rv_f32.dtype == np.dtype(uv_dtype)
    np.testing.assert_array_equal(ru_f32, ru_ref)
    np.testing.assert_array_equal(rv_f32, rv_ref)

    # Mixed precision combinations (f32 / f64 / None per scale factor)
    div_mix_ref = cgrid_divergence(u, v, cg, e3u=e3u_f64, e3v=None, e3t=e3t_f64)
    div_mix = cgrid_divergence(u, v, cg, e3u=e3u_f32, e3v=None, e3t=e3t_f64)
    np.testing.assert_array_equal(div_mix, div_mix_ref)

    ua_mix_ref, va_mix_ref = cgrid_to_agrid(u, v, cg, e3u=e3u_f64, e3v=e3v_f64)
    ua_mix, va_mix = cgrid_to_agrid(u, v, cg, e3u=e3u_f32, e3v=e3v_f64)
    np.testing.assert_array_equal(ua_mix, ua_mix_ref)
    np.testing.assert_array_equal(va_mix, va_mix_ref)

    # Non-float numeric fallback (int32) coerces cleanly to float64
    e3_int = np.full(e3_shape, 12, dtype=np.int32)
    div_int = cgrid_divergence(u, v, cg, e3u=e3_int, e3v=e3_int, e3t=e3_int)
    div_int_ref = cgrid_divergence(
        u,
        v,
        cg,
        e3u=e3_int.astype(np.float64),
        e3v=e3_int.astype(np.float64),
        e3t=e3_int.astype(np.float64),
    )
    np.testing.assert_allclose(
        div_int, div_int_ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_cgrid_e3_float32_zero_copy_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Contiguous float32 e3 arrays enter PyO3 kernels without float64 copy allocation."""
    import fullpos.ocean_cgrid as oc

    rs = oc._get_native()

    ny, nx, nz = 6, 8, 3
    lats = np.linspace(-40.0, 40.0, ny)
    lons = np.linspace(0.0, 360.0 - 360.0 / nx, nx)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    cg = ArakawaCGrid(la, lo, periodic_x=True)

    u = np.ones((nz, ny, nx), dtype=np.float32)
    v = np.ones((nz, ny, nx), dtype=np.float32)
    e3u = np.full((nz, ny, nx), 10.0, dtype=np.float32)
    e3v = np.full((nz, ny, nx), 11.0, dtype=np.float32)
    e3t = np.full((nz, ny, nx), 12.0, dtype=np.float32)

    seen_div: dict[str, tuple[np.dtype[object], int]] = {}
    orig_div = rs.cgrid_divergence

    def _spy_div(*args: object, **kwargs: object) -> object:
        for key in ("e3u", "e3v", "e3t"):
            arr = kwargs[key]
            assert isinstance(arr, np.ndarray)
            seen_div[key] = (arr.dtype, arr.ctypes.data)
        return orig_div(*args, **kwargs)

    monkeypatch.setattr(rs, "cgrid_divergence", _spy_div)
    out_div = cgrid_divergence(u, v, cg, e3u=e3u, e3v=e3v, e3t=e3t, chunk_size=None)
    assert out_div.dtype == np.float32
    assert seen_div["e3u"] == (np.dtype(np.float32), e3u.ctypes.data)
    assert seen_div["e3v"] == (np.dtype(np.float32), e3v.ctypes.data)
    assert seen_div["e3t"] == (np.dtype(np.float32), e3t.ctypes.data)

    seen_ag: dict[str, tuple[np.dtype[object], int]] = {}
    orig_ag = rs.cgrid_to_agrid

    def _spy_ag(*args: object, **kwargs: object) -> object:
        for key in ("e3u", "e3v"):
            arr = kwargs[key]
            assert isinstance(arr, np.ndarray)
            seen_ag[key] = (arr.dtype, arr.ctypes.data)
        return orig_ag(*args, **kwargs)

    monkeypatch.setattr(rs, "cgrid_to_agrid", _spy_ag)
    ua, va = cgrid_to_agrid(u, v, cg, e3u=e3u, e3v=e3v, chunk_size=None)
    assert ua.dtype == np.float32 and va.dtype == np.float32
    assert seen_ag["e3u"] == (np.dtype(np.float32), e3u.ctypes.data)
    assert seen_ag["e3v"] == (np.dtype(np.float32), e3v.ctypes.data)

    seen_rg: dict[str, tuple[np.dtype[object], int]] = {}
    orig_rg = rs.regrid_cgrid_vector

    def _spy_rg(*args: object, **kwargs: object) -> object:
        for key in ("e3u", "e3v"):
            arr = kwargs[key]
            assert isinstance(arr, np.ndarray)
            seen_rg[key] = (arr.dtype, arr.ctypes.data)
        return orig_rg(*args, **kwargs)

    monkeypatch.setattr(rs, "regrid_cgrid_vector", _spy_rg)
    ru, rv = regrid_staggered_vector(
        u,
        v,
        source_grid=cg,
        target_grid="LL30.0",
        method="conservative",
        e3u=e3u,
        e3v=e3v,
        chunk_size=None,
    )
    assert ru.dtype == np.float32 and rv.dtype == np.float32
    assert seen_rg["e3u"] == (np.dtype(np.float32), e3u.ctypes.data)
    assert seen_rg["e3v"] == (np.dtype(np.float32), e3v.ctypes.data)

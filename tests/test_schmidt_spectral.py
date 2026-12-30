"""Tests for full tilted and stretched Schmidt spherical harmonic transforms (RSTRET / ARPEGE)."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from fullpos import (
    schmidt_coordinates,
    schmidt_map_factor,
    schmidt_rotate_winds,
    schmidt_spectral_fit,
    schmidt_spectral_regrid,
    schmidt_spectral_regrid_vector,
    schmidt_spectral_synthesis,
    spectral_fit,
    spectral_regrid_values,
    spectral_synthesis,
    spectral_vordiv,
    stretched_map_factor,
)
from fullpos.grids import parse_grid


def _synthetic_low_degree_spec(
    ntrunc: int, max_deg: int, nfield: int = 1
) -> np.ndarray:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    out = np.zeros((nfield, nspec2), dtype=np.float64)
    for f in range(nfield):
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                if n <= max_deg:
                    out[f, pos] = (0.4 / (n + 1.0)) * np.cos(
                        0.37 * (f + 1) + 0.5 * m + 0.2 * n
                    )
                    if m > 0:
                        out[f, pos + 1] = (0.3 / (n + 1.0)) * np.sin(
                            0.51 * (f + 1) + 0.3 * m - 0.1 * n
                        )
                pos += 2
    return out[0] if nfield == 1 else out


def _analytic_geographic_field(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Exact linear combination of low-degree (l <= 3) spherical harmonics on the sphere."""
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)
    mu = np.sin(lat)
    cos_lat = np.cos(lat)
    # P_0^0 = 1, P_1^0 = mu, P_2^1 = cos*sin, P_3^2 = cos^2 * sin, P_3^3 = cos^3
    return (
        285.0
        + 4.5 * mu
        + 3.0 * cos_lat * np.cos(lon - 0.4)
        + 2.2 * (cos_lat * mu) * np.sin(lon + 0.7)
        + 1.5 * (cos_lat**2 * mu) * np.cos(2.0 * lon - 0.3)
        + 0.9 * (cos_lat**3) * np.sin(3.0 * lon + 0.2)
    )


def _analytic_geographic_winds_and_vordiv(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact smooth rotational + divergent wind field from streamfunction & velocity potential."""
    ra = 6_371_229.0
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)
    sin_phi = np.sin(lat)
    cos_phi = np.cos(lat)
    cos_2phi = np.cos(2.0 * lat)

    # psi = A * ra * (sin(phi) + 0.4 * cos^2(phi) * cos(2*lon))
    # chi = B * ra * (0.3 * cos(phi) * sin(lon - 0.5))
    a_rot = 25.0
    b_div = 12.0

    # u = -(1/ra) dpsi/dphi + (1/(ra*cos_phi)) dchi/dlon
    # v =  (1/(ra*cos_phi)) dpsi/dlon + (1/ra) dchi/dphi
    dpsi_dphi_over_ra = a_rot * (cos_phi - 0.8 * cos_phi * sin_phi * np.cos(2.0 * lon))
    dpsi_dlon_over_racos = a_rot * (-0.8 * cos_phi * np.sin(2.0 * lon))
    dchi_dlon_over_racos = b_div * (0.3 * np.cos(lon - 0.5))
    dchi_dphi_over_ra = b_div * (-0.3 * sin_phi * np.sin(lon - 0.5))

    u = -dpsi_dphi_over_ra + dchi_dlon_over_racos
    v = dpsi_dlon_over_racos + dchi_dphi_over_ra

    # Vorticity = laplacian(psi), Divergence = laplacian(chi):
    # Y_1^0 (l=1): -2/ra^2 * psi_1; Y_2^2 (l=2): -6/ra^2 * psi_2
    # Wait: cos^2(phi)cos(2*lon) is pure l=2, m=2; sin(phi) is pure l=1, m=0; cos(phi)sin(lon-0.5) is pure l=1, m=1.
    vor = -(a_rot / ra) * (2.0 * sin_phi + 6.0 * 0.4 * (cos_phi**2) * np.cos(2.0 * lon))
    div = -(b_div / ra) * (2.0 * 0.3 * cos_phi * np.sin(lon - 0.5))
    _ = cos_2phi
    return u, v, vor, div


def test_pep562_lazy_import_and_zero_xarray_on_numpy_path() -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "fullpos.schmidt", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
syms = (
    "schmidt_coordinates",
    "schmidt_map_factor",
    "schmidt_rotate_winds",
    "schmidt_spectral_fit",
    "schmidt_spectral_synthesis",
    "schmidt_spectral_regrid",
    "schmidt_spectral_regrid_vector",
)
for sym in syms:
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
assert "schmidt" in fullpos._LAZY_SUBMODULES
for sym in syms:
    assert getattr(fullpos, sym) is getattr(fullpos.spectral, sym)
    assert getattr(fullpos, sym) is getattr(fullpos.api, sym)

import numpy as np
gm = fullpos.schmidt_map_factor("F16", rstret=2.0, lon_p=2.0, lat_p=46.0)
assert gm.shape == (32, 64)
coords = fullpos.schmidt_coordinates("F16", rstret=2.0, lon_p=2.0, lat_p=46.0)
assert coords["lon_geo"].shape == (32, 64)
u = np.ones((32, 64), dtype=np.float64)
v = np.zeros((32, 64), dtype=np.float64)
u_rot, v_rot = fullpos.schmidt_rotate_winds(u, v, grid="F16", rstret=2.0, lon_p=2.0, lat_p=46.0)
assert u_rot.shape == (32, 64) and v_rot.shape == (32, 64)
out = fullpos.schmidt_spectral_regrid(
    u, source_grid="F16", target_grid="F16", tgt_rstret=2.0, tgt_lon_p=2.0, tgt_lat_p=46.0
)
assert out.shape == (32, 64)
leaked = sorted({"xarray", "pandas"} & set(sys.modules))
assert not leaked, f"NumPy Schmidt path eagerly imported: {leaked}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("grid_name", ["F16", "O16", "F32"])
def test_coordinate_invertibility_and_standard_identity(grid_name: str) -> None:
    std = schmidt_coordinates(grid_name, rstret=1.0, lon_p=0.0, lat_p=90.0)
    np.testing.assert_allclose(std["lon_geo"], std["lon_comp"], atol=1e-14)
    np.testing.assert_allclose(std["lat_geo"], std["lat_comp"], atol=1e-14)
    np.testing.assert_allclose(std["map_factor"], 1.0, atol=1e-14)
    np.testing.assert_allclose(std["cos_alpha"], 1.0, atol=1e-14)
    np.testing.assert_allclose(std["sin_alpha"], 0.0, atol=1e-14)

    tilted = schmidt_coordinates(grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0)
    # Round-trip geographic -> computational
    back = schmidt_coordinates(
        lon=tilted["lon_geo"],
        lat=tilted["lat_geo"],
        rstret=2.4,
        lon_p=2.0,
        lat_p=46.0,
        direction="geo_to_comp",
    )
    dlon = ((back["lon"] - tilted["lon_comp"] + 180.0) % 360.0) - 180.0
    dlat = back["lat"] - tilted["lat_comp"]
    assert float(np.max(np.abs(dlon))) < 1e-11
    assert float(np.max(np.abs(dlat))) < 1e-12
    np.testing.assert_allclose(
        back["map_factor"], tilted["map_factor"], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(back["cos_alpha"], tilted["cos_alpha"], atol=1e-12)
    np.testing.assert_allclose(back["sin_alpha"], tilted["sin_alpha"], atol=1e-12)

    # Check Dataset output
    ds = schmidt_coordinates(
        grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0, as_dataset=True
    )
    assert set(ds.data_vars) == {
        "lon_geo",
        "lat_geo",
        "lon_comp",
        "lat_comp",
        "map_factor",
        "cos_alpha",
        "sin_alpha",
    }
    assert ds.attrs["fullpos_schmidt_rstret"] == pytest.approx(2.4)


@pytest.mark.parametrize("grid_name", ["F32", "F64", "O32"])
def test_map_factor_area_integral_and_axisymmetric_match(grid_name: str) -> None:
    g = parse_grid(grid_name)
    gm_ax = schmidt_map_factor(grid_name, rstret=2.4, lon_p=0.0, lat_p=90.0)
    gm_ref = stretched_map_factor(grid_name, 2.4)
    np.testing.assert_allclose(gm_ax, gm_ref, rtol=1e-15, atol=1e-15)

    # Area integral: (1 / 4pi) * int_{comp} M^{-2} dOmega' == 1.0
    _, weights_std = np.polynomial.legendre.leggauss(g.nlat)
    weights = (0.5 * weights_std)[::-1]
    gm_tilt = schmidt_map_factor(grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0)
    gm_per_lat = schmidt_map_factor(
        grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0, per_lat=True
    )
    area_integral = float(np.sum(weights / (gm_per_lat**2)))
    assert abs(area_integral - 1.0) < 1e-13

    if g.is_reduced:
        assert gm_tilt.shape == (g.size,)
    else:
        assert gm_tilt.shape == (g.nlat, g.work_nlon)

    # Focus pole reaches c = 2.4 and antipode reaches 1/c
    poles = schmidt_map_factor(
        lon=np.array([2.0, 182.0]),
        lat=np.array([46.0, -46.0]),
        rstret=2.4,
        lon_p=2.0,
        lat_p=46.0,
        coord_type="geographic",
    )
    np.testing.assert_allclose(poles, [2.4, 1.0 / 2.4], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("grid_name", ["F32", "O32"])
def test_wind_rotation_unitarity_and_xarray(grid_name: str, dtype) -> None:
    coords = schmidt_coordinates(grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0)
    np.testing.assert_allclose(
        coords["cos_alpha"] ** 2 + coords["sin_alpha"] ** 2, 1.0, atol=1e-14
    )

    u_geo, v_geo, _, _ = _analytic_geographic_winds_and_vordiv(
        coords["lon_geo"], coords["lat_geo"]
    )
    u_batch = np.stack([u_geo, 0.7 * u_geo - 0.2 * v_geo], axis=0).astype(dtype)
    v_batch = np.stack([v_geo, 0.5 * v_geo + 0.3 * u_geo], axis=0).astype(dtype)

    u_c, v_c = schmidt_rotate_winds(
        u_batch, v_batch, grid=grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0
    )
    assert u_c.dtype == dtype and v_c.dtype == dtype
    tol = 1e-13 if dtype == np.float64 else 1e-6
    atol = 1e-13 if dtype == np.float64 else 5e-6
    np.testing.assert_allclose(
        u_c**2 + v_c**2, u_batch**2 + v_batch**2, rtol=tol, atol=atol
    )

    u_back, v_back = schmidt_rotate_winds(
        u_c, v_c, grid=grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0, inverse=True
    )
    np.testing.assert_allclose(u_back, u_batch, rtol=tol, atol=atol)
    np.testing.assert_allclose(v_back, v_batch, rtol=tol, atol=atol)

    # Reduced wind scaling roundtrip (u'/M, v'/M)
    u_red, v_red = schmidt_rotate_winds(
        u_batch,
        v_batch,
        grid=grid_name,
        rstret=2.4,
        lon_p=2.0,
        lat_p=46.0,
        scale_by_map_factor=True,
    )
    u_phys, v_phys = schmidt_rotate_winds(
        u_red,
        v_red,
        grid=grid_name,
        rstret=2.4,
        lon_p=2.0,
        lat_p=46.0,
        inverse=True,
        scale_by_map_factor=True,
    )
    np.testing.assert_allclose(u_phys, u_batch, rtol=tol, atol=atol)
    np.testing.assert_allclose(v_phys, v_batch, rtol=tol, atol=atol)

    # xarray DataArray preservation
    import xarray as xr

    dims = ("level", "values") if grid_name.startswith("O") else ("level", "y", "x")
    da_u = xr.DataArray(u_batch, dims=dims, coords={"level": [100, 200]}, name="u")
    da_v = xr.DataArray(v_batch, dims=dims, coords={"level": [100, 200]}, name="v")
    da_uc, da_vc = schmidt_rotate_winds(
        da_u, da_v, grid=grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0
    )
    assert da_uc.dims == da_u.dims
    assert "schmidt_rotate_winds" in da_uc.attrs["history"]
    da_ub, da_vb = schmidt_rotate_winds(
        da_uc, da_vc, grid=grid_name, rstret=2.4, lon_p=2.0, lat_p=46.0, inverse=True
    )
    np.testing.assert_allclose(da_ub.values, u_batch, rtol=tol, atol=atol)
    np.testing.assert_allclose(da_vb.values, v_batch, rtol=tol, atol=atol)


@pytest.mark.parametrize("grid_name,ntrunc", [("F32", 31), ("O32", 31)])
def test_fit_synthesis_standard_parity_and_xarray_coords(
    grid_name: str, ntrunc: int
) -> None:
    import xarray as xr

    spec = _synthetic_low_degree_spec(ntrunc, max_deg=10, nfield=2)
    ref_gp = spectral_synthesis(spec, grid=grid_name, ntrunc=ntrunc)
    sch_gp = schmidt_spectral_synthesis(spec, grid=grid_name, ntrunc=ntrunc)
    np.testing.assert_allclose(sch_gp, ref_gp, atol=1e-14)

    ref_sp = spectral_fit(ref_gp, grid=grid_name, ntrunc=ntrunc)
    sch_sp = schmidt_spectral_fit(sch_gp, grid=grid_name, ntrunc=ntrunc)
    np.testing.assert_allclose(sch_sp, ref_sp, atol=1e-14)

    # Map-factor weighted fit/synthesis roundtrip on tilted/stretched grid
    spec_smooth = _synthetic_low_degree_spec(ntrunc, max_deg=4, nfield=2)
    gp_smooth = schmidt_spectral_synthesis(spec_smooth, grid=grid_name, ntrunc=ntrunc)
    sp_0 = schmidt_spectral_fit(
        gp_smooth,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=2.4,
        lon_p=2.0,
        lat_p=46.0,
        map_factor_power=0,
    )
    gp_0 = schmidt_spectral_synthesis(
        sp_0,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=2.4,
        lon_p=2.0,
        lat_p=46.0,
        map_factor_power=0,
    )
    np.testing.assert_allclose(gp_0, gp_smooth, rtol=1e-13, atol=1e-13)

    sp_w = schmidt_spectral_fit(
        gp_smooth,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=1.5,
        lon_p=2.0,
        lat_p=46.0,
        map_factor_power=2,
    )
    gp_w = schmidt_spectral_synthesis(
        sp_w,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=1.5,
        lon_p=2.0,
        lat_p=46.0,
        map_factor_power=2,
    )
    np.testing.assert_allclose(gp_w, gp_smooth, rtol=1e-12, atol=1e-12)

    # xarray DataArray synthesis attaches 2D geographic coords on tilted regular grids, 1D on reduced
    da_sp = xr.DataArray(spec, dims=("level", "spectral"), coords={"level": [1, 2]})
    da_gp = schmidt_spectral_synthesis(
        da_sp, grid=grid_name, ntrunc=ntrunc, rstret=2.4, lon_p=2.0, lat_p=46.0
    )
    assert da_gp.attrs["fullpos_schmidt_rstret"] == pytest.approx(2.4)
    assert da_gp.attrs["fullpos_schmidt_lon_p"] == pytest.approx(2.0)
    assert da_gp.attrs["fullpos_schmidt_lat_p"] == pytest.approx(46.0)
    if grid_name.startswith("F"):
        assert da_gp.dims == ("level", "y", "x")
        assert da_gp.coords["latitude"].dims == ("y", "x")
        assert da_gp.coords["longitude"].dims == ("y", "x")
    else:
        assert da_gp.dims == ("level", "values")
        assert da_gp.coords["latitude"].dims == ("values",)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "src_grid,tgt_grid", [("F32", "F64"), ("F32", "O64"), ("O32", "F64")]
)
def test_scalar_regrid_geographic_accuracy_and_roundtrip(
    src_grid: str, tgt_grid: str, dtype
) -> None:
    c1 = schmidt_coordinates(src_grid)
    c2 = schmidt_coordinates(tgt_grid, rstret=2.4, lon_p=2.0, lat_p=46.0)

    f1 = _analytic_geographic_field(c1["lon_geo"], c1["lat_geo"]).astype(dtype)
    f2_exact = _analytic_geographic_field(c2["lon_geo"], c2["lat_geo"]).astype(dtype)
    f1_batch = np.stack([f1, 0.5 * f1 + 10.0], axis=0).astype(dtype)
    f2_exact_batch = np.stack([f2_exact, 0.5 * f2_exact + 10.0], axis=0).astype(dtype)

    # Standard -> tilted/stretched
    f2 = schmidt_spectral_regrid(
        f1_batch,
        source_grid=src_grid,
        target_grid=tgt_grid,
        tgt_rstret=2.4,
        tgt_lon_p=2.0,
        tgt_lat_p=46.0,
    )
    assert f2.dtype == dtype
    tol = 1e-11 if dtype == np.float64 else 2e-4
    np.testing.assert_allclose(f2, f2_exact_batch, rtol=tol, atol=tol)

    # Tilted/stretched -> standard (round-trip)
    f1_back = schmidt_spectral_regrid(
        f2,
        source_grid=tgt_grid,
        target_grid=src_grid,
        src_rstret=2.4,
        src_lon_p=2.0,
        src_lat_p=46.0,
    )
    assert f1_back.dtype == dtype
    np.testing.assert_allclose(f1_back, f1_batch, rtol=tol, atol=tol)


def test_scalar_regrid_same_config_and_same_pole_and_xarray() -> None:
    import xarray as xr

    # Same config parity with spectral_regrid_values
    spec = _synthetic_low_degree_spec(31, max_deg=12, nfield=2)
    f32 = spectral_synthesis(spec, grid="F32", ntrunc=31)
    ref = spectral_regrid_values(f32, source_grid="F32", target_grid="F64", ntrunc=31)
    sch = schmidt_spectral_regrid(f32, source_grid="F32", target_grid="F64", ntrunc=31)
    np.testing.assert_allclose(sch, ref, atol=1e-13)

    # Same pole (lat_p=90) stretching roundtrip
    f_str = schmidt_spectral_regrid(
        f32, source_grid="F32", target_grid="F64", tgt_rstret=2.2
    )
    f_back = schmidt_spectral_regrid(
        f_str, source_grid="F64", target_grid="F32", src_rstret=2.2
    )
    np.testing.assert_allclose(f_back, f32, atol=1e-11)

    # xarray auto-attributes round-trip
    c1 = schmidt_coordinates("F32")
    field = _analytic_geographic_field(c1["lon_geo"], c1["lat_geo"])
    da = xr.DataArray(
        np.stack([field, field * 1.1], axis=0),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "latitude": c1["lat_geo"][:, 0],
            "longitude": c1["lon_geo"][0, :],
        },
        name="t",
    )
    da_tilt = schmidt_spectral_regrid(
        da,
        source_grid="F32",
        target_grid="F64",
        tgt_rstret=2.4,
        tgt_lon_p=2.0,
        tgt_lat_p=46.0,
    )
    assert da_tilt.dims == ("time", "y", "x")
    assert da_tilt.coords["latitude"].dims == ("y", "x")
    # Omit src_rstret/src_lon_p/src_lat_p -> inferred from attrs!
    da_back = schmidt_spectral_regrid(
        da_tilt,
        source_grid="F64",
        target_grid="F32",
    )
    assert da_back.dims == ("time", "latitude", "longitude")
    np.testing.assert_allclose(da_back.values, da.values, atol=1e-11)

    # Non-finite input raises under missing_policy='error'
    bad = field.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        schmidt_spectral_regrid(bad, source_grid="F32", target_grid="F64")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("src_grid,tgt_grid", [("F32", "F64"), ("O32", "O64")])
def test_vector_regrid_preserves_winds_and_vordiv(
    src_grid: str, tgt_grid: str, dtype
) -> None:
    c1 = schmidt_coordinates(src_grid)
    c2 = schmidt_coordinates(tgt_grid, rstret=2.4, lon_p=2.0, lat_p=46.0)

    u1, v1, _, _ = _analytic_geographic_winds_and_vordiv(c1["lon_geo"], c1["lat_geo"])
    u2_ex, v2_ex, vor2_ex, div2_ex = _analytic_geographic_winds_and_vordiv(
        c2["lon_geo"], c2["lat_geo"]
    )
    u1_b = np.stack([u1, 1.3 * u1], axis=0).astype(dtype)
    v1_b = np.stack([v1, 1.3 * v1], axis=0).astype(dtype)
    u2_ex_b = np.stack([u2_ex, 1.3 * u2_ex], axis=0).astype(dtype)
    v2_ex_b = np.stack([v2_ex, 1.3 * v2_ex], axis=0).astype(dtype)

    tol = 1e-11 if dtype == np.float64 else 5e-5
    u2, v2 = schmidt_spectral_regrid_vector(
        u1_b,
        v1_b,
        source_grid=src_grid,
        target_grid=tgt_grid,
        tgt_rstret=2.4,
        tgt_lon_p=2.0,
        tgt_lat_p=46.0,
    )
    assert u2.dtype == dtype and v2.dtype == dtype
    np.testing.assert_allclose(u2, u2_ex_b, rtol=tol, atol=tol)
    np.testing.assert_allclose(v2, v2_ex_b, rtol=tol, atol=tol)

    # Also test computational target frame + physical vorticity/divergence preservation on stretched grid!
    u2_comp, v2_comp = schmidt_spectral_regrid_vector(
        u1_b,
        v1_b,
        source_grid=src_grid,
        target_grid=tgt_grid,
        tgt_rstret=2.4,
        tgt_lon_p=2.0,
        tgt_lat_p=46.0,
        tgt_frame="computational",
    )
    if dtype == np.float64:
        axis = -1 if tgt_grid.startswith("O") else (-2, -1)
        vor2_sp, div2_sp = spectral_vordiv(
            u2_comp[0], v2_comp[0], grid=tgt_grid, rstret=2.4, axis=axis
        )
        vor2_gp = spectral_synthesis(vor2_sp, grid=tgt_grid)
        div2_gp = spectral_synthesis(div2_sp, grid=tgt_grid)
        # Note: spectral_vordiv(rstret=2.4) yields reduced vor/div; physical vor/div = M^2 * reduced
        m2_sq = c2["map_factor"] ** 2
        np.testing.assert_allclose(vor2_gp * m2_sq, vor2_ex, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(div2_gp * m2_sq, div2_ex, rtol=1e-10, atol=1e-15)

    # Reverse round-trip tilted/stretched -> standard
    u1_back, v1_back = schmidt_spectral_regrid_vector(
        u2,
        v2,
        source_grid=tgt_grid,
        target_grid=src_grid,
        src_rstret=2.4,
        src_lon_p=2.0,
        src_lat_p=46.0,
    )
    np.testing.assert_allclose(u1_back, u1_b, rtol=tol, atol=tol)
    np.testing.assert_allclose(v1_back, v1_b, rtol=tol, atol=tol)


def test_vector_regrid_xarray_preserves_metadata() -> None:
    import xarray as xr

    c1 = schmidt_coordinates("F32")
    u1, v1, _, _ = _analytic_geographic_winds_and_vordiv(c1["lon_geo"], c1["lat_geo"])
    da_u = xr.DataArray(u1, dims=("latitude", "longitude"), name="u")
    da_v = xr.DataArray(v1, dims=("latitude", "longitude"), name="v")

    da_u2, da_v2 = schmidt_spectral_regrid_vector(
        da_u,
        da_v,
        source_grid="F32",
        target_grid="F64",
        tgt_rstret=2.4,
        tgt_lon_p=2.0,
        tgt_lat_p=46.0,
    )
    assert da_u2.dims == ("y", "x")
    assert da_u2.coords["latitude"].dims == ("y", "x")
    assert da_u2.attrs["fullpos_schmidt_rstret"] == pytest.approx(2.4)
    da_ub, da_vb = schmidt_spectral_regrid_vector(
        da_u2,
        da_v2,
        source_grid="F64",
        target_grid="F32",
    )
    assert da_ub.dims == ("latitude", "longitude")
    np.testing.assert_allclose(da_ub.values, u1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(da_vb.values, v1, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("rstret", [1.0, 2.4])
@pytest.mark.parametrize("lon_p", [0.0, 37.5, 180.0])
def test_south_pole_minus_90_parity_and_invertibility(
    rstret: float, lon_p: float
) -> None:
    lon_grid, lat_grid = np.meshgrid(
        np.linspace(0.0, 330.0, 12), np.linspace(-75.0, 75.0, 7)
    )
    pts_geo = schmidt_coordinates(
        lon=lon_grid,
        lat=lat_grid,
        rstret=rstret,
        lon_p=lon_p,
        lat_p=-90.0,
        direction="comp_to_geo",
    )
    pts_back = schmidt_coordinates(
        lon=pts_geo["lon"],
        lat=pts_geo["lat"],
        rstret=rstret,
        lon_p=lon_p,
        lat_p=-90.0,
        direction="geo_to_comp",
    )
    dlon = np.abs(((pts_back["lon"] - lon_grid + 180.0) % 360.0) - 180.0)
    assert np.max(dlon) < 1e-12
    assert np.max(np.abs(pts_back["lat"] - lat_grid)) < 1e-12

    c1 = schmidt_coordinates("F32")
    s1 = _analytic_geographic_field(c1["lon_geo"], c1["lat_geo"])
    u1, v1, _, _ = _analytic_geographic_winds_and_vordiv(c1["lon_geo"], c1["lat_geo"])

    s_sp = schmidt_spectral_regrid(
        s1,
        source_grid="F32",
        target_grid="F64",
        tgt_rstret=rstret,
        tgt_lon_p=lon_p,
        tgt_lat_p=-90.0,
    )
    s_lim = schmidt_spectral_regrid(
        s1,
        source_grid="F32",
        target_grid="F64",
        tgt_rstret=rstret,
        tgt_lon_p=lon_p,
        tgt_lat_p=-89.9999999,
    )
    np.testing.assert_allclose(s_sp, s_lim, rtol=1e-5, atol=1e-5)
    s_back = schmidt_spectral_regrid(
        s_sp,
        source_grid="F64",
        target_grid="F32",
        src_rstret=rstret,
        src_lon_p=lon_p,
        src_lat_p=-90.0,
    )
    np.testing.assert_allclose(s_back, s1, rtol=1e-11, atol=1e-11)

    u_sp, v_sp = schmidt_spectral_regrid_vector(
        u1,
        v1,
        source_grid="F32",
        target_grid="F64",
        tgt_rstret=rstret,
        tgt_lon_p=lon_p,
        tgt_lat_p=-90.0,
    )
    u_lim, v_lim = schmidt_spectral_regrid_vector(
        u1,
        v1,
        source_grid="F32",
        target_grid="F64",
        tgt_rstret=rstret,
        tgt_lon_p=lon_p,
        tgt_lat_p=-89.9999999,
    )
    np.testing.assert_allclose(u_sp, u_lim, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(v_sp, v_lim, rtol=1e-4, atol=1e-4)
    u_back, v_back = schmidt_spectral_regrid_vector(
        u_sp,
        v_sp,
        source_grid="F64",
        target_grid="F32",
        src_rstret=rstret,
        src_lon_p=lon_p,
        src_lat_p=-90.0,
    )
    np.testing.assert_allclose(u_back, u1, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(v_back, v1, rtol=1e-10, atol=1e-10)


def test_vector_regrid_trunc_zero_pole_hit_no_panic() -> None:
    c1 = schmidt_coordinates("F16")
    c_tgt = schmidt_coordinates("F4")
    lat_hit = float(c_tgt["lat_geo"][0, 0])
    lon_hit = float(c_tgt["lon_geo"][0, 0])
    u1 = np.full_like(c1["lon_geo"], 3.0)
    v1 = np.full_like(c1["lon_geo"], -2.0)
    u_out, v_out = schmidt_spectral_regrid_vector(
        u1,
        v1,
        source_grid="F16",
        target_grid="F4",
        ntrunc=0,
        src_rstret=2.4,
        src_lon_p=lon_hit,
        src_lat_p=lat_hit,
    )
    assert u_out.shape == c_tgt["lon_geo"].shape
    np.testing.assert_allclose(u_out, 0.0, atol=1e-12)
    np.testing.assert_allclose(v_out, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "src_rstret,src_lon_p,src_lat_p",
    [
        (2.4, 2.0, -46.0),
        (1.0, 0.0, -90.0),
        (2.4, 37.5, -90.0),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vector_regrid_computational_src_frame_south_hemisphere_pole(
    src_rstret: float, src_lon_p: float, src_lat_p: float, dtype
) -> None:
    c_src = schmidt_coordinates(
        "F64", rstret=src_rstret, lon_p=src_lon_p, lat_p=src_lat_p
    )
    c_tgt = schmidt_coordinates("F32")

    u_geo_src, v_geo_src, _, _ = _analytic_geographic_winds_and_vordiv(
        c_src["lon_geo"], c_src["lat_geo"]
    )
    u_geo_tgt, v_geo_tgt, _, _ = _analytic_geographic_winds_and_vordiv(
        c_tgt["lon_geo"], c_tgt["lat_geo"]
    )
    u_comp_src, v_comp_src = schmidt_rotate_winds(
        u_geo_src,
        v_geo_src,
        grid="F64",
        rstret=src_rstret,
        lon_p=src_lon_p,
        lat_p=src_lat_p,
    )
    u_comp_b = np.stack([u_comp_src, 1.25 * u_comp_src], axis=0).astype(dtype)
    v_comp_b = np.stack([v_comp_src, 1.25 * v_comp_src], axis=0).astype(dtype)
    u_tgt_ex = np.stack([u_geo_tgt, 1.25 * u_geo_tgt], axis=0).astype(dtype)
    v_tgt_ex = np.stack([v_geo_tgt, 1.25 * v_geo_tgt], axis=0).astype(dtype)

    tol = 1e-11 if dtype == np.float64 else 5e-5
    u_out, v_out = schmidt_spectral_regrid_vector(
        u_comp_b,
        v_comp_b,
        source_grid="F64",
        target_grid="F32",
        src_rstret=src_rstret,
        src_lon_p=src_lon_p,
        src_lat_p=src_lat_p,
        src_frame="computational",
        tgt_frame="geographic",
    )
    assert u_out.dtype == dtype and v_out.dtype == dtype
    np.testing.assert_allclose(u_out, u_tgt_ex, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_out, v_tgt_ex, rtol=tol, atol=tol)

    # Same-config (Tier 0) computational -> geographic at negative src_lat_p.
    u_t0, v_t0 = schmidt_spectral_regrid_vector(
        u_comp_b,
        v_comp_b,
        source_grid="F64",
        target_grid="F64",
        src_rstret=src_rstret,
        src_lon_p=src_lon_p,
        src_lat_p=src_lat_p,
        tgt_rstret=src_rstret,
        tgt_lon_p=src_lon_p,
        tgt_lat_p=src_lat_p,
        src_frame="computational",
        tgt_frame="geographic",
    )
    u_src_ex = np.stack([u_geo_src, 1.25 * u_geo_src], axis=0).astype(dtype)
    v_src_ex = np.stack([v_geo_src, 1.25 * v_geo_src], axis=0).astype(dtype)
    np.testing.assert_allclose(u_t0, u_src_ex, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_t0, v_src_ex, rtol=tol, atol=tol)


def test_tier3_point_eval_mixed_latitude_tile_invariance() -> None:
    from fullpos._runtime_config import runtime_config

    # Focus pole on equator (lat_p=0) places near-polar (~84.5 deg) and equatorial (~0 deg)
    # computational latitudes inside the same 16-point Tier-3 evaluation strip on F8.
    src_rstret, src_lon_p, src_lat_p = 1.6, 0.0, 0.0
    c_src = schmidt_coordinates(
        "F128", rstret=src_rstret, lon_p=src_lon_p, lat_p=src_lat_p
    )
    c_tgt = schmidt_coordinates("F8")

    # Band-limited high-m geographic field + analytic winds resolved cleanly by F128 (T=255).
    lon_s = np.deg2rad(c_src["lon_geo"])
    lat_s = np.deg2rad(c_src["lat_geo"])
    lon_t = np.deg2rad(c_tgt["lon_geo"])
    lat_t = np.deg2rad(c_tgt["lat_geo"])

    s_src = _analytic_geographic_field(c_src["lon_geo"], c_src["lat_geo"]) + 0.4 * (
        np.cos(lat_s) ** 24
    ) * np.cos(24.0 * lon_s - 0.3)
    s_ref_t = _analytic_geographic_field(c_tgt["lon_geo"], c_tgt["lat_geo"]) + 0.4 * (
        np.cos(lat_t) ** 24
    ) * np.cos(24.0 * lon_t - 0.3)

    u_src, v_src, _, _ = _analytic_geographic_winds_and_vordiv(
        c_src["lon_geo"], c_src["lat_geo"]
    )
    u_ref_t, v_ref_t, _, _ = _analytic_geographic_winds_and_vordiv(
        c_tgt["lon_geo"], c_tgt["lat_geo"]
    )

    with runtime_config(schmidt_tier3_max_trunc=0, schmidt_point_tile=1):
        s_tile1 = schmidt_spectral_regrid(
            s_src,
            source_grid="F128",
            target_grid="F8",
            src_rstret=src_rstret,
            src_lon_p=src_lon_p,
            src_lat_p=src_lat_p,
        )
        u_tile1, v_tile1 = schmidt_spectral_regrid_vector(
            u_src,
            v_src,
            source_grid="F128",
            target_grid="F8",
            src_rstret=src_rstret,
            src_lon_p=src_lon_p,
            src_lat_p=src_lat_p,
        )

    with runtime_config(schmidt_tier3_max_trunc=0, schmidt_point_tile=16):
        s_tile16 = schmidt_spectral_regrid(
            s_src,
            source_grid="F128",
            target_grid="F8",
            src_rstret=src_rstret,
            src_lon_p=src_lon_p,
            src_lat_p=src_lat_p,
        )
        u_tile16, v_tile16 = schmidt_spectral_regrid_vector(
            u_src,
            v_src,
            source_grid="F128",
            target_grid="F8",
            src_rstret=src_rstret,
            src_lon_p=src_lon_p,
            src_lat_p=src_lat_p,
        )

    np.testing.assert_allclose(s_tile1, s_ref_t, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(u_tile1, u_ref_t, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(v_tile1, v_ref_t, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(s_tile1, s_tile16)
    np.testing.assert_array_equal(u_tile1, u_tile16)
    np.testing.assert_array_equal(v_tile1, v_tile16)

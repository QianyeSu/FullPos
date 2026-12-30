"""Unified offline parity matrix & Golden Reference CI gates (Issue #116 Part 1)."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import load_golden_fixture  # noqa: E402


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _hybrid_l31() -> tuple[np.ndarray, np.ndarray]:
    nlev = 31
    k = np.arange(nlev + 1, dtype=np.float64)
    s = np.maximum(0.0, k - 10.0) / float(nlev - 10)
    ak = np.where(k <= 10, 100.0 + (k / 10.0) * 18_000.0, 18_100.0 * (1.0 - s))
    bk = np.where(k <= 10, 0.0, s)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _make_canonical_l31_ds(dtype: np.dtype[np.floating]):
    xr = pytest.importorskip("xarray")
    import fullpos as fp
    from fullpos.grids import parse_grid

    ak, bk = _hybrid_l31()
    nlev = 31
    g_f4 = parse_grid("F4")
    ny, nx = g_f4.nlat, g_f4.work_nlon
    lats = fp.grid_latitudes("F4")
    lons = fp.grid_longitudes("F4")
    nt = 2

    ps = np.full((nt, ny, nx), 101_000.0, dtype=np.float64)
    ps[:, 0, 0] = 105_000.0  # High-pressure / below-surface geopotential test
    orog = np.full((ny, nx), 200.0 * 9.80665, dtype=np.float64)
    orog[0, 0] = 0.0

    cc = np.full((nt, nlev, ny, nx), 0.05, dtype=np.float64)
    cc[:, -4:-2, :, :] = 0.85

    p_half = ak[None, :, None, None] + bk[None, :, None, None] * ps[:, None, :, :]
    p_mid = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    sig = np.clip(p_mid / ps[:, None, :, :], 1e-4, 1.0)

    t = np.where(sig > 0.23, 215.0 + 78.0 * (sig - 0.23), 215.0 + 14.0 * (0.23 - sig))
    t[:, 21, 1, 1] -= 6.5  # Stratospheric -g/Rd inversion trap
    q = 0.015 * (sig**3)
    q[:, :, 0, 0] = 0.0  # Dry column (NaN -> i32::MIN wet-bulb overflow guard)
    u = 5.0 + 22.0 * (1.0 - sig)
    v = -3.0 + 10.0 * (1.0 - sig)
    u[:, :, 0, 0] = 6.0  # Zero scalar wind shear column
    v[:, :, 0, 0] = -2.0

    grib_attrs = {
        "GRIB_pv": np.concatenate([ak, bk]).tolist(),
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": nx,
        "GRIB_Nj": ny,
        "GRIB_numberOfPoints": ny * nx,
    }
    coords = {
        "time": np.arange(nt, dtype=np.int64),
        "hybrid": np.arange(1, nlev + 1, dtype=np.int32),
        "latitude": lats,
        "longitude": lons,
    }
    ds = xr.Dataset(
        {
            "t": (
                ("time", "hybrid", "latitude", "longitude"),
                t.astype(dtype),
                {"units": "K", **grib_attrs},
            ),
            "q": (
                ("time", "hybrid", "latitude", "longitude"),
                q.astype(dtype),
                {"units": "kg kg-1", **grib_attrs},
            ),
            "u": (
                ("time", "hybrid", "latitude", "longitude"),
                u.astype(dtype),
                {"units": "m s-1", **grib_attrs},
            ),
            "v": (
                ("time", "hybrid", "latitude", "longitude"),
                v.astype(dtype),
                {"units": "m s-1", **grib_attrs},
            ),
            "cc": (
                ("time", "hybrid", "latitude", "longitude"),
                cc.astype(dtype),
                {"units": "1", **grib_attrs},
            ),
            "sp": (
                ("time", "latitude", "longitude"),
                ps.astype(dtype),
                {"units": "Pa"},
            ),
            "z": (("latitude", "longitude"), orog.astype(dtype), {"units": "m2 s-2"}),
        },
        coords=coords,
        attrs=grib_attrs,
    )
    return ds, ak, bk, g_f4


def _make_simple_cgrid(ny: int = 6, nx: int = 8):
    from fullpos.ocean_cgrid import ArakawaCGrid

    t_lat, t_lon = np.meshgrid(
        np.linspace(-60.0, 60.0, ny),
        np.linspace(0.0, 360.0, nx, endpoint=False),
        indexing="ij",
    )
    mask = np.ones((ny, nx), dtype=bool)
    mask[0, :] = False
    return ArakawaCGrid(t_lat, t_lon, tmask=mask, periodic_x=True, north_fold="none")


def test_golden_pyproj_grids_and_geometry_parity() -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    fixture = load_golden_fixture(
        REPO_ROOT / "tests" / "fixtures" / "golden" / "pyproj_grids_v1.json"
    )
    for case in fixture["cases"]:
        fn = getattr(fp, case["grid_fn"])
        grid = fn(**case["params"])
        lats = grid.lat_values()
        lons = grid.lon_values()
        exp_lats = np.array(
            [
                [np.nan if v is None else float(v) for v in row]
                for row in case["expected_lats_deg"]
            ],
            dtype=np.float64,
        )
        exp_lons = np.array(
            [
                [np.nan if v is None else float(v) for v in row]
                for row in case["expected_lons_deg"]
            ],
            dtype=np.float64,
        )
        if "expected_disk_mask" in case:
            exp_mask = np.asarray(case["expected_disk_mask"], dtype=bool)
            np.testing.assert_array_equal(grid.earth_disk_mask(), exp_mask)
        np.testing.assert_allclose(lats, exp_lats, rtol=1e-9, atol=1e-8, equal_nan=True)
        # Wrapped longitude delta accounting for 0/360 seam
        dlon = (lons - exp_lons + 180.0) % 360.0 - 180.0
        finite = np.isfinite(exp_lons)
        np.testing.assert_array_equal(np.isfinite(lons), finite)
        np.testing.assert_allclose(dlon[finite], 0.0, atol=1e-8)

    # Cubed-sphere, shift_longitude, and crop_area geometry invariants
    cs = fp.cubed_sphere_grid(4)
    assert cs.n == 4 and cs.size == 96 and fp.is_cubed_sphere_grid(cs)
    xr = pytest.importorskip("xarray")
    lats = fp.grid_latitudes("F4")
    lons = fp.grid_longitudes("F4")
    arr = xr.DataArray(
        np.arange(lats.size * lons.size, dtype=np.float64).reshape(
            lats.size, lons.size
        ),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    shifted = fp.shift_longitude(arr, convention="-180..180")
    back = fp.shift_longitude(shifted, convention="0..360")
    np.testing.assert_allclose(back.values, arr.values, rtol=1e-12, atol=1e-12)
    cropped = fp.crop_area(arr, (45.0, 30.0, -45.0, 180.0))
    assert np.all(cropped.coords["latitude"].values >= -45.0)
    assert np.all(cropped.coords["latitude"].values <= 45.0)
    np.testing.assert_allclose(
        cropped.values,
        arr.sel(latitude=cropped.latitude, longitude=cropped.longitude).values,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vertical_parity_matrix_f32_f64(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    pytest.importorskip("dask.array")
    import fullpos as fp

    ds, ak, bk, g_f4 = _make_canonical_l31_ds(np.dtype(dtype))
    ds_lazy = ds.chunk({"time": 1, "hybrid": 8})
    rtol = 1e-4 if dtype == np.float32 else 1e-10
    atol_t = 1e-3 if dtype == np.float32 else 1e-8

    # 1. vertical_interpolate & diagnose_geopotential (including below-surface 1050 hPa column)
    p_ref = fp.vertical_interpolate(
        ds,
        target="pressure",
        levels=[105_000.0, 85_000.0, 30_000.0],
        variables=["t", "q"],
        auto_stream=False,
    )
    p_str = fp.vertical_interpolate(
        ds_lazy,
        target="pressure",
        levels=[105_000.0, 85_000.0, 30_000.0],
        variables=["t", "q"],
        auto_stream=True,
        chunks={"time": 1, "hybrid": 8},
    )
    with fp.resource_budget(max_mem=2048):
        p_bud = fp.vertical_interpolate(
            ds_lazy,
            target="pressure",
            levels=[105_000.0, 85_000.0, 30_000.0],
            variables=["t", "q"],
        )
    for k in ("t", "q"):
        np.testing.assert_allclose(
            p_str[k].values, p_ref[k].values, rtol=rtol, atol=atol_t
        )
        np.testing.assert_allclose(
            p_bud[k].values, p_ref[k].values, rtol=rtol, atol=atol_t
        )

    z_ref = fp.diagnose_geopotential(
        ds["t"],
        levels=[105_000.0, 85_000.0, 30_000.0],
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z"],
        specific_humidity=ds["q"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    z_str = fp.diagnose_geopotential(
        ds_lazy["t"],
        levels=[105_000.0, 85_000.0, 30_000.0],
        surface_pressure=ds_lazy["sp"],
        orography_geopotential=ds_lazy["z"],
        specific_humidity=ds_lazy["q"],
        hybrid_coefficients=(ak, bk),
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    np.testing.assert_allclose(z_str.values, z_ref.values, rtol=rtol, atol=1e-2)

    # 2. Weather & thermodynamics: tropopause, ptype (wet-bulb + dry q=0), gust, CAPE (surface/MU/ML), SRH, cloud base
    tr_ref = fp.diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    tr_str = fp.diagnose_tropopause(
        ds_lazy["t"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    np.testing.assert_allclose(
        tr_str["pressure"].values, tr_ref["pressure"].values, rtol=rtol, atol=1.0
    )
    np.testing.assert_allclose(
        tr_str["temperature"].values, tr_ref["temperature"].values, rtol=rtol, atol=1e-2
    )

    pt_ref = fp.diagnose_precipitation_type(
        ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        use_wet_bulb=True,
        auto_stream=False,
    )
    pt_str = fp.diagnose_precipitation_type(
        ds_lazy["t"],
        specific_humidity=ds_lazy["q"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        use_wet_bulb=True,
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    assert np.all((pt_ref.values >= 0) & (pt_ref.values <= 12))
    np.testing.assert_array_equal(pt_str.values, pt_ref.values)

    u10 = ds["u"].isel(hybrid=-1) * 0.5
    v10 = ds["v"].isel(hybrid=-1) * 0.5
    wg_ref = fp.diagnose_wind_gust(
        u10,
        v10,
        u=ds["u"],
        v=ds["v"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    wg_str = fp.diagnose_wind_gust(
        u10,
        v10,
        u=ds_lazy["u"],
        v=ds_lazy["v"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    np.testing.assert_allclose(wg_str.values, wg_ref.values, rtol=rtol, atol=1e-4)

    for parcel in ("surface", "most_unstable", "mixed_layer"):
        cc_ref = fp.diagnose_cape_cin(
            ds["t"],
            ds["q"],
            surface_pressure=ds["sp"],
            hybrid_coefficients=(ak, bk),
            parcel=parcel,
            auto_stream=False,
        )
        cc_str = fp.diagnose_cape_cin(
            ds_lazy["t"],
            ds_lazy["q"],
            surface_pressure=ds_lazy["sp"],
            hybrid_coefficients=(ak, bk),
            parcel=parcel,
            auto_stream=True,
        )
        np.testing.assert_allclose(
            cc_str["cape"].values,
            cc_ref["cape"].values,
            rtol=rtol,
            atol=1e-3,
            equal_nan=True,
        )

    # 3. Column integrals, cumulative sum, TCWV, IVT, column energy, MSF, conservative remap, 927, SL3D, vertical_velocity
    ci_ref = fp.column_integral(ds, variables=["q"], auto_stream=False)
    ci_str = fp.column_integral(
        ds_lazy, variables=["q"], chunks={"time": 1, "hybrid": 8}, auto_stream=True
    )
    np.testing.assert_allclose(
        ci_str["q"].values, ci_ref["q"].values, rtol=rtol, atol=1e-4
    )

    cs_ref = fp.column_cumsum(
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    cs_str = fp.column_cumsum(
        ds_lazy["q"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    np.testing.assert_allclose(cs_str.values, cs_ref.values, rtol=rtol, atol=1e-4)

    tc_ref = fp.diagnose_tcwv(ds, auto_stream=False)
    tc_str = fp.diagnose_tcwv(
        ds_lazy, chunks={"time": 1, "hybrid": 8}, auto_stream=True
    )
    np.testing.assert_allclose(tc_str.values, tc_ref.values, rtol=rtol, atol=1e-4)

    msf_ref = fp.mass_streamfunction(
        ds["v"],
        grid=g_f4,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
        target_pressures=[30_000.0, 85_000.0],
        n_bins=8,
        auto_stream=False,
    )
    msf_str = fp.mass_streamfunction(
        ds_lazy["v"],
        grid=g_f4,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds_lazy["sp"],
        target_pressures=[30_000.0, 85_000.0],
        n_bins=8,
        auto_stream=True,
    )
    np.testing.assert_allclose(
        msf_str.values, msf_ref.values, rtol=1e-5, atol=1e-2, equal_nan=True
    )

    cr_ref = fp.vertical_conservative_remap(
        ds,
        target_levels=[20_000.0, 60_000.0, 95_000.0],
        variables=["t"],
        auto_stream=False,
    )
    cr_str = fp.vertical_conservative_remap(
        ds_lazy,
        target_levels=[20_000.0, 60_000.0, 95_000.0],
        variables=["t"],
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    np.testing.assert_allclose(
        cr_str["t"].values, cr_ref["t"].values, rtol=rtol, atol=atol_t, equal_nan=True
    )

    rm_ref = fp.remap_model_levels_3d(
        ds,
        target_orography=ds["z"].values + 1500.0,
        target_pressure_levels=[85_000.0, 50_000.0],
        variables=["t", "u", "v", "q"],
    )
    with fp.resource_budget(max_mem=4096):
        rm_bud = fp.remap_model_levels_3d(
            ds_lazy,
            target_orography=ds["z"].values + 1500.0,
            target_pressure_levels=[85_000.0, 50_000.0],
            variables=["t", "u", "v", "q"],
        )
    np.testing.assert_allclose(
        rm_bud["t"].values, rm_ref["t"].values, rtol=rtol, atol=atol_t
    )

    p3_ref = fp.interpolate_3d_points(
        ds,
        np.array([-20.0, 20.0]),
        np.array([30.0, 120.0]),
        np.array([50_000.0, 85_000.0]),
        source_grid=g_f4,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
        variables=["t"],
    )
    p3_bud = fp.interpolate_3d_points(
        ds_lazy,
        np.array([-20.0, 20.0]),
        np.array([30.0, 120.0]),
        np.array([50_000.0, 85_000.0]),
        source_grid=g_f4,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds_lazy["sp"],
        variables=["t"],
        max_mem=2048,
    )
    np.testing.assert_allclose(
        p3_bud["t"].values, p3_ref["t"].values, rtol=rtol, atol=atol_t
    )

    vv_ref = fp.vertical_velocity(
        u=ds["u"],
        v=ds["v"],
        grid=g_f4,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
        auto_stream=False,
    )
    vv_str = fp.vertical_velocity(
        u=ds_lazy["u"],
        v=ds_lazy["v"],
        grid=g_f4,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds_lazy["sp"],
        chunks={"time": 1, "hybrid": 8},
        auto_stream=True,
    )
    np.testing.assert_allclose(vv_str.values, vv_ref.values, rtol=rtol, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_lam_schmidt_filters_parity_matrix(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp
    from fullpos.grids import parse_grid

    rng = np.random.default_rng(116)
    g = "F4"
    ntrunc = 4
    parsed = parse_grid(g)
    nlat, nlon = parsed.nlat, parsed.work_nlon
    rtol = 1e-5 if dtype == np.float32 else 1e-11
    atol = 1e-4 if dtype == np.float32 else 1e-11

    fld = rng.normal(0.0, 1.0, size=(3, nlat, nlon)).astype(dtype)
    sp_ref = fp.spectral_fit(fld, grid=g, ntrunc=ntrunc, chunk_size=None)
    sp_chk = fp.spectral_fit(fld, grid=g, ntrunc=ntrunc, chunk_size=1)
    np.testing.assert_allclose(sp_chk, sp_ref, rtol=rtol, atol=atol)

    gp_ref = fp.spectral_synthesis(sp_ref, grid=g, ntrunc=ntrunc, chunk_size=None)
    gp_chk = fp.spectral_synthesis(sp_chk, grid=g, ntrunc=ntrunc, chunk_size=1)
    np.testing.assert_allclose(gp_chk, gp_ref, rtol=rtol, atol=atol)

    u = rng.normal(5.0, 2.0, size=(2, nlat, nlon)).astype(dtype)
    v = rng.normal(-2.0, 2.0, size=(2, nlat, nlon)).astype(dtype)
    h_ref = fp.helmholtz_decomposition(u, v, grid=g, ntrunc=ntrunc, chunk_size=None)
    h_chk = fp.helmholtz_decomposition(u, v, grid=g, ntrunc=ntrunc, chunk_size=1)
    for k in h_ref:
        np.testing.assert_allclose(h_chk[k], h_ref[k], rtol=rtol, atol=atol)

    vor_ref, div_ref = fp.spectral_vordiv(u, v, grid=g, ntrunc=ntrunc, chunk_size=None)
    u_syn, v_syn = fp.spectral_wind_synthesis(
        vor_ref, div_ref, grid=g, ntrunc=ntrunc, chunk_size=1
    )
    u_syn0, v_syn0 = fp.spectral_wind_synthesis(
        vor_ref, div_ref, grid=g, ntrunc=ntrunc, chunk_size=None
    )
    np.testing.assert_allclose(u_syn, u_syn0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(v_syn, v_syn0, rtol=rtol, atol=atol)

    kp_ref = fp.fpuv2kp(u, v, grid=g, ntrunc=ntrunc, chunk_size=None)
    kp_chk = fp.fpuv2kp(u, v, grid=g, ntrunc=ntrunc, chunk_size=1)
    for k in kp_ref:
        np.testing.assert_allclose(kp_chk[k], kp_ref[k], rtol=rtol, atol=atol)

    ke_ref = fp.kinetic_energy_spectrum(u, v, grid=g, ntrunc=ntrunc, chunk_size=None)
    ke_chk = fp.kinetic_energy_spectrum(u, v, grid=g, ntrunc=ntrunc, chunk_size=1)
    for k in ke_ref:
        np.testing.assert_allclose(ke_chk[k], ke_ref[k], rtol=rtol, atol=atol)

    nm_ref = fp.spectral_norms(sp_ref, ntrunc=ntrunc, chunk_size=None)
    nm_chk = fp.spectral_norms(sp_ref, ntrunc=ntrunc, chunk_size=1)
    for k in nm_ref:
        np.testing.assert_allclose(nm_chk[k], nm_ref[k], rtol=rtol, atol=atol)

    sf_ref = fp.spectral_filter_fused(fld, grid=g, ntrunc=ntrunc, chunk_size=None)
    sf_chk = fp.spectral_filter_fused(fld, grid=g, ntrunc=ntrunc, chunk_size=1)
    np.testing.assert_allclose(sf_chk, sf_ref, rtol=rtol, atol=atol)

    sc_ref = fp.schmidt_spectral_fit(
        fld, grid=g, ntrunc=ntrunc, rstret=1.5, lon_p=2.0, lat_p=45.0
    )
    sg_ref = fp.schmidt_spectral_synthesis(
        sc_ref,
        grid=g,
        ntrunc=ntrunc,
        rstret=1.5,
        lon_p=2.0,
        lat_p=45.0,
        chunk_size=None,
    )
    sg_chk = fp.schmidt_spectral_synthesis(
        sc_ref, grid=g, ntrunc=ntrunc, rstret=1.5, lon_p=2.0, lat_p=45.0, chunk_size=1
    )
    np.testing.assert_allclose(sg_chk, sg_ref, rtol=rtol, atol=atol)

    lam_in = rng.normal(0.0, 1.0, size=(2, 8, 8)).astype(dtype)
    ext_ref = fp.lam_extend_ezone(lam_in, e_width=(2, 2), chunk_size=None)
    ext_chk = fp.lam_extend_ezone(lam_in, e_width=(2, 2), chunk_size=1)
    np.testing.assert_allclose(ext_chk, ext_ref, rtol=rtol, atol=atol)
    ny_e, nx_e = ext_ref.shape[-2], ext_ref.shape[-1]
    lcf_ref = fp.lam_fit(
        ext_ref, dx=10_000.0, dy=10_000.0, nmsmax=3, nsmax=3, chunk_size=None
    )
    lsy_ref = fp.lam_synthesis(
        lcf_ref,
        nx=nx_e,
        ny=ny_e,
        dx=10_000.0,
        dy=10_000.0,
        nmsmax=3,
        nsmax=3,
        chunk_size=None,
    )
    lsy_chk = fp.lam_synthesis(
        lcf_ref,
        nx=nx_e,
        ny=ny_e,
        dx=10_000.0,
        dy=10_000.0,
        nmsmax=3,
        nsmax=3,
        chunk_size=1,
    )
    np.testing.assert_allclose(lsy_chk, lsy_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_horizontal_surface_weights_and_zarr_parity_matrix(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    zarr = pytest.importorskip("zarr")
    xr = pytest.importorskip("xarray")
    import fullpos as fp
    from fullpos.grids import parse_grid
    from fullpos.interpolation.zarr_io import _zarr_major_version

    rng = np.random.default_rng(116)
    g4 = parse_grid("F4")
    ny, nx = g4.nlat, g4.work_nlon
    rtol = 1e-5 if dtype == np.float32 else 1e-11
    atol = 1e-5 if dtype == np.float32 else 1e-11

    lats = fp.grid_latitudes("F4")
    lons = fp.grid_longitudes("F4")
    grid_attrs = {
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": nx,
        "GRIB_Nj": ny,
        "GRIB_numberOfPoints": ny * nx,
    }
    ds = xr.Dataset(
        {
            "t": (
                ("time", "latitude", "longitude"),
                rng.normal(280.0, 5.0, size=(3, ny, nx)).astype(dtype),
                {"units": "K", **grid_attrs},
            ),
            "u": (
                ("time", "latitude", "longitude"),
                rng.normal(6.0, 2.0, size=(3, ny, nx)).astype(dtype),
                {"units": "m s-1", **grid_attrs},
            ),
            "v": (
                ("time", "latitude", "longitude"),
                rng.normal(-2.0, 2.0, size=(3, ny, nx)).astype(dtype),
                {"units": "m s-1", **grid_attrs},
            ),
        },
        coords={"time": np.arange(3), "latitude": lats, "longitude": lons},
        attrs=grid_attrs,
    )

    for method, kw in (
        ("bilinear", {}),
        ("quadratic12", {}),
        ("nearest", {}),
        ("conservative", {}),
        ("conservative", {"order": 2, "property_preservation": "fct", "min_val": 0.0}),
    ):
        rg = fp.Regridder("F4", "LL30.0", method=method, **kw)
        mono = rg.regrid_values(ds["t"].values)
        chunked = rg.regrid_values(ds["t"].values, chunk_size=1)
        np.testing.assert_allclose(chunked, mono, rtol=rtol, atol=atol)

    ru_ref, rv_ref = fp.regrid_vector(
        ds["u"].values,
        ds["v"].values,
        source_grid="F4",
        target_grid="LL30.0",
        chunk_size=None,
    )
    ru_chk, rv_chk = fp.regrid_vector(
        ds["u"].values,
        ds["v"].values,
        source_grid="F4",
        target_grid="LL30.0",
        chunk_size=1,
    )
    np.testing.assert_allclose(ru_chk, ru_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(rv_chk, rv_ref, rtol=rtol, atol=atol)

    laea = fp.laea_grid(nx=6, ny=5, dx=200_000.0, lat0=50.0, lon0=10.0)
    u_laea = np.ones((2, 5, 6), dtype=dtype)
    v_laea = np.zeros((2, 5, 6), dtype=dtype)
    rot_ref = fp.rotate_winds_to_grid(u_laea, v_laea, laea, chunk_size=None)
    rot_chk = fp.rotate_winds_to_grid(u_laea, v_laea, laea, chunk_size=1)
    np.testing.assert_allclose(rot_chk[0], rot_ref[0], rtol=rtol, atol=atol)
    np.testing.assert_allclose(rot_chk[1], rot_ref[1], rtol=rtol, atol=atol)

    t2m = ds["t"].values
    ach_ref = fp.diagnose_surface_achmt(
        t2m,
        np.full_like(t2m, 0.01),
        ds["u"].values,
        ds["v"].values,
        t2m + 1.0,
        np.full_like(t2m, 0.011),
        np.full_like(t2m, 0.01),
        np.full_like(t2m, 0.005),
    )
    ach_chk = fp.diagnose_surface_achmt(
        t2m,
        np.full_like(t2m, 0.01),
        ds["u"].values,
        ds["v"].values,
        t2m + 1.0,
        np.full_like(t2m, 0.011),
        np.full_like(t2m, 0.01),
        np.full_like(t2m, 0.005),
        chunk_size=1,
    )
    for k in ach_ref:
        np.testing.assert_allclose(ach_chk[k], ach_ref[k], rtol=rtol, atol=atol)

    oro_s = np.full((3, ny, nx), 500.0, dtype=dtype)
    oro_t = np.full((3, ny, nx), 800.0, dtype=dtype)
    rh2m_in = np.linspace(-0.1, 1.1, 3 * ny * nx, dtype=dtype).reshape(3, ny, nx)
    cor_ref = fp.correct_surface_orography(oro_s, oro_t, t2m=t2m, rh2m=rh2m_in)
    cor_chk = fp.correct_surface_orography(
        oro_s, oro_t, t2m=t2m, rh2m=rh2m_in, chunk_size=1
    )
    for k in ("t2m", "rh2m"):
        np.testing.assert_allclose(cor_chk[k], cor_ref[k], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        cor_ref["rh2m"], np.clip(rh2m_in, 0.0, 1.0), rtol=rtol, atol=atol
    )

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        rg_cons = fp.Regridder("F4", "LL30.0", method="conservative")
        esmf_p = tmp / "esmf.nc"
        scrip_p = tmp / "scrip.nc"
        fp.save_esmf_weights(rg_cons, esmf_p)
        fp.save_scrip_weights(rg_cons, scrip_p)
        rg_esmf = fp.load_esmf_weights(esmf_p, source_grid="F4", target_grid="LL30.0")
        rg_scrip = fp.load_scrip_weights(
            scrip_p, source_grid="F4", target_grid="LL30.0"
        )
        ref_t = rg_cons.regrid_values(ds["t"].values)
        np.testing.assert_allclose(
            rg_esmf.regrid_values(ds["t"].values), ref_t, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            rg_scrip.regrid_values(ds["t"].values), ref_t, rtol=1e-12, atol=1e-12
        )

        src_store = tmp / "src.zarr"
        dst_store = tmp / "dst.zarr"
        zfmt = 3 if _zarr_major_version(zarr) >= 3 else 2
        ds.to_zarr(
            src_store,
            mode="w",
            **({"zarr_format": zfmt, "consolidated": False} if zfmt >= 3 else {}),
        )
        z_out = fp.regrid_zarr(
            src_store,
            dst_store,
            regridder=rg_cons,
            batch_size=1,
            vector_pairs=[("u", "v")],
            zarr_format=zfmt,
        )
        mem_ref = rg_cons.apply_chunked(ds, batch_size=1, vector_pairs=[("u", "v")])
        for vn in ("t", "u", "v"):
            np.testing.assert_allclose(
                z_out[vn].values, mem_ref[vn].values, rtol=rtol, atol=atol
            )

        streamed = fp.stream_regrid(
            ds, regridder=rg_cons, batch_size=1, vector_pairs=[("u", "v")]
        )
        for vn in ("t", "u", "v"):
            np.testing.assert_allclose(
                streamed[vn].values, mem_ref[vn].values, rtol=rtol, atol=atol
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ocean_vertical_and_cgrid_parity_matrix(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    import fullpos as fp

    rng = np.random.default_rng(116)
    rtol = 1e-5 if dtype == np.float32 else 1e-11
    atol = 1e-5 if dtype == np.float32 else 1e-11
    nt, nz, ny, nx = 2, 6, 6, 8
    depths = np.array([5.0, 20.0, 50.0, 120.0, 250.0, 500.0], dtype=np.float64)
    t_arr = (
        22.0
        - 0.03 * depths[None, :, None, None]
        + rng.normal(0.0, 0.2, size=(nt, nz, ny, nx))
    ).astype(dtype)
    s_arr = (
        34.5
        + 0.002 * depths[None, :, None, None]
        + rng.normal(0.0, 0.05, size=(nt, nz, ny, nx))
    ).astype(dtype)

    rho_mono = fp.ocean_potential_density(t_arr, s_arr)
    with fp.resource_budget(max_mem=512):
        rho_bud = fp.ocean_potential_density(t_arr, s_arr)
    np.testing.assert_allclose(rho_bud, rho_mono, rtol=rtol, atol=atol)

    t_da = xr.DataArray(
        t_arr, dims=("time", "depth", "y", "x"), coords={"depth": depths}
    )
    s_da = xr.DataArray(
        s_arr, dims=("time", "depth", "y", "x"), coords={"depth": depths}
    )
    for tgt, levs, kw in (
        ("depth", [15.0, 100.0, 300.0], {}),
        ("depth", [15.0, 100.0, 300.0], {"method": "conservative"}),
        ("isopycnal", [24.5, 25.5], {"temperature": t_da, "salinity": s_da}),
    ):
        o_ref = fp.ocean_vertical_interpolate(
            t_da, target=tgt, levels=levs, auto_stream=False, **kw
        )
        o_str = fp.ocean_vertical_interpolate(
            t_da, target=tgt, levels=levs, chunk_size=2, auto_stream=True, **kw
        )
        np.testing.assert_allclose(
            o_str.values, o_ref.values, rtol=rtol, atol=atol, equal_nan=True
        )

    cg = _make_simple_cgrid(ny, nx)
    u = np.where(cg.umask, rng.normal(0.4, 0.2, size=(nt, nz, ny, nx)), 1e4).astype(
        dtype
    )
    v = np.where(cg.vmask, rng.normal(-0.3, 0.2, size=(nt, nz, ny, nx)), 1e4).astype(
        dtype
    )
    ua_ref, va_ref = fp.cgrid_to_agrid(u, v, cg, chunk_size=None)
    ua_chk, va_chk = fp.cgrid_to_agrid(u, v, cg, chunk_size=1)
    np.testing.assert_allclose(ua_chk, ua_ref, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(va_chk, va_ref, rtol=rtol, atol=atol, equal_nan=True)

    uc_ref, vc_ref = fp.agrid_to_cgrid(ua_ref, va_ref, cg, chunk_size=None)
    uc_chk, vc_chk = fp.agrid_to_cgrid(ua_ref, va_ref, cg, chunk_size=1)
    np.testing.assert_allclose(uc_chk, uc_ref, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(vc_chk, vc_ref, rtol=rtol, atol=atol, equal_nan=True)

    div_ref = fp.cgrid_divergence(u, v, cg, chunk_size=None)
    div_chk = fp.cgrid_divergence(u, v, cg, chunk_size=1)
    np.testing.assert_allclose(div_chk, div_ref, rtol=rtol, atol=atol, equal_nan=True)

    vort_ref = fp.cgrid_vorticity(u, v, cg, chunk_size=None)
    vort_chk = fp.cgrid_vorticity(u, v, cg, chunk_size=1)
    np.testing.assert_allclose(vort_chk, vort_ref, rtol=rtol, atol=atol, equal_nan=True)

    rs_u0, rs_v0 = fp.regrid_staggered_vector(
        u[:, :2],
        v[:, :2],
        source_grid=cg,
        target_grid="LL45.0",
        method="conservative",
        chunk_size=None,
    )
    rs_u1, rs_v1 = fp.regrid_staggered_vector(
        u[:, :2],
        v[:, :2],
        source_grid=cg,
        target_grid="LL45.0",
        method="conservative",
        chunk_size=1,
    )
    np.testing.assert_allclose(rs_u1, rs_u0, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(rs_v1, rs_v0, rtol=rtol, atol=atol, equal_nan=True)

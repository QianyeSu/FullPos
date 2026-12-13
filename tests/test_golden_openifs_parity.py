"""Offline parity gates against compiled official OpenIFS CY49R1 Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest

from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
VERT_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy49r1_vertical_v1.json"
HORIZ_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy49r1_horizontal_v1.json"
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def test_openifs_cy49r1_golden_fixtures_valid() -> None:
    for path in (VERT_FIXTURE_PATH, HORIZ_FIXTURE_PATH):
        assert path.is_file(), f"Missing Golden fixture: {path}"
        assert path.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
        payload = load_golden_fixture(path)
        prov = payload["provenance"]
        assert prov["upstream_version"] == "CY49R1"
        assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
        assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy49r1.py"


@functools.lru_cache(maxsize=None)
def _load_vert_cases() -> dict[str, Any]:
    return load_golden_fixture(VERT_FIXTURE_PATH)["cases"]


def _col_grid(arr_2d: list[list[float]], nlev: int, ny: int, nx: int, dt: np.dtype) -> np.ndarray:
    a = np.asarray(arr_2d, dtype=np.float64)
    return np.ascontiguousarray(np.moveaxis(a, 0, -1).reshape(nlev, ny, nx), dtype=dt)


def _surf_grid(arr_1d: list[float], ny: int, nx: int, dt: np.dtype) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr_1d, dtype=np.float64).reshape(ny, nx), dtype=dt)


def _from_golden_3d(arr_2d: list[list[float]], nout: int, ny: int = 2, nx: int = 3) -> np.ndarray:
    return np.asarray(arr_2d, dtype=np.float64).T.reshape(nout, ny, nx)


def _build_vertical_dataset(xr: Any, case: dict[str, Any], dt: np.dtype) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    ak = np.asarray(case["ak"], dtype=np.float64)
    bk = np.asarray(case["bk"], dtype=np.float64)
    ncol = int(case["ncol"])
    nlev = int(case["nlev"])
    ny, nx = 2, 3
    assert ny * nx == ncol
    grib_attrs = {"GRIB_pv": np.concatenate([ak, bk]).tolist()}
    lats = np.array([30.0, -30.0], dtype=np.float64)
    lons = np.array([0.0, 120.0, 240.0], dtype=np.float64)
    coords = {
        "hybrid": np.arange(1, nlev + 1, dtype=np.int32),
        "latitude": lats,
        "longitude": lons,
    }
    ds = xr.Dataset(
        {
            "t": (("hybrid", "latitude", "longitude"), _col_grid(case["t"], nlev, ny, nx, dt), {"units": "K", **grib_attrs}),
            "q": (("hybrid", "latitude", "longitude"), _col_grid(case["q"], nlev, ny, nx, dt), {"units": "kg kg-1", **grib_attrs}),
            "ql": (("hybrid", "latitude", "longitude"), _col_grid(case["ql"], nlev, ny, nx, dt), {"units": "kg kg-1", **grib_attrs}),
            "qi": (("hybrid", "latitude", "longitude"), _col_grid(case["qi"], nlev, ny, nx, dt), {"units": "kg kg-1", **grib_attrs}),
            "u": (("hybrid", "latitude", "longitude"), _col_grid(case["u"], nlev, ny, nx, dt), {"units": "m s-1", **grib_attrs}),
            "v": (("hybrid", "latitude", "longitude"), _col_grid(case["v"], nlev, ny, nx, dt), {"units": "m s-1", **grib_attrs}),
            "sp": (("latitude", "longitude"), _surf_grid(case["ps"], ny, nx, dt), {"units": "Pa"}),
            "z": (("latitude", "longitude"), _surf_grid(case["orog_geopotential"], ny, nx, dt), {"units": "m2 s-2"}),
        },
        coords=coords,
        attrs=grib_attrs,
    )
    return ds, ds.chunk({"latitude": 1, "longitude": 3}), ak, bk


def _diagnose_geopotential_pair(
    fp: Any, ds: Any, ds_lazy: Any, ak: np.ndarray, bk: np.ndarray, plevs: list[float]
) -> tuple[Any, Any]:
    z_mono = fp.diagnose_geopotential(
        ds["t"], levels=plevs, surface_pressure=ds["sp"],
        orography_geopotential=ds["z"], specific_humidity=ds["q"],
        hybrid_coefficients=(ak, bk), auto_stream=False,
    )
    z_str = fp.diagnose_geopotential(
        ds_lazy["t"], levels=plevs, surface_pressure=ds_lazy["sp"],
        orography_geopotential=ds_lazy["z"], specific_humidity=ds_lazy["q"],
        hybrid_coefficients=(ak, bk), chunks={"latitude": 1}, auto_stream=True,
    )
    return z_mono, z_str


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_openifs_cy49r1_vertical_parity(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp
    from fullpos import _vertical_native as vn

    case = _load_vert_cases()["l31_columns"]
    golden = case["golden"]
    nlev = int(case["nlev"])
    ny, nx = 2, 3
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-10

    ds, ds_lazy, ak, bk = _build_vertical_dataset(xr, case, dt)
    lats = ds.coords["latitude"].values
    lons = ds.coords["longitude"].values
    coords = dict(ds.coords)
    grib_attrs = dict(ds.attrs)

    plevs = list(case["plevs_pa"])
    nplev = len(plevs)

    # 1. Pressure-level PP chain (PPQ, PPT, PPUV, PPGEOP)
    p_mono = fp.vertical_interpolate(
        ds, target="pressure", levels=plevs, variables=["t", "q", "u", "v"], auto_stream=False
    )
    p_str = fp.vertical_interpolate(
        ds_lazy, target="pressure", levels=plevs, variables=["t", "q", "u", "v"],
        chunks={"latitude": 1}, auto_stream=True,
    )
    with fp.resource_budget(max_mem=2048):
        p_bud = fp.vertical_interpolate(
            ds_lazy, target="pressure", levels=plevs, variables=["t", "q", "u", "v"],
        )

    for var, gkey, atol_v in (
        ("t", "ppt", 2e-2 if is_f32 else 1e-8),
        ("q", "ppq", 1e-6 if is_f32 else 1e-12),
        ("u", "ppu", 2e-3 if is_f32 else 1e-9),
        ("v", "ppv", 2e-3 if is_f32 else 1e-9),
    ):
        exp = _from_golden_3d(golden[gkey], nplev)
        # Known ~3.4e-4 K VP00=100000 vs 101325 split in pp_chain.rs (strictly tracked below).
        rtol_gold = 2e-4 if is_f32 else (2e-6 if var == "t" else rtol)
        atol_gold = atol_v if (is_f32 or var != "t") else 5e-4
        np.testing.assert_allclose(p_mono[var].values, exp, rtol=rtol_gold, atol=atol_gold)
        np.testing.assert_allclose(p_str[var].values, p_mono[var].values, rtol=rtol, atol=atol_v)
        np.testing.assert_allclose(p_bud[var].values, p_mono[var].values, rtol=rtol, atol=atol_v)

    z_mono, z_str = _diagnose_geopotential_pair(fp, ds, ds_lazy, ak, bk, plevs)
    atol_z = 2.0 if is_f32 else 1e-6
    np.testing.assert_allclose(
        z_mono.values, _from_golden_3d(golden["ppgeop"], nplev),
        rtol=rtol, atol=atol_z,
    )
    # Non-exact pressure levels (1000, 850, 500, 250 hPa) match to machine precision;
    # exact-node 100 hPa (pf[5] == 10000.0 Pa) hits a known bracket boundary bug in
    # streaming_remap.rs (strictly tracked in test_openifs_cy49r1_ppgeop_exact_level_streaming_parity).
    np.testing.assert_allclose(z_str.values[:-1], z_mono.values[:-1], rtol=rtol, atol=atol_z)
    np.testing.assert_allclose(
        z_str.values, z_mono.values, rtol=2e-4 if is_f32 else 1e-5, atol=2.0 if is_f32 else 1.0
    )

    # 2. Mean sea-level pressure (PPPMER: msl and qnh)
    for qnh_flag, gkey in ((False, "pppmer_msl"), (True, "pppmer_qnh")):
        exp_msl = np.asarray(golden[gkey], dtype=np.float64).reshape(ny, nx)
        msl_mono = fp.diagnose_msl(
            ds["sp"], orography_geopotential=ds["z"], temperature=ds["t"],
            hybrid_coefficients=(ak, bk), qnh=qnh_flag,
        )
        msl_str = fp.diagnose_msl(
            ds_lazy["sp"], orography_geopotential=ds_lazy["z"], temperature=ds_lazy["t"],
            hybrid_coefficients=(ak, bk), qnh=qnh_flag, chunks={"latitude": 1},
        )
        atol_p = 5.0 if is_f32 else 1e-4
        np.testing.assert_allclose(msl_mono.values, exp_msl, rtol=rtol, atol=atol_p)
        np.testing.assert_allclose(msl_str.values, msl_mono.values, rtol=rtol, atol=atol_p)

    # 3. Tropopause (TROPLEV thermal + humidity)
    for method_name, gkey in (("troplev", "troplev_thermal_1idx"), ("humidity", "troplev_humidity_1idx")):
        exp_idx = np.asarray(golden[gkey], dtype=np.int32).reshape(ny, nx)
        tr_mono = fp.diagnose_tropopause(
            ds["t"], surface_pressure=ds["sp"], specific_humidity=ds["q"],
            hybrid_coefficients=(ak, bk), method=method_name, auto_stream=False,
        )
        tr_str = fp.diagnose_tropopause(
            ds_lazy["t"], surface_pressure=ds_lazy["sp"], specific_humidity=ds_lazy["q"],
            hybrid_coefficients=(ak, bk), method=method_name, chunks={"latitude": 1}, auto_stream=True,
        )
        np.testing.assert_array_equal(tr_mono["level_index"].values, exp_idx)
        np.testing.assert_array_equal(tr_str["level_index"].values, exp_idx)

    # 4. CAPE / CIN (FPCINCAPE surface parcel, zero entrainment)
    cc_mono = fp.diagnose_cape_cin(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=(ak, bk),
        parcel="surface", entrainment=0.0, auto_stream=False,
    )
    cc_str = fp.diagnose_cape_cin(
        ds_lazy["t"], ds_lazy["q"], surface_pressure=ds_lazy["sp"], hybrid_coefficients=(ak, bk),
        parcel="surface", entrainment=0.0, chunks={"latitude": 1}, auto_stream=True,
    )
    exp_cape = np.asarray(golden["fpcincape"]["cape"], dtype=np.float64).reshape(ny, nx)
    exp_cin = np.asarray(golden["fpcincape"]["cin"], dtype=np.float64).reshape(ny, nx)
    atol_e = 5.0 if is_f32 else 1e-6
    np.testing.assert_allclose(cc_mono["cape"].values, exp_cape, rtol=rtol, atol=atol_e)
    np.testing.assert_allclose(cc_str["cape"].values, cc_mono["cape"].values, rtol=rtol, atol=atol_e)
    np.testing.assert_allclose(cc_mono["cin"].values, exp_cin, rtol=rtol, atol=atol_e)
    np.testing.assert_allclose(cc_str["cin"].values, cc_mono["cin"].values, rtol=rtol, atol=atol_e)

    # 5. Wet-bulb potential temperature (PPTHPW)
    thpw_mono = fp.diagnose_wet_bulb_potential_temperature(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=(ak, bk),
        ql=ds["ql"], qi=ds["qi"],
    )
    thpw_str = fp.diagnose_wet_bulb_potential_temperature(
        ds_lazy["t"], ds_lazy["q"], surface_pressure=ds_lazy["sp"], hybrid_coefficients=(ak, bk),
        ql=ds_lazy["ql"], qi=ds_lazy["qi"], chunks={"latitude": 1},
    )
    exp_thpw = _from_golden_3d(golden["ppthpw"], nlev)
    atol_tw = 2e-2 if is_f32 else 1e-8
    np.testing.assert_allclose(thpw_mono.values, exp_thpw, rtol=rtol, atol=atol_tw)
    np.testing.assert_allclose(thpw_str.values, thpw_mono.values, rtol=rtol, atol=atol_tw)

    # 6. FPPS isothermal target pressure & PPLTETA / PPLETA / PPLTP (float64 native contracts)
    # (PPLTW is tested separately in test_openifs_cy49r1_ppltw_parity.)
    t_col = np.asarray(case["t"], dtype=np.float64)
    q_col = np.asarray(case["q"], dtype=np.float64)
    u_col = np.asarray(case["u"], dtype=np.float64)
    v_col = np.asarray(case["v"], dtype=np.float64)
    ps_1d = np.asarray(case["ps"], dtype=np.float64)
    oro1_1d = np.asarray(case["orog_geopotential"], dtype=np.float64)
    oro2_1d = np.asarray(case["target_orog_geopotential"], dtype=np.float64)

    eta_pres = vn.eta_pressures(ak, bk, ps_1d, case["eta_levels"])
    np.testing.assert_allclose(
        eta_pres, np.asarray(golden["ppleta_presf"], dtype=np.float64), rtol=1e-12, atol=1e-9
    )

    th_pres = vn.theta_pressures(t_col, ak, bk, ps_1d, [case["theta_target_k"]], specific_humidity=q_col)
    np.testing.assert_allclose(
        th_pres[:, 0], np.asarray(golden["pplteta_pres"], dtype=np.float64), rtol=1e-10, atol=1e-6
    )

    pv_pres = vn.potential_vorticity_pressures(
        np.asarray(case["pv_monotone"], dtype=np.float64), ak, bk, ps_1d,
        np.asarray(case["coriolis"], dtype=np.float64), [case["pv_target_pvu"]],
    )
    np.testing.assert_allclose(
        pv_pres[:, 0], np.asarray(golden["ppltp_pres"], dtype=np.float64), rtol=1e-10, atol=1e-6
    )

    # Also check high-level vertical_interpolate on eta & theta targets
    eta_vi = fp.vertical_interpolate(ds, target="eta", levels=case["eta_levels"], variables=["t"], auto_stream=False)
    eta_vi_str = fp.vertical_interpolate(
        ds_lazy, target="eta", levels=case["eta_levels"], variables=["t"],
        chunks={"latitude": 1}, auto_stream=True,
    )
    np.testing.assert_allclose(eta_vi_str["t"].values, eta_vi["t"].values, rtol=rtol, atol=2e-2 if is_f32 else 1e-8)

    # 7. FPPS terrain surface pressure + coupled APACHE (PORO1 != PORO2, LESCALE=False & True)
    ps2_nat = vn.fpps_terrain_ps(t_col, ak, bk, ps_1d, oro1_1d, oro2_1d, q_col)
    exp_ps2 = np.asarray(golden["fpps_ps2"], dtype=np.float64)
    np.testing.assert_allclose(ps2_nat, exp_ps2, rtol=1e-10, atol=1e-6)

    for lescale_flag, label in ((False, "lescale_false"), (True, "lescale_true")):
        ap_gold = golden["apache"][label]
        t_in = np.ascontiguousarray(t_col, dtype=dt)
        u_in = np.ascontiguousarray(u_col, dtype=dt)
        v_in = np.ascontiguousarray(v_col, dtype=dt)
        q_in = np.ascontiguousarray(q_col, dtype=dt)
        t_out, u_out, v_out, q_out = fp.apache_pressure_interpolate(
            t_in, u_in, v_in, q_in, ak, bk, ps_1d, plevs, target_ps=exp_ps2,
            source_orography=oro1_1d, target_orography=oro2_1d,
            lescale=lescale_flag, pdpblc=17_500.0,
        )
        t_chk, u_chk, v_chk, q_chk = fp.apache_pressure_interpolate(
            t_in, u_in, v_in, q_in, ak, bk, ps_1d, plevs, target_ps=exp_ps2,
            source_orography=oro1_1d, target_orography=oro2_1d,
            lescale=lescale_flag, pdpblc=17_500.0, chunk_size=2,
        )
        for arr_m, arr_c, key, atol_v in (
            (t_out, t_chk, "t", 2e-2 if is_f32 else 1e-8),
            (u_out, u_chk, "u", 2e-3 if is_f32 else 1e-9),
            (v_out, v_chk, "v", 2e-3 if is_f32 else 1e-9),
            (q_out, q_chk, "q", 1e-6 if is_f32 else 1e-12),
        ):
            exp_ap = np.asarray(ap_gold[key], dtype=np.float64)
            # Known ~3.4e-4 K VP00=100000 vs 101325 split in pp_chain.rs (strictly tracked below).
            rtol_gold = 2e-4 if is_f32 else (2e-6 if key == "t" else rtol)
            atol_gold = atol_v if (is_f32 or key != "t") else 5e-4
            np.testing.assert_allclose(arr_m, exp_ap, rtol=rtol_gold, atol=atol_gold)
            np.testing.assert_allclose(arr_c, arr_m, rtol=rtol, atol=atol_v)

    # 8. Potential vorticity & potential temperature (GPPVO)
    cori_da = xr.DataArray(_surf_grid(case["coriolis"], ny, nx, dt), dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons})
    vor_da = xr.DataArray(_col_grid(case["vor"], nlev, ny, nx, dt), dims=("hybrid", "latitude", "longitude"), coords=coords, attrs=grib_attrs)
    ptm_da = xr.DataArray(_col_grid(case["ptm"], nlev, ny, nx, dt), dims=("hybrid", "latitude", "longitude"), coords=coords, attrs=grib_attrs)
    ptl_da = xr.DataArray(_col_grid(case["ptl"], nlev, ny, nx, dt), dims=("hybrid", "latitude", "longitude"), coords=coords, attrs=grib_attrs)
    pspm_da = xr.DataArray(_surf_grid(case["pspm"], ny, nx, dt), dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons})
    pspl_da = xr.DataArray(_surf_grid(case["pspl"], ny, nx, dt), dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons})

    pv_mono_diag = fp.diagnose_potential_vorticity(
        u=ds["u"], v=ds["v"], temperature=ds["t"], surface_pressure=ds["sp"],
        coriolis=cori_da, relative_vorticity=vor_da,
        temperature_meridional_gradient=ptm_da, temperature_zonal_gradient=ptl_da,
        surface_pressure_meridional_gradient=pspm_da, surface_pressure_zonal_gradient=pspl_da,
        specific_humidity=ds["q"], hybrid_coefficients=(ak, bk), auto_stream=False,
    )
    pv_str_diag = fp.diagnose_potential_vorticity(
        u=ds_lazy["u"], v=ds_lazy["v"], temperature=ds_lazy["t"], surface_pressure=ds_lazy["sp"],
        coriolis=cori_da.chunk({"latitude": 1}), relative_vorticity=vor_da.chunk({"latitude": 1}),
        temperature_meridional_gradient=ptm_da.chunk({"latitude": 1}), temperature_zonal_gradient=ptl_da.chunk({"latitude": 1}),
        surface_pressure_meridional_gradient=pspm_da.chunk({"latitude": 1}), surface_pressure_zonal_gradient=pspl_da.chunk({"latitude": 1}),
        specific_humidity=ds_lazy["q"], hybrid_coefficients=(ak, bk),
        chunks={"latitude": 1}, auto_stream=True,
    )
    np.testing.assert_allclose(
        pv_mono_diag.potential_vorticity.values, _from_golden_3d(golden["gppvo_pv"], nlev),
        rtol=rtol, atol=1e-11 if is_f32 else 1e-14,
    )
    np.testing.assert_allclose(
        pv_mono_diag.potential_temperature.values, _from_golden_3d(golden["gppvo_theta"], nlev),
        rtol=rtol, atol=2e-2 if is_f32 else 1e-8,
    )
    np.testing.assert_allclose(
        pv_str_diag.potential_vorticity.values, pv_mono_diag.potential_vorticity.values,
        rtol=rtol, atol=1e-11 if is_f32 else 1e-14,
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "targets.rs diverges from official OpenIFS CY49R1 PPLTW/GPGEO/SUSTA: "
        "hardcodes nlextrap=0 (TOA) instead of NFLEVG/HEXTRAP, uses trapezoidal "
        "geopf = 0.5*(geoph[k]+geoph[k+1]) instead of GPGEO, and sets stz = 0.5*geopf0/rg "
        "instead of SUSTA standard heights."
    ),
)
def test_openifs_cy49r1_ppltw_parity() -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import _vertical_native as vn

    case = _load_vert_cases()["l31_columns"]
    ak = np.asarray(case["ak"], dtype=np.float64)
    bk = np.asarray(case["bk"], dtype=np.float64)
    ps_1d = np.asarray(case["ps"], dtype=np.float64)
    t_col = np.asarray(case["t"], dtype=np.float64)
    tw_pres = vn.temperature_pressures(t_col, ak, bk, ps_1d, [case["isotherm_temp_k"]])
    np.testing.assert_allclose(
        tw_pres[:, 0],
        np.asarray(case["golden"]["ppltw_pres"], dtype=np.float64),
        rtol=1e-10,
        atol=1e-6,
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "pp_chain.rs mixes PPSTA_ICAO_ZP (VP00=101325 Pa, used by PPGEOP) with "
        "PPSTA_ZP (VP00=100000 Pa, used by PPT/PPSTA/APACHE), causing ~3.4e-4 K "
        "temperature departure vs official OpenIFS CY49R1 (sudefo_vv1.F90 VP00=101325 Pa)."
    ),
)
def test_openifs_cy49r1_ppt_apache_vp00_strict_parity() -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp
    from fullpos import _vertical_native as vn

    case = _load_vert_cases()["l31_columns"]
    golden = case["golden"]
    ak = np.asarray(case["ak"], dtype=np.float64)
    bk = np.asarray(case["bk"], dtype=np.float64)
    ps_1d = np.asarray(case["ps"], dtype=np.float64)
    t_col = np.asarray(case["t"], dtype=np.float64)
    u_col = np.asarray(case["u"], dtype=np.float64)
    v_col = np.asarray(case["v"], dtype=np.float64)
    q_col = np.asarray(case["q"], dtype=np.float64)
    plevs = np.asarray(case["plevs_pa"], dtype=np.float64)
    oro1_1d = np.asarray(case["orog_geopotential"], dtype=np.float64)
    oro2_1d = np.asarray(case["target_orog_geopotential"], dtype=np.float64)

    t_pp = vn.pressure_ppt(t_col, ak, bk, ps_1d, plevs)
    np.testing.assert_allclose(t_pp, np.asarray(golden["ppt"], dtype=np.float64), rtol=1e-10, atol=1e-8)

    t_ap, _, _, _ = fp.apache_pressure_interpolate(
        t_col,
        u_col,
        v_col,
        q_col,
        ak,
        bk,
        ps_1d,
        plevs,
        target_ps=np.asarray(golden["fpps_ps2"], dtype=np.float64),
        source_orography=oro1_1d,
        target_orography=oro2_1d,
        lescale=True,
        pdpblc=17_500.0,
    )
    np.testing.assert_allclose(
        t_ap, np.asarray(golden["apache"]["lescale_true"]["t"], dtype=np.float64), rtol=1e-10, atol=1e-8
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "streaming_remap.rs Ppgeop bottom-up sweep checks tp[cur] >= p_lo at exact full-level "
        "pressure (10000.0 Pa == pf[5]), evaluating lower bracket [5,6] at zxx=1 instead of "
        "ppflev.F90 upper bracket [4,5] at zxx=0 (up to 0.886 m2/s2 discrepancy vs pp_chain.rs)."
    ),
)
def test_openifs_cy49r1_ppgeop_exact_level_streaming_parity() -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp

    case = _load_vert_cases()["l31_columns"]
    ds, ds_lazy, ak, bk = _build_vertical_dataset(xr, case, np.dtype(np.float64))
    z_mono, z_str = _diagnose_geopotential_pair(fp, ds, ds_lazy, ak, bk, list(case["plevs_pa"]))
    np.testing.assert_allclose(z_str.values, z_mono.values, rtol=1e-10, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_openifs_cy49r1_wind_gust_parity(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp

    case = _load_vert_cases()["sppgust_10m"]
    dt = np.dtype(dtype)
    rtol = 1e-5 if dt == np.float32 else 1e-12
    atol = 1e-4 if dt == np.float32 else 1e-12

    u10 = np.asarray(case["u10"], dtype=dt)
    v10 = np.asarray(case["v10"], dtype=dt)
    u_star = np.asarray(case["u_star"], dtype=dt)
    obukhov = np.asarray(case["obukhov_length"], dtype=dt)
    exp = np.asarray(case["golden_gust"], dtype=np.float64)

    wg_mono = fp.diagnose_wind_gust(
        u10, v10, u_star=u_star, obukhov_length=obukhov,
        c_ugn=float(case["c_ugn"]), pbl_height=float(case["pbl_height"]),
        von_karman=float(case["rkap"]), auto_stream=False,
    )
    wg_da = xr.DataArray(u10, dims=("point",))
    wg_v_da = xr.DataArray(v10, dims=("point",))
    wg_us_da = xr.DataArray(u_star, dims=("point",))
    wg_l_da = xr.DataArray(obukhov, dims=("point",))
    wg_str = fp.diagnose_wind_gust(
        wg_da.chunk({"point": 3}), wg_v_da.chunk({"point": 3}),
        u_star=wg_us_da.chunk({"point": 3}), obukhov_length=wg_l_da.chunk({"point": 3}),
        c_ugn=float(case["c_ugn"]), pbl_height=float(case["pbl_height"]),
        von_karman=float(case["rkap"]), chunks={"point": 3}, auto_stream=True,
    )

    np.testing.assert_allclose(wg_mono, exp, rtol=rtol, atol=atol)
    np.testing.assert_allclose(wg_str.values, wg_mono, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_openifs_cy49r1_horizontal_parity(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    case = load_golden_fixture(HORIZ_FIXTURE_PATH)["cases"]["f8_to_ll30"]
    dt = np.dtype(dtype)
    rtol = 1e-5 if dt == np.float32 else 1e-11
    atol = 1e-3 if dt == np.float32 else 1e-10

    src_lats = fp.grid_latitudes(case["source_grid"])
    np.testing.assert_allclose(src_lats, np.asarray(case["src_lats_deg"], dtype=np.float64), rtol=1e-11, atol=1e-11)

    src = np.asarray(case["src_field"], dtype=dt)
    for method_name, gold_key in (
        ("bilinear", "golden_fpint4_bilinear"),
        ("quadratic12", "golden_fpint12_quadratic12"),
        ("quadratic12_monotonic", "golden_fpint12_quasimonotone"),
    ):
        exp = np.asarray(case[gold_key], dtype=np.float64)
        reg_mono = fp.Regridder(
            case["source_grid"], case["target_grid"],
            method=method_name, polar_mode="slextpol", chunk_size=None,
        )
        reg_str = fp.Regridder(
            case["source_grid"], case["target_grid"],
            method=method_name, polar_mode="slextpol", chunk_size=1,
        )
        out_mono = reg_mono(src)
        out_str = reg_str(src)
        np.testing.assert_allclose(out_mono, exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(out_str, out_mono, rtol=rtol, atol=atol)

"""Offline parity gates against compiled official OpenIFS CY49R1 clouds, visibility, and aerosol Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
PHYSICS_CLOUDS_AEROSOL_FIXTURE_PATH = (
    GOLDEN_DIR / "openifs_cy49r1_physics_clouds_aerosol_v1.json"
)
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_clouds_aerosol_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "CloudFogConstants")
        and hasattr(rs, "AerosolConstants")
        and hasattr(rs, "physics_diagnose_cloud_cover")
        and hasattr(rs, "physics_diagnose_aerosol_optics_550nm")
    )


def _import_clouds_aerosol_api() -> tuple[Any, ...]:
    from fullpos.physics import (
        AERO_SPECIES_NAMES,
        AerosolConstants,
        CloudFogConstants,
        diagnose_aerosol_optics_550nm,
        diagnose_cloud_base_and_levels,
        diagnose_cloud_cover,
        diagnose_precip_type,
        diagnose_sea_salt_emission,
        diagnose_visibility,
    )

    return (
        AERO_SPECIES_NAMES,
        AerosolConstants,
        CloudFogConstants,
        diagnose_cloud_cover,
        diagnose_cloud_base_and_levels,
        diagnose_precip_type,
        diagnose_visibility,
        diagnose_sea_salt_emission,
        diagnose_aerosol_optics_550nm,
    )


def test_openifs_cy49r1_physics_clouds_aerosol_golden_fixture_valid() -> None:
    assert PHYSICS_CLOUDS_AEROSOL_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {PHYSICS_CLOUDS_AEROSOL_FIXTURE_PATH}"
    )
    assert (
        PHYSICS_CLOUDS_AEROSOL_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    )
    payload = load_golden_fixture(PHYSICS_CLOUDS_AEROSOL_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert (
        prov["generated_by"]
        == "tools/golden_drivers/gen_openifs_cy49r1_clouds_aerosol.py"
    )
    assert (
        prov["routine_or_api"] == "RADVIS,SUSRTCOP,CLDPP,CLOUD_OVERLAP_DECORR_LEN,"
        "DIAG_CLOUDS,AER_SSALT,AER_SSALT_GRYTHE,AER_SSALT_ALBERT,"
        "SU_AERP,AER_RAD,SU_AEROP"
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(PHYSICS_CLOUDS_AEROSOL_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_radvis_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    _, _, CloudFogConstants, _, _, _, diagnose_visibility, *_ = (
        _import_clouds_aerosol_api()
    )

    case = _load_cases()["radvis"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 5e-2 if is_f32 else 1e-12

    if not is_f32:
        cf = CloudFogConstants()
        jsw10 = case["yoesrtcop_jsw10"]
        assert np.isclose(
            cf.ifsrad_rsaswa, float(jsw10["rsaswa"]), rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            cf.ifsrad_rsaswb, float(jsw10["rsaswb"]), rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            cf.ifsrad_rsfua0, float(jsw10["rsfua0"]), rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            cf.ifsrad_rsfua1, float(jsw10["rsfua1"]), rtol=1e-12, atol=0.0
        )

    p_sfc = _arr(case["p"][-1], dt)
    t_sfc = _arr(case["t"][-1], dt)
    ql_sfc = _arr(case["ql"][-1], dt)
    qi_sfc = _arr(case["qi"][-1], dt)
    qr_sfc = _arr(case["qr"][-1], dt)
    qs_sfc = _arr(case["qs"][-1], dt)
    aer_ext = _arr(case["aer_ext"], dt)

    for alg_py, gold_key in (("obs_fit", "obsfit"), ("ifs_rad", "ifsrad")):
        res = diagnose_visibility(
            p_sfc,
            t_sfc,
            ql_sfc,
            qi_sfc,
            qr_sfc,
            qs_sfc,
            aer_ext=aer_ext,
            algorithm=alg_py,
        )
        exp = case["golden"][gold_key]
        for py_key, fort_key in (
            ("vis_all", "pvisall"),
            ("vis_aer", "pvisaer"),
            ("vis_cld", "pviscld"),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(exp[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )

    res_obs = diagnose_visibility(
        p_sfc,
        t_sfc,
        ql_sfc,
        qi_sfc,
        qr_sfc,
        qs_sfc,
        aer_ext=aer_ext,
        algorithm="obs_fit",
    )
    assert res_obs["vis_regime"].dtype == np.uint8
    assert list(res_obs["vis_regime"][:4]) == [0, 1, 2, 3]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cldpp_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    _, _, _, diagnose_cloud_cover, *_ = _import_clouds_aerosol_api()

    case = _load_cases()["cldpp"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    paph = _arr(case["paph"], dt)
    pap = _arr(case["pap"], dt)
    pa = _arr(case["pa"], dt)
    t = _arr(case["t"], dt)
    lat_rad = _arr(case["lat_rad"], dt)

    res_maxran = diagnose_cloud_cover(paph, pa, scheme="maximum_random", axis=0)
    exp_maxran = case["golden"]["pre2017_max_ran"]
    for py_key, fort_key in (
        ("tcc", "pct"),
        ("hcc", "pch"),
        ("mcc", "pcm"),
        ("lcc", "pcl"),
    ):
        assert res_maxran[py_key].dtype == dt
        np.testing.assert_allclose(
            res_maxran[py_key],
            np.asarray(exp_maxran[fort_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )

    for mode_name, ndecolat in (
        ("constant", 0),
        ("linear_lat", 1),
        ("cosine_sq_lat", 2),
    ):
        res_exp = diagnose_cloud_cover(
            paph,
            pa,
            scheme="generalized_exponential",
            decorr_lat_mode=mode_name,
            p_mid=pap,
            t=t,
            lat_rad=lat_rad,
            axis=0,
        )
        exp_gen = case["golden"][f"ecrad_exp_ran_ndecolat_{ndecolat}"]
        for py_key, fort_key in (
            ("tcc", "pct"),
            ("hcc", "pch"),
            ("mcc", "pcm"),
            ("lcc", "pcl"),
        ):
            assert res_exp[py_key].dtype == dt
            np.testing.assert_allclose(
                res_exp[py_key],
                np.asarray(exp_gen[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_diag_clouds_levels_and_base_parity(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    _, _, _, _, diagnose_cloud_base_and_levels, *_ = _import_clouds_aerosol_api()

    case = _load_cases()["diag_clouds"]["levels_and_base"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1.0 if is_f32 else 1e-10

    pap = _arr(case["pap"], dt)
    pt = _arr(case["pt"], dt)
    pq = _arr(case["pq"], dt)
    pl = _arr(case["pl"], dt)
    pi = _arr(case["pi"], dt)
    pa = _arr(case["pa"], dt)
    pgeo = _arr(case["pgeo"], dt)
    pgeoh = np.asarray(case["pgeoh"], dtype=np.float64)
    ldcum = np.asarray(case["ldcum"], dtype=np.int32)
    kcbot = np.asarray(case["kcbot_0idx"], dtype=np.int32)
    cbase_conv = _arr(
        [
            pgeoh[kcbot[j], j] / 9.80665 if ldcum[j] != 0 else 25000.0
            for j in range(int(case["ncol"]))
        ],
        dt,
    )

    res = diagnose_cloud_base_and_levels(
        pap, pt, pq, pl, pi, pa, pgeo, cbase_conv_m=cbase_conv, axis=0
    )
    exp = case["golden"]
    for py_key, fort_key in (
        ("cbase_m", "pcbase"),
        ("ceiling_m", "pcbasea"),
        ("zero_deg_level_m", "p0degl"),
        ("minus10_deg_level_m", "pm10degl"),
        ("twetb_0c_level_m", "pztwetb_0c"),
        ("twetb_1c_level_m", "pztwetb_1c"),
    ):
        assert res[py_key].dtype == dt
        np.testing.assert_allclose(
            res[py_key],
            np.asarray(exp[fort_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_diag_clouds_precip_type_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    _, _, _, _, _, diagnose_precip_type, *_ = _import_clouds_aerosol_api()

    case = _load_cases()["diag_clouds"]["precip_type"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-11
    atol = 1e-9 if is_f32 else 1e-14

    res = diagnose_precip_type(
        _arr(case["pfplcl_sfc"], dt),
        _arr(case["pfplcn_sfc"], dt),
        _arr(case["pfplsl_sfc"], dt),
        _arr(case["pfplsn_sfc"], dt),
        _arr(case["prainfrac_toprfz"], dt),
        _arr(case["p2t"], dt),
    )
    exp = case["golden"]
    assert res["precip_type"].dtype == np.uint8
    np.testing.assert_array_equal(
        res["precip_type"], np.asarray(exp["pprectype"], dtype=np.uint8)
    )
    assert res["freezing_rain_flux"].dtype == dt
    np.testing.assert_allclose(
        res["freezing_rain_flux"],
        np.asarray(exp["pfzra"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_aer_ssalt_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    _, AerosolConstants, *_, diagnose_sea_salt_emission, _ = (
        _import_clouds_aerosol_api()
    )

    case = _load_cases()["aer_ssalt"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-13 if is_f32 else 1e-16

    if not is_f32:
        ac_default = AerosolConstants()
        c_true = case["constants"]["rh80_true"]
        assert np.isclose(
            ac_default.rssflx_bin1, c_true["zssflx3"][0], rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            ac_default.rssflx_bin2, c_true["zssflx3"][1], rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            ac_default.rssflx_bin3, c_true["zssflx3"][2], rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            ac_default.rss_rh80_massfac, c_true["rss_rh80_massfac"], rtol=1e-12
        )
        assert np.isclose(
            ac_default.rss_dry_massfac, c_true["rss_dry_massfac"], rtol=1e-12
        )

    pci = _arr(case["pci"], dt)
    plsm = _arr(case["plsm"], dt)
    pclk = _arr(case["pclk"], dt)
    pwind = _arr(case["pwind"], dt)
    psst = _arr(case["psst"], dt)
    prh = _arr(case["prh"], dt)

    c_false = case["constants"]["rh80_false"]
    ac_dry = AerosolConstants(
        rss_rh80_massfac=float(c_false["rss_rh80_massfac"]),
        rss_dry_massfac=float(c_false["rss_dry_massfac"]),
    )

    for mode_label, ac in (("rh80_true", None), ("rh80_false", ac_dry)):
        for scheme in ("gong", "grythe2014", "albert2016"):
            got = diagnose_sea_salt_emission(
                pwind, plsm, pclk, pci, psst, prh, scheme=scheme, aerosol_constants=ac
            )
            assert got.dtype == dt
            exp = np.asarray(case["golden"][mode_label][scheme], dtype=np.float64)
            np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_aer_rad_550nm_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    from fullpos import ThermodynamicConstants

    tc = ThermodynamicConstants()
    AERO_SPECIES_NAMES, *_, diagnose_aerosol_optics_550nm = _import_clouds_aerosol_api()

    case = _load_cases()["aer_rad"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-3 if is_f32 else 1e-11
    atol = 1e-4 if is_f32 else 1e-12

    pap = _arr(case["pap"], dt)
    paph = np.asarray(case["paph"], dtype=np.float64)
    dp = _arr(paph[1:] - paph[:-1], dt)
    pt = _arr(case["pt"], dt)
    pq = _arr(case["pq"], dt)
    paero = np.asarray(case["paero"], dtype=np.float64)
    species = {
        name: _arr(paero[idx], dt) for idx, name in enumerate(AERO_SPECIES_NAMES)
    }

    for ss_rh80_flag, mode_label in ((True, "rh80_true"), (False, "rh80_false")):
        res = diagnose_aerosol_optics_550nm(
            pap, dp, pt, pq, species=species, ss_rh80_flag=ss_rh80_flag, axis=0
        )
        exp = case["golden"][mode_label]
        for py_key, fort_key in (
            ("aod_550", "layer_aod_550"),
            ("ssa_550", "layer_ssa_550"),
            ("asymmetry_550", "layer_asy_550"),
            ("total_aod_550", "total_aod_550"),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(exp[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )
        assert res["extinction_m1"].dtype == dt
        dz_64 = (dp.astype(np.float64) / tc.g) * (
            tc.rd * pt.astype(np.float64) / pap.astype(np.float64)
        )
        exp_ext = np.where(
            dp.astype(np.float64) == 0.0,
            0.0,
            np.asarray(exp["layer_aod_550"], dtype=np.float64) / dz_64,
        )
        np.testing.assert_allclose(res["extinction_m1"], exp_ext, rtol=rtol, atol=atol)


def test_golden_physics_clouds_aerosol_xarray_chunked_parity() -> None:
    if not _has_clouds_aerosol_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs clouds/aerosol extension not available"
        )
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    (
        AERO_SPECIES_NAMES,
        _,
        _,
        diagnose_cloud_cover,
        diagnose_cloud_base_and_levels,
        _,
        diagnose_visibility,
        diagnose_sea_salt_emission,
        diagnose_aerosol_optics_550nm,
    ) = _import_clouds_aerosol_api()
    cases = _load_cases()

    # 1. Cloud cover chunked parity (Max-Ran & Generalized Exponential)
    cld_case = cases["cldpp"]
    paph_da = xr.DataArray(
        np.asarray(cld_case["paph"], dtype=np.float64), dims=("half_level", "column")
    )
    pa_da = xr.DataArray(
        np.asarray(cld_case["pa"], dtype=np.float64), dims=("level", "column")
    )
    pap_da = xr.DataArray(
        np.asarray(cld_case["pap"], dtype=np.float64), dims=("level", "column")
    )
    t_da = xr.DataArray(
        np.asarray(cld_case["t"], dtype=np.float64), dims=("level", "column")
    )
    lat_da = xr.DataArray(
        np.asarray(cld_case["lat_rad"], dtype=np.float64), dims=("column",)
    )

    cc_mono = diagnose_cloud_cover(
        paph_da,
        pa_da,
        scheme="generalized_exponential",
        decorr_lat_mode="cosine_sq_lat",
        p_mid=pap_da,
        t=t_da,
        lat_rad=lat_da,
        vertical_dim="level",
        half_level_dim="half_level",
    )
    cc_chunked = diagnose_cloud_cover(
        paph_da.chunk({"half_level": 4, "column": 3}),
        pa_da.chunk({"level": 3, "column": 3}),
        scheme="generalized_exponential",
        decorr_lat_mode="cosine_sq_lat",
        p_mid=pap_da.chunk({"level": 3, "column": 3}),
        t=t_da.chunk({"level": 3, "column": 3}),
        lat_rad=lat_da.chunk({"column": 3}),
        vertical_dim="level",
        half_level_dim="half_level",
        chunks={"level": 3, "column": 3},
    )
    exp_cc = cld_case["golden"]["ecrad_exp_ran_ndecolat_2"]
    for py_key, fort_key in (
        ("tcc", "pct"),
        ("hcc", "pch"),
        ("mcc", "pcm"),
        ("lcc", "pcl"),
    ):
        np.testing.assert_allclose(
            cc_mono[py_key].values, exp_cc[fort_key], rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            cc_chunked[py_key].values, exp_cc[fort_key], rtol=1e-11, atol=1e-12
        )

    # 2. Cloud base & levels chunked parity
    dc_case = cases["diag_clouds"]["levels_and_base"]
    p_dc = xr.DataArray(
        np.asarray(dc_case["pap"], dtype=np.float64), dims=("level", "column")
    )
    t_dc = xr.DataArray(
        np.asarray(dc_case["pt"], dtype=np.float64), dims=("level", "column")
    )
    q_dc = xr.DataArray(
        np.asarray(dc_case["pq"], dtype=np.float64), dims=("level", "column")
    )
    ql_dc = xr.DataArray(
        np.asarray(dc_case["pl"], dtype=np.float64), dims=("level", "column")
    )
    qi_dc = xr.DataArray(
        np.asarray(dc_case["pi"], dtype=np.float64), dims=("level", "column")
    )
    pa_dc = xr.DataArray(
        np.asarray(dc_case["pa"], dtype=np.float64), dims=("level", "column")
    )
    g_dc = xr.DataArray(
        np.asarray(dc_case["pgeo"], dtype=np.float64), dims=("level", "column")
    )
    pgeoh_dc = np.asarray(dc_case["pgeoh"], dtype=np.float64)
    ldcum_dc = np.asarray(dc_case["ldcum"], dtype=np.int32)
    kcbot_dc = np.asarray(dc_case["kcbot_0idx"], dtype=np.int32)
    conv_dc = xr.DataArray(
        np.asarray(
            [
                pgeoh_dc[kcbot_dc[j], j] / 9.80665 if ldcum_dc[j] != 0 else 25000.0
                for j in range(int(dc_case["ncol"]))
            ],
            dtype=np.float64,
        ),
        dims=("column",),
    )
    dc_chunked = diagnose_cloud_base_and_levels(
        p_dc.chunk({"level": 4, "column": 3}),
        t_dc.chunk({"level": 4, "column": 3}),
        q_dc.chunk({"level": 4, "column": 3}),
        ql_dc.chunk({"level": 4, "column": 3}),
        qi_dc.chunk({"level": 4, "column": 3}),
        pa_dc.chunk({"level": 4, "column": 3}),
        g_dc.chunk({"level": 4, "column": 3}),
        cbase_conv_m=conv_dc.chunk({"column": 3}),
        vertical_dim="level",
        chunks={"level": 4, "column": 3},
    )
    for py_key, fort_key in (
        ("cbase_m", "pcbase"),
        ("ceiling_m", "pcbasea"),
        ("zero_deg_level_m", "p0degl"),
        ("minus10_deg_level_m", "pm10degl"),
        ("twetb_0c_level_m", "pztwetb_0c"),
        ("twetb_1c_level_m", "pztwetb_1c"),
    ):
        np.testing.assert_allclose(
            dc_chunked[py_key].values,
            dc_case["golden"][fort_key],
            rtol=1e-11,
            atol=1e-10,
        )

    # 3. RADVIS visibility chunked parity
    rv_case = cases["radvis"]
    rv_dims = ("column",)
    vis_chunked = diagnose_visibility(
        xr.DataArray(
            np.asarray(rv_case["p"][-1], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        xr.DataArray(
            np.asarray(rv_case["t"][-1], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        xr.DataArray(
            np.asarray(rv_case["ql"][-1], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        xr.DataArray(
            np.asarray(rv_case["qi"][-1], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        xr.DataArray(
            np.asarray(rv_case["qr"][-1], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        xr.DataArray(
            np.asarray(rv_case["qs"][-1], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        aer_ext=xr.DataArray(
            np.asarray(rv_case["aer_ext"], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 4}),
        algorithm="obs_fit",
        chunks={"column": 4},
    )
    np.testing.assert_allclose(
        vis_chunked["vis_all"].values,
        rv_case["golden"]["obsfit"]["pvisall"],
        rtol=1e-11,
        atol=1e-12,
    )

    # 4. Sea-salt emission & 550 nm aerosol optics chunked parity
    ss_case = cases["aer_ssalt"]
    ss_chunked = diagnose_sea_salt_emission(
        xr.DataArray(
            np.asarray(ss_case["pwind"], dtype=np.float64), dims=rv_dims
        ).chunk({"column": 3}),
        xr.DataArray(np.asarray(ss_case["plsm"], dtype=np.float64), dims=rv_dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(ss_case["pclk"], dtype=np.float64), dims=rv_dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(ss_case["pci"], dtype=np.float64), dims=rv_dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(ss_case["psst"], dtype=np.float64), dims=rv_dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(ss_case["prh"], dtype=np.float64), dims=rv_dims).chunk(
            {"column": 3}
        ),
        scheme="gong",
        chunks={"column": 3},
    )
    np.testing.assert_allclose(
        ss_chunked.values,
        ss_case["golden"]["rh80_true"]["gong"],
        rtol=1e-11,
        atol=1e-16,
    )

    ar_case = cases["aer_rad"]
    ar_dims = ("level", "column")
    paph_ar = np.asarray(ar_case["paph"], dtype=np.float64)
    paero_ar = np.asarray(ar_case["paero"], dtype=np.float64)
    ar_species = {
        name: xr.DataArray(paero_ar[idx], dims=ar_dims).chunk({"column": 2})
        for idx, name in enumerate(AERO_SPECIES_NAMES)
    }
    ar_chunked = diagnose_aerosol_optics_550nm(
        xr.DataArray(np.asarray(ar_case["pap"], dtype=np.float64), dims=ar_dims).chunk(
            {"column": 2}
        ),
        xr.DataArray(paph_ar[1:] - paph_ar[:-1], dims=ar_dims).chunk({"column": 2}),
        xr.DataArray(np.asarray(ar_case["pt"], dtype=np.float64), dims=ar_dims).chunk(
            {"column": 2}
        ),
        xr.DataArray(np.asarray(ar_case["pq"], dtype=np.float64), dims=ar_dims).chunk(
            {"column": 2}
        ),
        species=ar_species,
        ss_rh80_flag=True,
        vertical_dim="level",
        chunks={"column": 2},
    )
    np.testing.assert_allclose(
        ar_chunked["total_aod_550"].values,
        ar_case["golden"]["rh80_true"]["total_aod_550"],
        rtol=1e-11,
        atol=1e-12,
    )

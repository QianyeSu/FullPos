"""Offline parity gates against compiled official OpenIFS CY49R1 PBL Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
PHYSICS_PBL_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy49r1_physics_pbl_v1.json"
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_pbl_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "PblConstants")
        and hasattr(rs, "StreamingPblHeightAccumulator")
        and hasattr(rs, "physics_diagnose_pbl_height")
        and hasattr(rs, "physics_diagnose_tofd")
    )


def _import_pbl_api() -> tuple[Any, ...]:
    from fullpos.physics import (
        PblConstants,
        diagnose_eis,
        diagnose_inversion_strength,
        diagnose_layer_richardson,
        diagnose_pbl_height,
        diagnose_refractivity_ducting,
        diagnose_tofd,
        diagnose_turbulence_edr,
    )

    return (
        PblConstants,
        diagnose_pbl_height,
        diagnose_eis,
        diagnose_inversion_strength,
        diagnose_layer_richardson,
        diagnose_turbulence_edr,
        diagnose_refractivity_ducting,
        diagnose_tofd,
    )


def test_openifs_cy49r1_physics_pbl_golden_fixture_valid() -> None:
    assert PHYSICS_PBL_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {PHYSICS_PBL_FIXTURE_PATH}"
    )
    assert PHYSICS_PBL_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(PHYSICS_PBL_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy49r1_pbl.py"
    assert (
        prov["routine_or_api"]
        == "VDFDPBL,VDFEIS,VDFTOFDC,DUCTDIA,DIAG_TURB,VDFHGHTN_RI"
    )


@functools.cache
def _load_pbl_cases() -> dict[str, Any]:
    return load_golden_fixture(PHYSICS_PBL_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vdfdpbl_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    from fullpos import ThermodynamicConstants

    tc = ThermodynamicConstants()
    _, diagnose_pbl_height, *_ = _import_pbl_api()

    case = _load_pbl_cases()["vdfdpbl"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 5e-2 if is_f32 else 1e-12

    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    t = _arr(case["t"], dt)
    q = _arr(case["q"], dt)
    geom = _arr(case["geom"], dt)
    khfl = _arr(case["khfl"], dt)
    kqfl = _arr(case["kqfl"], dt)
    exp_blh = np.asarray(case["golden"]["pdhpbl"], dtype=np.float64)

    blh = diagnose_pbl_height(u, v, t, q, geom, axis=0)
    assert blh.dtype == dt
    np.testing.assert_allclose(blh, exp_blh, rtol=rtol, atol=atol)
    # Column 4 exercises the ZPARZI = 1000 m fallback when zrilev <= 0.25 everywhere.
    assert np.isclose(float(blh[4]), 1000.0, rtol=rtol, atol=atol)

    res_flux = diagnose_pbl_height(u, v, t, q, geom, khfl=khfl, kqfl=kqfl, axis=0)
    assert res_flux["blh"].dtype == dt
    assert res_flux["w_star"].dtype == dt
    np.testing.assert_allclose(res_flux["blh"], exp_blh, rtol=rtol, atol=atol)
    t_bot = t[-1].astype(np.float64)
    q_bot = q[-1].astype(np.float64)
    khvfl = khfl.astype(np.float64) + tc.retv * t_bot * kqfl.astype(np.float64)
    tv_bot = t_bot * (1.0 + tc.retv * q_bot)
    exp_w_star = np.where(
        (khvfl < 0.0) & (tv_bot > 0.0) & (exp_blh > 0.0),
        np.cbrt(np.maximum((-tc.g / tv_bot) * khvfl * exp_blh, 0.0)),
        0.0,
    )
    np.testing.assert_allclose(res_flux["w_star"], exp_w_star, rtol=rtol, atol=atol)
    assert float(res_flux["w_star"][2]) > 0.0
    assert float(res_flux["w_star"][0]) == 0.0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vdfeis_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    from fullpos import ThermodynamicConstants
    from fullpos import physics as fp_phys

    tc = ThermodynamicConstants()
    pc = fp_phys.PblConstants()
    mc = fp_phys.MoistThermoConstants()
    _, _, diagnose_eis, diagnose_inversion_strength, *_ = _import_pbl_api()

    case = _load_pbl_cases()["vdfeis"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-2 if is_f32 else 1e-12

    t = _arr(case["t"], dt)
    q = _arr(case["q"], dt)
    p = _arr(case["p"], dt)
    geom = _arr(case["geom"], dt)
    lcl_given = _arr(case["lcl"], dt)
    k_upper = int(case["k_upper_0idx"])
    k_mid = int(case["k_mid_0idx"])

    for lcl_arg, gold_key in ((None, "ldclcomp_true"), (lcl_given, "ldclcomp_false")):
        exp = np.asarray(case["golden"][gold_key], dtype=np.float64)
        res_2d = diagnose_eis(
            t[-1],
            q[-1],
            p[-1],
            t[k_upper],
            p[k_upper],
            geom[k_upper],
            p_mid=p[k_mid],
            lcl=lcl_arg,
        )
        assert res_2d["eis"].dtype == dt
        assert res_2d["is_stratocumulus"].dtype == np.bool_
        np.testing.assert_allclose(res_2d["eis"], exp, rtol=rtol, atol=atol)
        np.testing.assert_array_equal(res_2d["is_stratocumulus"], exp > 5.0)

        t_sfc_64 = t[-1].astype(np.float64)
        q_sfc_64 = q[-1].astype(np.float64)
        p_sfc_64 = p[-1].astype(np.float64)
        t_up_64 = t[k_upper].astype(np.float64)
        p_up_64 = p[k_upper].astype(np.float64)
        p_mid_64 = p[k_mid].astype(np.float64)

        exp_lts = (
            t_up_64 * (pc.eis_p_ref_pa / p_up_64) ** tc.rkappa
            - t_sfc_64 * (pc.eis_p_ref_pa / p_sfc_64) ** tc.rkappa
        )
        if lcl_arg is None:
            za = np.log(np.maximum(q_sfc_64, pc.eis_q_min) * p_sfc_64 / pc.eis_e0_pa)
            td = (mc.r4les * za - mc.r3les * tc.t_ref) / (za - mc.r3les)
            exp_lcl = pc.eis_espy_coeff * (t_sfc_64 - td)
        else:
            exp_lcl = lcl_arg.astype(np.float64)
        t_bar = 0.5 * (t_sfc_64 + t_up_64)
        qs_850 = fp_phys.diagnose_satur(p_mid_64, t_bar, flag="cloud")
        exp_gamma_m = (tc.g / tc.cp_dry) * (
            1.0
            - (1.0 + tc.lv * qs_850 / (tc.rd * t_bar))
            / (1.0 + (tc.lv**2) * qs_850 / (tc.cp_dry * tc.rv * t_bar**2))
        )
        np.testing.assert_allclose(res_2d["lts"], exp_lts, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res_2d["lcl_m"], exp_lcl, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            res_2d["gamma_m_850"], exp_gamma_m, rtol=rtol, atol=atol
        )

        res_3d = diagnose_inversion_strength(
            t,
            q,
            p,
            geom,
            k_upper=k_upper,
            k_mid=k_mid,
            lcl=lcl_arg,
            axis=0,
        )
        assert res_3d["eis"].dtype == dt
        np.testing.assert_allclose(res_3d["eis"], exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res_3d["lts"], exp_lts, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res_3d["lcl_m"], exp_lcl, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            res_3d["gamma_m_850"], exp_gamma_m, rtol=rtol, atol=atol
        )
        np.testing.assert_array_equal(res_3d["is_stratocumulus"], exp > 5.0)
        z_4 = float(geom[4, 0]) / tc.g
        z_3 = float(geom[3, 0]) / tc.g
        exp_inv_base = np.array(
            [z_4, z_4, np.nan, np.nan, np.nan, np.nan], dtype=np.float64
        )
        exp_inv_top = np.array(
            [z_3, z_3, np.nan, np.nan, np.nan, np.nan], dtype=np.float64
        )
        exp_inv_str = np.array([2.5, 2.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        np.testing.assert_allclose(
            res_3d["inversion_base_m"],
            exp_inv_base,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            res_3d["inversion_top_m"], exp_inv_top, rtol=rtol, atol=atol, equal_nan=True
        )
        np.testing.assert_allclose(
            res_3d["inversion_strength_k"], exp_inv_str, rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vdfhghtn_layer_richardson_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    from fullpos import ThermodynamicConstants

    tc = ThermodynamicConstants()
    _, _, _, _, diagnose_layer_richardson, *_ = _import_pbl_api()

    case = _load_pbl_cases()["vdfhghtn"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-2 if is_f32 else 1e-12

    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    t = _arr(case["t"], dt)
    q = _arr(case["q"], dt)
    geom = _arr(case["geom"], dt)
    khfl = _arr(case["khfl"], dt)
    kqfl = _arr(case["kqfl"], dt)
    blh = _arr(np.full(int(case["ncol"]), 1000.0), dt)

    exp_pri = np.asarray(case["golden"]["pri"], dtype=np.float64)
    exp_khvfl = np.asarray(case["golden"]["pkhvfl"], dtype=np.float64)

    pri = diagnose_layer_richardson(u, v, t, q, geom, axis=0)
    assert pri.dtype == dt
    np.testing.assert_allclose(pri, exp_pri, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(pri[-1], np.zeros(int(case["ncol"]), dtype=dt))

    res = diagnose_layer_richardson(
        u, v, t, q, geom, khfl=khfl, kqfl=kqfl, blh=blh, axis=0
    )
    assert res["khvfl"].dtype == dt
    assert res["w_star"].dtype == dt
    np.testing.assert_allclose(res["pri"], exp_pri, rtol=rtol, atol=atol)
    np.testing.assert_allclose(res["khvfl"], exp_khvfl, rtol=rtol, atol=atol)
    t_bot = t[-1].astype(np.float64)
    q_bot = q[-1].astype(np.float64)
    khvfl = khfl.astype(np.float64) + tc.retv * t_bot * kqfl.astype(np.float64)
    tv_bot = t_bot * (1.0 + tc.retv * q_bot)
    blh_64 = blh.astype(np.float64)
    exp_w_star = np.where(
        (khvfl < 0.0) & (tv_bot > 0.0) & (blh_64 > 0.0),
        np.cbrt(np.maximum((-tc.g / tv_bot) * khvfl * blh_64, 0.0)),
        0.0,
    )
    np.testing.assert_allclose(res["w_star"], exp_w_star, rtol=rtol, atol=atol)
    assert float(res["w_star"][0]) > 0.0
    assert float(res["w_star"][4]) > 0.0
    assert float(res["w_star"][2]) == 0.0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_diag_turb_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    _, _, _, _, _, diagnose_turbulence_edr, _, _ = _import_pbl_api()

    case = _load_pbl_cases()["diag_turb"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    tend_udif = _arr(case["tend_udif"], dt)
    tend_vdif = _arr(case["tend_vdif"], dt)
    tenogw_u = _arr(case["tenogw_u"], dt)
    tenogw_v = _arr(case["tenogw_v"], dt)
    disscu = _arr(case["pdisscu"], dt)
    k_top = int(case["k_top_0idx"])

    res_off = diagnose_turbulence_edr(
        u,
        v,
        tend_udif,
        tend_vdif,
        tenogw_u,
        tenogw_v,
        disscu,
        k_top=k_top,
        axis=0,
    )
    exp_off = case["golden"]["legwwms_false"]
    assert res_off["edr_cat"].dtype == dt
    assert res_off["edr_mwt"].dtype == dt
    np.testing.assert_allclose(
        res_off["edr_cat"],
        np.asarray(exp_off["pedrp1"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        res_off["edr_mwt"],
        np.asarray(exp_off["pedrp2"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )

    res_on = diagnose_turbulence_edr(
        u,
        v,
        tend_udif,
        tend_vdif,
        tenogw_u,
        tenogw_v,
        disscu,
        k_top=k_top,
        k_type=np.ascontiguousarray(case["ktype"], dtype=np.int32),
        k_launch=int(case["k_launch_0idx"]),
        k_heat_top=int(case["k_heat_top_0idx"]),
        k_heat_bot=int(case["k_heat_bot_0idx"]),
        tend_t=_arr(case["tend_t"], dt),
        paph=_arr(case["paph"], dt),
        axis=0,
    )
    exp_on = case["golden"]["legwwms_true"]
    np.testing.assert_allclose(
        res_on["edr_cat"],
        np.asarray(exp_on["pedrp1"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        res_on["edr_mwt"],
        np.asarray(exp_on["pedrp2"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_ductdia_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    _, _, _, _, _, _, diagnose_refractivity_ducting, _ = _import_pbl_api()

    case = _load_pbl_cases()["ductdia"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-1 if is_f32 else 1e-12

    t = _arr(case["t"], dt)
    q = _arr(case["q"], dt)
    p = _arr(case["p"], dt)
    geom = _arr(case["geom"], dt)
    exp = case["golden"]

    res_full = diagnose_refractivity_ducting(
        t, q, p, geom, return_refractivity=True, axis=0
    )
    res_stream = diagnose_refractivity_ducting(
        t, q, p, geom, return_refractivity=False, axis=0
    )

    assert res_full["refractivity"].dtype == dt
    np.testing.assert_allclose(
        res_full["refractivity"],
        np.asarray(exp["prefrac"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    for py_key, fort_key in (
        ("dndz_min", "pdndz_min"),
        ("dndz_avg", "pdndz_avg"),
        ("duct_base_height", "pzdcbot"),
        ("trapping_base_height", "pztlbot"),
        ("trapping_top_height", "pztltop"),
    ):
        exp_arr = np.asarray(exp[fort_key], dtype=np.float64)
        np.testing.assert_allclose(res_full[py_key], exp_arr, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res_stream[py_key], exp_arr, rtol=rtol, atol=atol)

    # Explicit regime checks: surface duct, elevated ZM_SURF < ZM_MIN, elevated ZM_SURF >= ZM_MIN,
    # no duct (-1.0), and trapping gradient strictly above 2500 m ignored (-1.0).
    assert float(res_stream["trapping_base_height"][0]) == 0.0
    assert float(res_stream["duct_base_height"][1]) > 0.0
    assert float(res_stream["duct_base_height"][2]) == 0.0
    assert float(res_stream["trapping_base_height"][2]) > 0.0
    assert float(res_stream["trapping_base_height"][3]) == -1.0
    assert float(res_stream["trapping_base_height"][4]) == -1.0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vdftofdc_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    PblConstants, *_, diagnose_tofd = _import_pbl_api()

    case = _load_pbl_cases()["vdftofdc"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32

    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    geom = _arr(case["geom"], dt)
    sigflt = _arr(case["sigflt"], dt)
    exp = np.asarray(case["golden"]["ptofdc"], dtype=np.float64)

    # Default f64 PblConstants differs from CY49R1 vdftofdc.F90:106-122 single-precision
    # literals widened to JPRB by rel_diff ~3e-7; assert rtol=1e-6 for f64 defaults.
    got_default = diagnose_tofd(u, v, geom, sigflt, axis=0)
    assert got_default.dtype == dt
    np.testing.assert_allclose(
        got_default,
        exp,
        rtol=5e-4 if is_f32 else 1e-6,
        atol=1e-7 if is_f32 else 1e-12,
    )

    if not is_f32:
        # With Fortran f32-widened literals explicitly supplied via PblConstants,
        # float64 parity tightens to <= 1e-11.
        f32_pbl = PblConstants(
            tofd_cmd=float(np.float32(0.005)),
            tofd_corr=float(np.float32(0.6)),
            tofd_k1=float(np.float32(0.003)),
            tofd_ih=float(np.float32(0.00102)),
            tofd_kflt=float(np.float32(0.00035)),
            tofd_n1=float(np.float32(-1.9)),
            tofd_n2=float(np.float32(-2.8)),
            tofd_ic=float(np.float32(2.109)),
            tofd_in=float(np.float32(-1.2)),
        )
        got_exact = diagnose_tofd(u, v, geom, sigflt, pbl_constants=f32_pbl, axis=0)
        np.testing.assert_allclose(got_exact, exp, rtol=1e-11, atol=1e-12)

    # Levels strictly above 5000 m (indices 0..2) and flat terrain column (col 3) are 0.0.
    np.testing.assert_array_equal(
        got_default[:3], np.zeros((3, int(case["ncol"])), dtype=dt)
    )
    np.testing.assert_array_equal(
        got_default[:, 3], np.zeros(int(case["nlev"]), dtype=dt)
    )


def test_golden_physics_pbl_xarray_chunked_parity() -> None:
    if not _has_pbl_native():
        pytest.skip("compiled fullpos._fullpos_rs PBL extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    _, diagnose_pbl_height, *_, diagnose_tofd = _import_pbl_api()

    pbl_case = _load_pbl_cases()["vdfdpbl"]
    dims = ("level", "column")
    u_da = xr.DataArray(np.asarray(pbl_case["u"], dtype=np.float64), dims=dims)
    v_da = xr.DataArray(np.asarray(pbl_case["v"], dtype=np.float64), dims=dims)
    t_da = xr.DataArray(np.asarray(pbl_case["t"], dtype=np.float64), dims=dims)
    q_da = xr.DataArray(np.asarray(pbl_case["q"], dtype=np.float64), dims=dims)
    geom_da = xr.DataArray(np.asarray(pbl_case["geom"], dtype=np.float64), dims=dims)

    got_mono = diagnose_pbl_height(
        u_da, v_da, t_da, q_da, geom_da, vertical_dim="level"
    )
    got_chunked = diagnose_pbl_height(
        u_da.chunk({"level": 4, "column": 3}),
        v_da.chunk({"level": 4, "column": 3}),
        t_da.chunk({"level": 4, "column": 3}),
        q_da.chunk({"level": 4, "column": 3}),
        geom_da.chunk({"level": 4, "column": 3}),
        vertical_dim="level",
        chunks={"level": 4, "column": 3},
    )
    exp_blh = np.asarray(pbl_case["golden"]["pdhpbl"], dtype=np.float64)
    np.testing.assert_allclose(got_mono.values, exp_blh, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_chunked.values, exp_blh, rtol=1e-11, atol=1e-12)

    tofd_case = _load_pbl_cases()["vdftofdc"]
    u_t = xr.DataArray(np.asarray(tofd_case["u"], dtype=np.float64), dims=dims)
    v_t = xr.DataArray(np.asarray(tofd_case["v"], dtype=np.float64), dims=dims)
    g_t = xr.DataArray(np.asarray(tofd_case["geom"], dtype=np.float64), dims=dims)
    sig_t = xr.DataArray(
        np.asarray(tofd_case["sigflt"], dtype=np.float64), dims=("column",)
    )

    tofd_mono = diagnose_tofd(u_t, v_t, g_t, sig_t, vertical_dim="level")
    tofd_chunked = diagnose_tofd(
        u_t.chunk({"column": 2}),
        v_t.chunk({"column": 2}),
        g_t.chunk({"column": 2}),
        sig_t.chunk({"column": 2}),
        vertical_dim="level",
        chunks={"column": 2},
    )
    exp_tofd = np.asarray(tofd_case["golden"]["ptofdc"], dtype=np.float64)
    np.testing.assert_allclose(tofd_mono.values, exp_tofd, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(tofd_chunked.values, exp_tofd, rtol=1e-6, atol=1e-12)

"""Offline parity gates against compiled OpenIFS CY50R1 upgrade Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
CY50R1_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy50r1_upgrades_v1.json"
EXPECTED_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"


def _has_cy50r1_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "diagnose_tropopause_pressure",
            "sl3d_apply_qm_limiter",
            "IcingConstants",
            "physics_diagnose_icing",
            "LowLevelEdrConfig",
            "physics_diagnose_low_level_edr",
            "EddyDiffusivityConstants",
            "physics_diagnose_eddy_diffusivity",
        )
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(CY50R1_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def test_openifs_cy50r1_upgrades_golden_fixture_valid() -> None:
    assert CY50R1_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {CY50R1_FIXTURE_PATH}"
    )
    assert CY50R1_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(CY50R1_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY50R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy50r1.py"
    assert prov["routine_or_api"] == "TROPLEV,FPEDRD_LL,LAQMLIMITER,FPICING,VDFEXCU"

    cases = payload["cases"]
    for key in ("troplev", "fpedrd_ll", "laqmlimiter", "fpicing", "vdfexcu"):
        assert key in cases and cases[key], f"Missing case group {key!r}"

    # Verify TROPLEV covers divergent KTROPTYPE regimes + fallback column
    tr_gold = cases["troplev"]["golden"]
    assert set(tr_gold) == {f"ktroptype_{i}" for i in range(1, 5)}
    assert tr_gold["ktroptype_1"][3] != tr_gold["ktroptype_4"][3]
    for k in range(1, 5):
        assert tr_gold[f"ktroptype_{k}"][5] == 32

    # Verify FPEDRD_LL low-level height cutoff (< 3010 m vs >= 3010 m) and CDCONF='P'
    edr_gold = cases["fpedrd_ll"]["golden"]
    assert np.max(np.abs(np.asarray(edr_gold["default_P"]))) == 0.0
    assert np.max(np.abs(np.asarray(edr_gold["default_H"])[5:])) == 0.0
    assert np.max(np.abs(np.asarray(edr_gold["default_H"])[:5])) > 0.5

    # Verify LAQMLIMITER vertical conservation on interior columns
    for gname in ("heterogeneous", "uniform"):
        lq = cases["laqmlimiter"][gname]
        deta = np.diff(np.asarray(lq["vetah"], dtype=np.float64))[:, None]
        mass_in = (deta * np.asarray(lq["pxf"], dtype=np.float64)).sum(axis=0)
        mass_cons = (
            deta * np.asarray(lq["golden"]["ldqm3dcons_true"], dtype=np.float64)
        ).sum(axis=0)
        np.testing.assert_allclose(mass_cons[:3], mass_in[:3], rtol=1e-12, atol=1e-12)

    # Verify FPICING boundary discontinuity and RH=80% / 100% clamp
    ic_arr = np.asarray(cases["fpicing"]["golden"]["ldfprh100_false"], dtype=np.float64)
    np.testing.assert_array_equal(
        ic_arr,
        np.asarray(cases["fpicing"]["golden"]["ldfprh100_omitted"], dtype=np.float64),
    )
    assert np.allclose(
        ic_arr,
        np.asarray(cases["fpicing"]["golden"]["ldfprh100_true"], dtype=np.float64),
        rtol=1e-13,
        atol=1e-13,
    )
    assert ic_arr[3, 5] == 100.0
    assert ic_arr[4, 5] < 100.0
    assert np.max(ic_arr[:, 1]) == 0.0

    # Verify VDFEXCU integer_pa and fractional_ptrop cases
    v_int = cases["vdfexcu"]["integer_pa"]["golden"]
    assert set(v_int) == {"ndiff0", "ndiff1", "ndiff2_upper1000", "ndiff2_upper0"}
    v_frac = cases["vdfexcu"]["fractional_ptrop"]
    itrop = v_frac["golden"]["ndiff2_upper1000"]["iklevtrop_1idx"][0]
    ptrop_val = v_frac["papm1"][itrop - 1][0]
    assert ptrop_val != np.floor(ptrop_val)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_troplev_all_modes_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_cy50r1_native():
        pytest.skip("compiled fullpos._fullpos_rs CY50R1 extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    from fullpos.vertical import diagnose_tropopause

    case = _load_cases()["troplev"]
    dt = np.dtype(dtype)

    t_da = xr.DataArray(_arr(case["t"], dt), dims=("level", "column"))
    q_da = xr.DataArray(_arr(case["q"], dt), dims=("level", "column"))
    p_da = xr.DataArray(_arr(case["presf"], dt), dims=("level", "column"))

    method_pairs = (
        ("troplev", "ktroptype_1", False),
        ("humidity", "ktroptype_2", True),
        ("tropopause_layer", "ktroptype_3", True),
        ("troplev_wmo", "ktroptype_4", False),
    )
    for method, gold_key, need_q in method_pairs:
        exp_1idx = np.asarray(case["golden"][gold_key], dtype=np.int32)
        res = diagnose_tropopause(
            t_da,
            pressure=p_da,
            specific_humidity=q_da if need_q else None,
            method=method,
            auto_stream=False,
        )
        np.testing.assert_array_equal(res["level_index"].values, exp_1idx)
        assert res["pressure"].dtype == dt
        assert res["temperature"].dtype == dt

        # Check Dask-chunked parity for pressure-level inputs
        res_chunked = diagnose_tropopause(
            t_da.chunk({"level": 11, "column": 3}),
            pressure=p_da.chunk({"level": 11, "column": 3}),
            specific_humidity=q_da.chunk({"level": 11, "column": 3})
            if need_q
            else None,
            method=method,
        )
        np.testing.assert_array_equal(res_chunked["level_index"].values, exp_1idx)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_fpedrd_ll_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_cy50r1_native():
        pytest.skip("compiled fullpos._fullpos_rs CY50R1 extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    from fullpos.physics import LowLevelEdrConfig, diagnose_low_level_edr

    case = _load_cases()["fpedrd_ll"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    h_lev = _arr(case["pxlev"], np.float64)
    wnd = _arr(case["wnd"], dt)
    edr = _arr(case["edr"], dt)
    tke = _arr(case["tke"], dt)

    got_h = diagnose_low_level_edr(
        h_lev, wind_speed=wnd, edr=edr, tke=tke, height_level_mode=True, axis=0
    )
    assert got_h.dtype == dt
    np.testing.assert_allclose(
        got_h,
        np.asarray(case["golden"]["default_H"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )

    got_p = diagnose_low_level_edr(
        h_lev, wind_speed=wnd, edr=edr, tke=tke, height_level_mode=False, axis=0
    )
    np.testing.assert_array_equal(got_p, np.zeros_like(got_p))

    cfg_wnd = LowLevelEdrConfig(combine_wind=True, combine_edr=False, combine_tke=False)
    got_wnd = diagnose_low_level_edr(
        h_lev, wind_speed=wnd, edr=edr, tke=tke, config=cfg_wnd, axis=0
    )
    np.testing.assert_allclose(
        got_wnd,
        np.asarray(case["golden"]["wnd_only_H"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )

    cfg_noconv = LowLevelEdrConfig(convert_edrdc=False)
    got_noconv = diagnose_low_level_edr(
        h_lev, wind_speed=wnd, edr=edr, tke=tke, config=cfg_noconv, axis=0
    )
    np.testing.assert_allclose(
        got_noconv,
        np.asarray(case["golden"]["no_convert_H"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )

    if not is_f32:
        wnd_da = xr.DataArray(wnd, dims=("level", "column")).chunk(
            {"level": 4, "column": 2}
        )
        edr_da = xr.DataArray(edr, dims=("level", "column")).chunk(
            {"level": 4, "column": 2}
        )
        tke_da = xr.DataArray(tke, dims=("level", "column")).chunk(
            {"level": 4, "column": 2}
        )
        got_xr = diagnose_low_level_edr(
            h_lev, wind_speed=wnd_da, edr=edr_da, tke=tke_da, vertical_dim="level"
        )
        np.testing.assert_allclose(got_xr.values, got_h, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_laqmlimiter_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_cy50r1_native():
        pytest.skip("compiled fullpos._fullpos_rs CY50R1 extension not available")
    xr = pytest.importorskip("xarray")
    from fullpos.vertical import apply_qm_limiter

    cases = _load_cases()["laqmlimiter"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-12
    atol = 1e-5 if is_f32 else 1e-12

    for gname in ("heterogeneous", "uniform"):
        c = cases[gname]
        pxf = _arr(c["pxf"], dt)
        zmin = _arr(c["zmin"], dt)
        zmax = _arr(c["zmax"], dt)
        vetah = np.asarray(c["vetah"], dtype=np.float64)

        for cons, gkey in ((False, "ldqm3dcons_false"), (True, "ldqm3dcons_true")):
            exp = np.asarray(c["golden"][gkey], dtype=np.float64)
            got = apply_qm_limiter(
                pxf, zmin, zmax, vetah=vetah, conserve_vertical=cons, axis=0
            )
            assert got.dtype == dt
            np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol)

            # xarray DataArray parity with vertical axis moved
            pxf_da = xr.DataArray(pxf.T, dims=("column", "level"))
            got_da = apply_qm_limiter(
                pxf_da,
                xr.DataArray(zmin.T, dims=("column", "level")),
                xr.DataArray(zmax.T, dims=("column", "level")),
                vetah=vetah,
                conserve_vertical=cons,
                dim="level",
            )
            np.testing.assert_allclose(got_da.values.T, got, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_fpicing_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_cy50r1_native():
        pytest.skip("compiled fullpos._fullpos_rs CY50R1 extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    from fullpos.physics import IcingConstants, diagnose_icing

    case = _load_cases()["fpicing"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 5e-3 if is_f32 else 1e-12

    t = _arr(case["t"], dt)
    rh_frac = _arr(case["rh_fraction"], dt)
    rh_pct = _arr(case["rh_percent"], dt)

    got_frac = diagnose_icing(t, rh_frac, rh_in_percent=False)
    got_pct = diagnose_icing(t, rh_pct, rh_in_percent=True)
    assert got_frac.dtype == dt
    assert got_pct.dtype == dt

    # Note: in float32, casting T_c + 273.15 across discontinuous thresholds (-5, -15, -21 C)
    # shifts values by ~1e-5 K across the branch boundary; skip those boundary rows in f32.
    exp_frac = np.asarray(case["golden"]["ldfprh100_false"], dtype=np.float64)
    exp_pct = np.asarray(case["golden"]["ldfprh100_true"], dtype=np.float64)
    if is_f32:
        keep = np.ones(t.shape[0], dtype=bool)
        keep[[3, 4, 7, 8, 11, 12]] = False
        np.testing.assert_allclose(got_frac[keep], exp_frac[keep], rtol=rtol, atol=atol)
        np.testing.assert_allclose(got_pct[keep], exp_pct[keep], rtol=rtol, atol=atol)
    else:
        np.testing.assert_allclose(got_frac, exp_frac, rtol=rtol, atol=atol)
        np.testing.assert_allclose(got_pct, exp_pct, rtol=rtol, atol=atol)

    if not is_f32:
        t_da = xr.DataArray(t, dims=("level", "rh")).chunk({"level": 8, "rh": 4})
        rh_da = xr.DataArray(rh_frac, dims=("level", "rh")).chunk({"level": 8, "rh": 4})
        got_da = diagnose_icing(t_da, rh_da, icing_constants=IcingConstants())
        np.testing.assert_allclose(got_da.values, exp_frac, rtol=rtol, atol=atol)


def _run_vdfexcu_case(
    case: dict[str, Any],
    dt: np.dtype[Any],
    *,
    eddy_constants: Any,
) -> dict[str, Any]:
    from fullpos.physics import diagnose_eddy_diffusivity

    k_inv = np.asarray(case["kinv_1idx"], dtype=np.uint32) - 1
    k_cbase = np.asarray(case["kcbase_1idx"], dtype=np.uint32) - 1
    k_ctop = np.asarray(case["kctop_1idx"], dtype=np.uint32) - 1
    pbl_type = np.asarray(case["kpbltype"], dtype=np.uint8)

    return diagnose_eddy_diffusivity(
        _arr(case["u"], dt),
        _arr(case["v"], dt),
        _arr(case["t"], dt),
        _arr(case["q"], dt),
        _arr(case["papm1"], dt),
        _arr(case["geom1"], dt),
        _arr(case["cptgz"], dt),
        _arr(case["paphm1"], dt),
        _arr(case["geoh"], dt),
        _arr(case["z0mm"], dt),
        _arr(case["kmfl"], dt),
        _arr(case["khfl"], dt),
        _arr(case["kqfl"], dt),
        _arr(case["khvfl"], dt),
        k_inv=k_inv,
        k_cbase=k_cbase,
        k_ctop=k_ctop,
        pbl_type=pbl_type,
        phr_lw=_arr(case["hrlw"], dt),
        phr_sw=_arr(case["hrsw"], dt),
        pri=_arr(case["pri"], dt),
        zinv=_arr(case["zinv"], dt),
        eddy_constants=eddy_constants,
        axis=0,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_vdfexcu_integer_pa_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_cy50r1_native():
        pytest.skip("compiled fullpos._fullpos_rs CY50R1 extension not available")
    from fullpos.physics import EddyDiffusivityConstants

    case = _load_cases()["vdfexcu"]["integer_pa"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    for cfg_key, g in case["golden"].items():
        ed = EddyDiffusivityConstants(
            lrdiff_strato=bool(g["lrdiff_strato"]),
            ndiff_strato=int(g["ndiff_strato"]),
            trop_press_diff_pa=float(g["trop_press_diff_pa"]),
            rdiff_strato_upper_pa=float(g["rdiff_strato_upper_pa"]),
            plam=float(case["plam"]),
        )
        res = _run_vdfexcu_case(case, dt, eddy_constants=ed)
        np.testing.assert_array_equal(
            res["k_trop"], np.asarray(g["iklevtrop_1idx"], dtype=np.int32)
        )
        for py_key, fort_key in (
            ("km", "pkm"),
            ("kh", "pkh"),
            ("cfm", "pcfm"),
            ("cfh", "pcfh"),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(g[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
                err_msg=f"vdfexcu integer_pa {cfg_key}:{py_key}",
            )


def test_golden_cy50r1_vdfexcu_fractional_ptrop_truncation_parity() -> None:
    if not _has_cy50r1_native():
        pytest.skip("compiled fullpos._fullpos_rs CY50R1 extension not available")
    from fullpos.physics import EddyDiffusivityConstants

    case = _load_cases()["vdfexcu"]["fractional_ptrop"]
    dt = np.dtype(np.float64)

    for cfg_key, g in case["golden"].items():
        # With truncate_ptrop_pa=True, Rust reproduces untouched vdfexcu.F90:188
        # `INTEGER(KIND=JPRB)::PTROP` truncation bit-for-bit within 1e-11.
        ed_trunc = EddyDiffusivityConstants(
            lrdiff_strato=bool(g["lrdiff_strato"]),
            ndiff_strato=int(g["ndiff_strato"]),
            trop_press_diff_pa=float(g["trop_press_diff_pa"]),
            rdiff_strato_upper_pa=float(g["rdiff_strato_upper_pa"]),
            truncate_ptrop_pa=True,
        )
        res_trunc = _run_vdfexcu_case(case, dt, eddy_constants=ed_trunc)
        np.testing.assert_array_equal(
            res_trunc["k_trop"], np.asarray(g["iklevtrop_1idx"], dtype=np.int32)
        )
        for py_key, fort_key in (
            ("km", "pkm"),
            ("kh", "pkh"),
            ("cfm", "pcfm"),
            ("cfh", "pcfh"),
        ):
            np.testing.assert_allclose(
                res_trunc[py_key],
                np.asarray(g[fort_key], dtype=np.float64),
                rtol=1e-11,
                atol=1e-12,
                err_msg=f"vdfexcu fractional_ptrop truncate=True {cfg_key}:{py_key}",
            )

        # With truncate_ptrop_pa=False (default float64 PTROP), the 0.85 Pa fractional
        # difference at p_half=19388.40 Pa (strictly between floor(19388.85) and 19388.85)
        # produces a measurable difference in the transition zone.
        ed_exact = EddyDiffusivityConstants(
            lrdiff_strato=bool(g["lrdiff_strato"]),
            ndiff_strato=int(g["ndiff_strato"]),
            trop_press_diff_pa=float(g["trop_press_diff_pa"]),
            rdiff_strato_upper_pa=float(g["rdiff_strato_upper_pa"]),
            truncate_ptrop_pa=False,
        )
        res_exact = _run_vdfexcu_case(case, dt, eddy_constants=ed_exact)
        max_diff = float(
            np.max(np.abs(res_exact["km"] - np.asarray(g["pkm"], dtype=np.float64)))
        )
        assert max_diff > 1e-5, (
            f"Expected truncate_ptrop_pa=False to diverge from INTEGER::PTROP on {cfg_key}, got {max_diff}"
        )

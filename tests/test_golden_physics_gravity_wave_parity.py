"""Offline parity gates against compiled official OpenIFS CY49R1 Gravity Wave Drag Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
PHYSICS_GWD_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy49r1_physics_gravity_wave_v1.json"
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_gwd_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "GravityWaveConstants")
        and hasattr(rs, "GwdLevels")
        and hasattr(rs, "physics_compute_gwd_levels_from_pressure")
        and hasattr(rs, "physics_diagnose_sso_setup")
        and hasattr(rs, "physics_diagnose_sso_profile")
        and hasattr(rs, "physics_diagnose_sso_drag")
        and hasattr(rs, "physics_diagnose_spectral_gwd")
        and hasattr(rs, "physics_diagnose_spectral_gwd_simplified")
    )


def _import_gwd_api() -> tuple[Any, ...]:
    from fullpos.physics import (
        GravityWaveConstants,
        GwdLevels,
        compute_gwd_levels_from_pressure,
        diagnose_spectral_gwd,
        diagnose_spectral_gwd_simplified,
        diagnose_sso_drag,
        diagnose_sso_profile,
        diagnose_sso_setup,
    )

    return (
        GravityWaveConstants,
        GwdLevels,
        compute_gwd_levels_from_pressure,
        diagnose_sso_setup,
        diagnose_sso_profile,
        diagnose_sso_drag,
        diagnose_spectral_gwd,
        diagnose_spectral_gwd_simplified,
    )


def test_openifs_cy49r1_physics_gravity_wave_golden_fixture_valid() -> None:
    assert PHYSICS_GWD_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {PHYSICS_GWD_FIXTURE_PATH}"
    )
    assert PHYSICS_GWD_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(PHYSICS_GWD_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert (
        prov["generated_by"]
        == "tools/golden_drivers/gen_openifs_cy49r1_gravity_wave.py"
    )
    assert (
        prov["routine_or_api"]
        == "SUGWD,GWSETUP,GWPROFIL,GWDRAG,SUGWWMS,GWDRAG_WMS,GWDRAG_WMSS"
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(PHYSICS_GWD_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def _u32_0idx(values_1b: Any) -> np.ndarray:
    return np.ascontiguousarray(
        np.asarray(values_1b, dtype=np.int64) - 1, dtype=np.uint32
    )


def test_golden_gravity_wave_constants_and_levels_parity() -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    GravityWaveConstants, _, compute_gwd_levels_from_pressure, *_ = _import_gwd_api()

    c_gold = _load_cases()["constants"]
    sugwd = c_gold["sugwd_defaults"]
    sugwwms = c_gold["sugwwms_defaults"]
    gc = GravityWaveConstants()

    for field in (
        "gfrcrit",
        "grcrit",
        "gkdrag",
        "gkwake",
        "gssec",
        "gtsec",
        "gvsec",
        "gtenlim",
        "grfplm",
    ):
        assert np.isclose(getattr(gc, field), float(sugwd[field]), rtol=1e-12, atol=0.0)
    assert gc.ndiff_strato == int(sugwd["ndiff_strato"])
    assert gc.lrdiff_strato is bool(sugwd["lrdiff_strato"])
    assert gc.ldiag_strato is bool(sugwd["ldiag_strato"])

    assert gc.nlaunchlev == int(sugwwms["nlaunchlev"])
    assert np.isclose(gc.gfluxlaun, float(sugwwms["gfluxlaun"]), rtol=1e-12, atol=0.0)
    assert np.isclose(
        gc.gfluxlaun2,
        float(
            sugwwms["gfluxlaun2" if "gfluxlaun2" in sugwwms else "gfluxlaunl"][1]
            if "gfluxlaunl" in sugwwms
            else 0.0
        ),
        rtol=1e-12,
        atol=0.0,
    )
    assert np.isclose(gc.gmstar_l1, float(sugwwms["gmstar_l"][0]), rtol=1e-12, atol=0.0)
    assert np.isclose(gc.gcstar, float(sugwwms["gcstar"]), rtol=1e-12, atol=0.0)
    assert gc.nslope == int(sugwwms["nslope"])
    assert np.isclose(gc.gptwo, float(sugwwms["gptwo"]), rtol=1e-12, atol=0.0)
    assert gc.lozpr is bool(sugwwms["lozpr"])
    assert gc.ngauss == int(sugwwms["ngauss"])
    assert np.isclose(gc.ggaussa, float(sugwwms["ggaussa"]), rtol=1e-12, atol=0.0)
    assert np.isclose(gc.ggaussb1, float(sugwwms["ggaussb"][0]), rtol=1e-12, atol=0.0)
    assert np.isclose(gc.gcoeff, float(sugwwms["gcoeff"]), rtol=1e-12, atol=0.0)
    assert gc.lgacalc is bool(sugwwms["lgacalc"])
    assert gc.lgsatl is bool(sugwwms["lgsatl"])
    assert gc.lgindl is bool(sugwwms["lgindl"])
    assert np.isclose(gc.gtphygwwms, float(sugwwms["gtphygwwms"]), rtol=1e-12, atol=0.0)

    for lev_key in ("levels_22", "levels_20"):
        lg = c_gold[lev_key]
        lvl = compute_gwd_levels_from_pressure(
            np.asarray(lg["p_ref"], dtype=np.float64),
            pvah=np.asarray(lg["pvah"], dtype=np.float64),
            pvbh=np.asarray(lg["pvbh"], dtype=np.float64),
        )
        assert lvl.nktopg == int(lg["nktopg_1b"]) - 1
        assert lvl.ngwdtop == int(lg["ngwdtop_1b"]) - 1
        assert lvl.ngwdlim == int(lg["ngwdlim_1b"]) - 1
        assert lvl.nlaunch == int(lg["nlaunch_1b"]) - 1
        assert list(lvl.nlaunchl) == [int(v) - 1 for v in lg["nlaunchl_1b"]]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gwsetup_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    _, GwdLevels, _, diagnose_sso_setup, *_ = _import_gwd_api()

    case = _load_cases()["sso"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-4 if is_f32 else 1e-12

    levels = GwdLevels(
        nktopg=int(case["nktopg_1b"]) - 1,
        ngwdtop=int(case["ngwdtop_1b"]) - 1,
        ngwdlim=int(case["ngwdlim_1b"]) - 1,
    )
    res = diagnose_sso_setup(
        _arr(case["pt"], dt),
        _arr(case["pu"], dt),
        _arr(case["pv"], dt),
        _arr(case["pap"], dt),
        _arr(case["paph"], dt),
        _arr(case["pgeo"], dt),
        _arr(case["phstd"], dt),
        _arr(case["pgamma"], dt),
        _arr(case["ptheta"], dt),
        _arr(case["psig"], dt),
        levels=levels,
        axis=0,
    )

    gold = case["gwsetup_golden"]
    for py_key, fort_key in (
        ("kkcrith", "kkcrith_1b"),
        ("kcrit", "kcrit_1b"),
        ("kkenvh", "kkenvh_1b"),
        ("kknu", "kknu_1b"),
        ("kknu2", "kknu2_1b"),
    ):
        np.testing.assert_array_equal(res[py_key], _u32_0idx(gold[fort_key]))

    for py_key, fort_key in (
        ("rho", "prho"),
        ("ri", "pri"),
        ("stab", "pstab"),
        ("vph", "pvph"),
        ("psi", "ppsi"),
        ("zdep", "pzdep"),
        ("ulow", "pulow"),
        ("vlow", "pvlow"),
        ("nu", "pnu"),
        ("d1", "pd1"),
        ("d2", "pd2"),
        ("dmod", "pdmod"),
        ("gamma_eff", "pgamma_out"),
    ):
        assert res[py_key].dtype == dt
        np.testing.assert_allclose(
            res[py_key],
            np.asarray(gold[fort_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
    assert res["tau"].dtype == dt
    assert res["tau"].shape == _arr(case["paph"], dt).shape
    np.testing.assert_array_equal(res["tau"], np.zeros_like(res["tau"]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gwprofil_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    GravityWaveConstants, _, _, _, diagnose_sso_profile, *_ = _import_gwd_api()

    case = _load_cases()["sso"]
    gold_setup = case["gwsetup_golden"]
    gold_prof = case["gwprofil_golden"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    for lphylin, rlpdrag, gold_key in (
        (False, 0.15, "lphylin_false"),
        (True, 0.12, "lphylin_true_rlpdrag_012"),
    ):
        gc = GravityWaveConstants(lphylin=lphylin, rlpdrag=rlpdrag)
        res = diagnose_sso_profile(
            _arr(case["paph"], dt),
            _arr(gold_setup["prho"], dt),
            _arr(gold_setup["pstab"], dt),
            _arr(gold_setup["pvph"], dt),
            _arr(gold_setup["pri"], dt),
            _arr(gold_prof["ptau_in"], dt),
            _arr(gold_setup["pdmod"], dt),
            _arr(case["psig"], dt),
            _arr(case["phstd"], dt),
            _u32_0idx(gold_setup["kkcrith_1b"]),
            _u32_0idx(gold_setup["kcrit_1b"]),
            _u32_0idx(gold_setup["kkenvh_1b"]),
            _u32_0idx(gold_setup["kknu_1b"]),
            _u32_0idx(gold_setup["kknu2_1b"]),
            gwd_constants=gc,
            axis=0,
        )
        assert res["tau"].dtype == dt
        np.testing.assert_allclose(
            res["tau"],
            np.asarray(gold_prof[gold_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gwdrag_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    GravityWaveConstants, GwdLevels, *_, diagnose_sso_drag, _, _ = _import_gwd_api()

    case = _load_cases()["sso"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-6 if is_f32 else 1e-12

    levels = GwdLevels(
        nktopg=int(case["nktopg_1b"]) - 1,
        ngwdtop=int(case["ngwdtop_1b"]) - 1,
        ngwdlim=int(case["ngwdlim_1b"]) - 1,
    )
    p_h = _arr(case["paph"], dt)
    p = _arr(case["pap"], dt)
    geom = _arr(case["pgeo"], dt)
    t = _arr(case["pt"], dt)
    u = _arr(case["pu"], dt)
    v = _arr(case["pv"], dt)
    phstd = _arr(case["phstd"], dt)
    pgamma = _arr(case["pgamma"], dt)
    ptheta = _arr(case["ptheta"], dt)
    psig = _arr(case["psig"], dt)

    for label, lphylin, rlpdrag in (
        ("lphylin_false", False, 0.15),
        ("lphylin_true_rlpdrag_0", True, 0.0),
        ("lphylin_true_rlpdrag_015", True, 0.15),
    ):
        gc = GravityWaveConstants(lphylin=lphylin, rlpdrag=rlpdrag)
        res = diagnose_sso_drag(
            p_h,
            p,
            geom,
            t,
            u,
            v,
            phstd,
            pgamma,
            ptheta,
            psig,
            levels=levels,
            gwd_constants=gc,
            axis=0,
        )
        gold = case["gwdrag_golden"][label]
        for py_key, fort_key in (
            ("soteu", "psoteu"),
            ("sotev", "psotev"),
            ("sobeta", "psobeta"),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(gold[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )
        assert res["tau"].dtype == dt
        if label in ("lphylin_false", "lphylin_true_rlpdrag_015"):
            np.testing.assert_allclose(
                res["tau"],
                np.asarray(case["gwprofil_golden"]["lphylin_false"], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                res["tau"][-1],
                np.asarray(case["gwsetup_golden"]["ptau_sfc"], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )
        else:
            np.testing.assert_array_equal(res["tau"], np.zeros_like(res["tau"]))

    res_nl = diagnose_sso_drag(
        p_h,
        p,
        geom,
        t,
        u,
        v,
        phstd,
        pgamma,
        ptheta,
        psig,
        levels=levels,
        axis=0,
    )
    np.testing.assert_array_equal(
        res_nl["ldgwd"],
        np.asarray(case["phstd"], dtype=np.float64) > 50.0,
    )
    np.testing.assert_array_equal(
        res_nl["kkenvh"],
        _u32_0idx(case["gwsetup_golden"]["kkenvh_1b"]),
    )
    np.testing.assert_array_equal(
        res_nl["kkcrith"],
        _u32_0idx(case["gwsetup_golden"]["kkcrith_1b"]),
    )
    np.testing.assert_array_equal(
        res_nl["kcrit"],
        _u32_0idx(case["gwsetup_golden"]["kcrit_1b"]),
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gwdrag_wms_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    GravityWaveConstants, GwdLevels, *_, diagnose_spectral_gwd, _ = _import_gwd_api()

    case = _load_cases()["spectral"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-3 if is_f32 else 1e-11
    atol_ten = 1e-5 if is_f32 else 1e-12
    atol_flux = 1e-6 if is_f32 else 1e-12

    nlaunch_0b = int(case["nlaunch_1b"]) - 1
    levels = GwdLevels(
        nlaunch=nlaunch_0b, nlaunchl=[nlaunch_0b, nlaunch_0b, nlaunch_0b]
    )
    klaunch_0b = int(case["klaunch"]) - 1
    ptstep = float(case["ptstep"])

    t = _arr(case["pt"], dt)
    u = _arr(case["pu"], dt)
    v = _arr(case["pv"], dt)
    p = _arr(case["pap"], dt)
    p_h = _arr(case["paph"], dt)
    geom = _arr(case["pgeo"], dt)
    lat = _arr(case["pgelat"], dt)
    gaw = _arr(case["pgaw"], dt)
    precip = _arr(case["pprecip"], dt)
    stpreh = _arr(case["stpreh"], dt)
    stphi = _arr(case["stphi"], dt)
    sttem = _arr(case["sttem"], dt)

    for variant_name, gold in case["gwdrag_wms_golden"].items():
        cfg = gold["config"]
        gc = GravityWaveConstants(
            ngauss=int(cfg["ngauss"]),
            lozpr=bool(cfg["lozpr"]),
            nslope=int(cfg["nslope"]),
            gptwo=float(cfg["gptwo"]),
            lgsatl=bool(cfg["lgsatl"]),
            lgindl=bool(cfg["lgindl"]),
            lgacalc=bool(cfg["lgacalc"]),
        )
        res = diagnose_spectral_gwd(
            t,
            u,
            v,
            p,
            p_h,
            geom,
            lat,
            gaw,
            precip=precip,
            stpreh=stpreh if cfg["lgindl"] else None,
            stphi=stphi if cfg["lgindl"] else None,
            sttem=sttem if cfg["lgindl"] else None,
            levels=levels,
            klaunch=klaunch_0b,
            ptstep=ptstep,
            gwd_constants=gc,
            axis=0,
        )
        for py_key, fort_key, atol in (
            ("tenu", "ptenu", atol_ten),
            ("tenv", "ptenv", atol_ten),
            ("flux_u", "pfluxu", atol_flux),
            ("flux_v", "pfluxv", atol_flux),
        ):
            assert res[py_key].dtype == dt, f"{variant_name}:{py_key} dtype mismatch"
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(gold[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
                err_msg=f"Mismatch in gwdrag_wms {variant_name}:{py_key}",
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gwdrag_wmss_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    GravityWaveConstants, GwdLevels, *_, diagnose_spectral_gwd_simplified = (
        _import_gwd_api()
    )

    case = _load_cases()["spectral"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-3 if is_f32 else 1e-11
    atol_ten = 1e-5 if is_f32 else 1e-12
    atol_flux = 1e-6 if is_f32 else 1e-12

    nlaunch_0b = int(case["nlaunch_1b"]) - 1
    levels = GwdLevels(
        nlaunch=nlaunch_0b, nlaunchl=[nlaunch_0b, nlaunch_0b, nlaunch_0b]
    )
    ptstep = float(case["ptstep"])

    t = _arr(case["pt"], dt)
    u = _arr(case["pu"], dt)
    v = _arr(case["pv"], dt)
    p = _arr(case["pap"], dt)
    p_h = _arr(case["paph"], dt)
    geom = _arr(case["pgeo"], dt)
    lat = _arr(case["pgelat"], dt)
    gaw = _arr(case["pgaw"], dt)

    for variant_name, gold in case["gwdrag_wmss_golden"].items():
        gc = GravityWaveConstants(lozpr=bool(gold["lozpr"]))
        res = diagnose_spectral_gwd_simplified(
            t,
            u,
            v,
            p,
            p_h,
            geom,
            lat,
            gaw,
            levels=levels,
            ptstep=ptstep,
            gwd_constants=gc,
            axis=0,
        )
        for py_key, fort_key, atol in (
            ("tenu", "ptenu", atol_ten),
            ("tenv", "ptenv", atol_ten),
            ("flux_u", "pfluxu", atol_flux),
            ("flux_v", "pfluxv", atol_flux),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(gold[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
                err_msg=f"Mismatch in gwdrag_wmss {variant_name}:{py_key}",
            )


def test_golden_physics_gravity_wave_xarray_chunked_parity() -> None:
    if not _has_gwd_native():
        pytest.skip("compiled fullpos._fullpos_rs GWD extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    (
        _,
        GwdLevels,
        *_,
        diagnose_sso_drag,
        diagnose_spectral_gwd,
        diagnose_spectral_gwd_simplified,
    ) = _import_gwd_api()

    cases = _load_cases()
    sso = cases["sso"]
    sso_levels = GwdLevels(
        nktopg=int(sso["nktopg_1b"]) - 1,
        ngwdtop=int(sso["ngwdtop_1b"]) - 1,
        ngwdlim=int(sso["ngwdlim_1b"]) - 1,
    )
    dims_full = ("level", "column")
    dims_half = ("half_level", "column")
    dims_sfc = ("column",)
    col_chunks = {"column": 2}

    sso_res = diagnose_sso_drag(
        xr.DataArray(np.asarray(sso["paph"], dtype=np.float64), dims=dims_half).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["pap"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["pgeo"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["pt"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["pu"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["pv"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["phstd"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["pgamma"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["ptheta"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(sso["psig"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        levels=sso_levels,
        vertical_dim="level",
        half_level_dim="half_level",
        chunks=col_chunks,
    )
    assert hasattr(sso_res["soteu"].data, "__dask_graph__")
    sso_gold = sso["gwdrag_golden"]["lphylin_false"]
    for py_key, fort_key in (
        ("soteu", "psoteu"),
        ("sotev", "psotev"),
        ("sobeta", "psobeta"),
    ):
        np.testing.assert_allclose(
            sso_res[py_key].compute().values,
            np.asarray(sso_gold[fort_key], dtype=np.float64),
            rtol=1e-11,
            atol=1e-12,
        )

    spec = cases["spectral"]
    nlaunch_0b = int(spec["nlaunch_1b"]) - 1
    spec_levels = GwdLevels(
        nlaunch=nlaunch_0b, nlaunchl=[nlaunch_0b, nlaunch_0b, nlaunch_0b]
    )
    klaunch_0b = int(spec["klaunch"]) - 1
    ptstep = float(spec["ptstep"])

    t_da = xr.DataArray(np.asarray(spec["pt"], dtype=np.float64), dims=dims_full).chunk(
        col_chunks
    )
    u_da = xr.DataArray(np.asarray(spec["pu"], dtype=np.float64), dims=dims_full).chunk(
        col_chunks
    )
    v_da = xr.DataArray(np.asarray(spec["pv"], dtype=np.float64), dims=dims_full).chunk(
        col_chunks
    )
    p_da = xr.DataArray(
        np.asarray(spec["pap"], dtype=np.float64), dims=dims_full
    ).chunk(col_chunks)
    ph_da = xr.DataArray(
        np.asarray(spec["paph"], dtype=np.float64), dims=dims_half
    ).chunk(col_chunks)
    g_da = xr.DataArray(
        np.asarray(spec["pgeo"], dtype=np.float64), dims=dims_full
    ).chunk(col_chunks)
    lat_da = xr.DataArray(
        np.asarray(spec["pgelat"], dtype=np.float64), dims=dims_sfc
    ).chunk(col_chunks)
    gaw_da = xr.DataArray(
        np.asarray(spec["pgaw"], dtype=np.float64), dims=dims_sfc
    ).chunk(col_chunks)
    prec_da = xr.DataArray(
        np.asarray(spec["pprecip"], dtype=np.float64), dims=dims_sfc
    ).chunk(col_chunks)

    wms_res = diagnose_spectral_gwd(
        t_da,
        u_da,
        v_da,
        p_da,
        ph_da,
        g_da,
        lat_da,
        gaw_da,
        precip=prec_da,
        levels=spec_levels,
        klaunch=klaunch_0b,
        ptstep=ptstep,
        vertical_dim="level",
        half_level_dim="half_level",
        chunks=col_chunks,
    )
    assert hasattr(wms_res["tenu"].data, "__dask_graph__")
    wms_gold = spec["gwdrag_wms_golden"]["default_ngauss2_lozpr_true"]
    for py_key, fort_key in (
        ("tenu", "ptenu"),
        ("tenv", "ptenv"),
        ("flux_u", "pfluxu"),
        ("flux_v", "pfluxv"),
    ):
        np.testing.assert_allclose(
            wms_res[py_key].compute().values,
            np.asarray(wms_gold[fort_key], dtype=np.float64),
            rtol=1e-11,
            atol=1e-12,
        )

    wmss_res = diagnose_spectral_gwd_simplified(
        t_da,
        u_da,
        v_da,
        p_da,
        ph_da,
        g_da,
        lat_da,
        gaw_da,
        levels=spec_levels,
        ptstep=ptstep,
        vertical_dim="level",
        half_level_dim="half_level",
        chunks=col_chunks,
    )
    assert hasattr(wmss_res["tenu"].data, "__dask_graph__")
    wmss_gold = spec["gwdrag_wmss_golden"]["lozpr_true"]
    for py_key, fort_key in (
        ("tenu", "ptenu"),
        ("tenv", "ptenv"),
        ("flux_u", "pfluxu"),
        ("flux_v", "pfluxv"),
    ):
        np.testing.assert_allclose(
            wmss_res[py_key].compute().values,
            np.asarray(wmss_gold[fort_key], dtype=np.float64),
            rtol=1e-11,
            atol=1e-12,
        )

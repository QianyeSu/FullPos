"""Offline parity gates against compiled official OpenIFS CY49R1 thermo & surface-layer Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest

from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
PHYSICS_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy49r1_physics_thermo_surface_v1.json"
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def test_openifs_cy49r1_physics_golden_fixture_valid() -> None:
    assert PHYSICS_FIXTURE_PATH.is_file(), f"Missing Golden fixture: {PHYSICS_FIXTURE_PATH}"
    assert PHYSICS_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(PHYSICS_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy49r1_physics.py"
    assert prov["routine_or_api"] == "SATUR,CUADJTQ,VEXCS,VUPDZ0,SPPCFL,VOSKIN"


@functools.lru_cache(maxsize=None)
def _load_physics_cases() -> dict[str, Any]:
    return load_golden_fixture(PHYSICS_FIXTURE_PATH)["cases"]


def _arr(values: list[float], dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_satur_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["satur"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol = 1e-6 if is_f32 else 1e-12

    p = _arr(case["pressure_pa"], dt)
    t = _arr(case["temperature_k"], dt)
    for flag_name in ("convection", "cloud"):
        for linear_mixed, lin_label in ((False, "nonlinear"), (True, "linear")):
            got = fp_phys.diagnose_satur(p, t, flag=flag_name, linear_mixed=linear_mixed)
            exp = np.asarray(case["golden"][f"{flag_name}_{lin_label}"], dtype=np.float64)
            np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cuadjtq_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["cuadjtq"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol_t = 2e-2 if is_f32 else 1e-11
    atol_q = 1e-6 if is_f32 else 1e-12

    p = _arr(case["pressure_pa"], dt)
    t = _arr(case["temperature_k"], dt)
    q = _arr(case["specific_humidity"], dt)

    mode_map = (
        (0, "env_init"),
        (1, "updraft"),
        (2, "downdraft"),
        (3, "convective"),
        (4, "moist_masked"),
        (5, "moist"),
    )
    for kcall, mode_name in mode_map:
        t_adj, q_adj = fp_phys.diagnose_cuadjtq(p, t, q, mode=mode_name, linear_mixed=False)
        exp = case["golden_nonlinear"][f"kcall_{kcall}"]
        np.testing.assert_allclose(t_adj, np.asarray(exp["t"], dtype=np.float64), rtol=rtol, atol=atol_t)
        np.testing.assert_allclose(q_adj, np.asarray(exp["q"], dtype=np.float64), rtol=rtol, atol=atol_q)

    t_adj6, q_adj6 = fp_phys.diagnose_cuadjtq(p, t, q, mode="updraft_water", linear_mixed=False)
    exp6 = case["golden_nonlinear"]["kcall_6_water_false"]
    np.testing.assert_allclose(t_adj6, np.asarray(exp6["t"], dtype=np.float64), rtol=rtol, atol=atol_t)
    np.testing.assert_allclose(q_adj6, np.asarray(exp6["q"], dtype=np.float64), rtol=rtol, atol=atol_q)

    for kcall, mode_name in ((0, "env_init"), (1, "updraft"), (2, "downdraft"), (4, "moist_masked")):
        t_lin, q_lin = fp_phys.diagnose_cuadjtq(p, t, q, mode=mode_name, linear_mixed=True)
        exp_lin = case["golden_linear"][f"kcall_{kcall}"]
        np.testing.assert_allclose(t_lin, np.asarray(exp_lin["t"], dtype=np.float64), rtol=rtol, atol=atol_t)
        np.testing.assert_allclose(q_lin, np.asarray(exp_lin["q"], dtype=np.float64), rtol=rtol, atol=atol_q)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vexcs_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["vexcs"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    t = _arr(case["t"], dt)
    q = _arr(case["q"], dt)
    ps = _arr(case["ps"], dt)
    geomlev = _arr(case["geomlev"], dt)
    cptgzlev = _arr(case["cptgzlev"], dt)
    cpts = _arr(case["cpts"], dt)
    qsam = _arr(case["qsam"], dt)
    z0m = _arr(case["z0m"], dt)
    z0h = _arr(case["z0h"], dt)
    z0q = _arr(case["z0q"], dt)
    buom = _arr(case["buom"], dt)
    ucurr = _arr(case["ucurr"], dt)
    vcurr = _arr(case["vcurr"], dt)
    init_zdl = _arr(case["init_zdl"], dt)

    for zdl_arg, gold_key in ((None, "ldinit_true"), (init_zdl, "ldinit_false")):
        res = fp_phys.diagnose_monin_obukhov_from_profile(
            u,
            v,
            t,
            q,
            ps,
            geomlev,
            cptgzlev,
            cpts,
            qsam,
            z0m,
            z0h,
            z0q,
            buom,
            u_curr=ucurr,
            v_curr=vcurr,
            init_zdl=zdl_arg,
            kitt=int(case["kitt"]),
            pbl_height_m=float(case["pbl_height_m"]),
        )
        exp = case["golden"][gold_key]
        for py_key, fort_key in (
            ("zeta", "pzdl"),
            ("cfm", "pcfm"),
            ("cfh", "pcfh"),
            ("cfq", "pcfq"),
            ("kh", "pkh"),
            ("kc", "pkc"),
        ):
            np.testing.assert_allclose(
                res[py_key], np.asarray(exp[fort_key], dtype=np.float64), rtol=rtol, atol=atol
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vupdz0_and_sea_roughness_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["vupdz0_sea"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-6 if is_f32 else 1e-12

    # First 5 points share standard Charnock=0.018; point 5 tests Charnock=0.025 / Charnock_hq=0.032.
    diff_gold = case["golden"]["diffusive"]
    sea_gold = case["golden"]["sea_state"]
    for idx_slice, char_val, char_hq in (
        (slice(0, 5), 0.018, 0.018),
        (slice(5, 6), 0.025, 0.032),
    ):
        res = fp_phys.diagnose_monin_obukhov_from_fluxes(
            _arr(case["sshf"][idx_slice], dt),
            _arr(case["slhf"][idx_slice], dt),
            _arr(case["ewss"][idx_slice], dt),
            _arr(case["nsss"][idx_slice], dt),
            _arr(case["t"][idx_slice], dt),
            _arr(case["q"][idx_slice], dt),
            _arr(case["ps"][idx_slice], dt),
            _arr(case["z_m"][idx_slice], dt),
            charnock=char_val,
        )
        np.testing.assert_allclose(
            res["buoyancy_flux"],
            np.asarray(diff_gold["pbuomti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            res["w_star"],
            np.cbrt(np.maximum(np.asarray(diff_gold["pbuomti"][idx_slice], dtype=np.float64), 0.0) * 1000.0),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            res["zeta"],
            np.asarray(diff_gold["pzdlti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            res["z0m"],
            np.asarray(diff_gold["pz0mti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            res["z0h"],
            np.asarray(diff_gold["pz0hti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            res["z0q"],
            np.asarray(diff_gold["pz0qti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )

        u_star = np.ascontiguousarray(res["u_star"], dtype=dt)
        z0m_s, z0h_s, z0q_s = fp_phys.diagnose_sea_roughness(
            u_star, charnock=char_val, sea_state_heat=True, charnock_hq=char_hq
        )
        np.testing.assert_allclose(
            z0m_s, np.asarray(sea_gold["pz0mti"][idx_slice], dtype=np.float64), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            z0h_s, np.asarray(sea_gold["pz0hti"][idx_slice], dtype=np.float64), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            z0q_s, np.asarray(sea_gold["pz0qti"][idx_slice], dtype=np.float64), rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_sppcfl_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["sppcfl"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-3 if is_f32 else 1e-12

    res = fp_phys.diagnose_screen_level(
        _arr(case["u"], dt),
        _arr(case["v"], dt),
        _arr(case["q"], dt),
        _arr(case["geomlev"], dt),
        _arr(case["cpts"], dt),
        _arr(case["cptgzlev"], dt),
        _arr(case["ps"], dt),
        _arr(case["z0m"], dt),
        _arr(case["zdl_wind"], dt),
        _arr(case["z0ms"], dt),
        _arr(case["z0h"], dt),
        _arr(case["z0q"], dt),
        _arr(case["zdl"], dt),
        _arr(case["qsa"], dt),
        pblend=_arr(case["pblend"], dt),
        fblend=_arr(case["fblend"], dt),
        u_curr=_arr(case["ucurr"], dt),
        v_curr=_arr(case["vcurr"], dt),
        compute_wind=True,
    )
    exp = case["golden"]
    for py_key, fort_key in (
        ("u10", "pu10"),
        ("v10", "pv10"),
        ("u10n", "p10nu"),
        ("v10n", "p10nv"),
        ("u_star", "pust"),
        ("t2m", "pt2"),
        ("d2m", "pd2"),
        ("q2m", "pq2"),
    ):
        np.testing.assert_allclose(
            res[py_key], np.asarray(exp[fort_key], dtype=np.float64), rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_voskin_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["voskin"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 2e-2 if is_f32 else 1e-12

    for warm_layer, cool_skin, langmuir, label in (
        (True, True, False, "warm_and_cool_no_langmuir"),
        (True, True, True, "warm_and_cool_langmuir"),
        (False, True, False, "cool_skin_only"),
    ):
        res = fp_phys.diagnose_ocean_skin_temperature(
            _arr(case["ssr"], dt),
            _arr(case["slr"], dt),
            _arr(case["sshf"], dt),
            _arr(case["slhf"], dt),
            _arr(case["ewss"], dt),
            _arr(case["nsss"], dt),
            _arr(case["u"], dt),
            _arr(case["v"], dt),
            _arr(case["t_skin_prev"], dt),
            _arr(case["sst"], dt),
            u_stokes=_arr(case["u_stokes"], dt),
            v_stokes=_arr(case["v_stokes"], dt),
            dt_seconds=float(case["dt_seconds"]),
            cool_skin=cool_skin,
            warm_layer=warm_layer,
            langmuir=langmuir,
        )
        np.testing.assert_allclose(
            res["t_skin"],
            np.asarray(case["golden"][label], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )


def test_golden_physics_xarray_chunked_parity() -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["satur"]
    p_da = xr.DataArray(
        np.asarray(case["pressure_pa"], dtype=np.float64).reshape(3, 4),
        dims=("y", "x"),
        attrs={"units": "Pa"},
    )
    t_da = xr.DataArray(
        np.asarray(case["temperature_k"], dtype=np.float64).reshape(3, 4),
        dims=("y", "x"),
        attrs={"units": "K"},
    )
    got_mono = fp_phys.diagnose_satur(p_da, t_da, flag="cloud", linear_mixed=False)
    got_chunked = fp_phys.diagnose_satur(
        p_da.chunk({"y": 1}), t_da.chunk({"y": 1}), flag="cloud", linear_mixed=False, chunks={"y": 1}
    )
    exp = np.asarray(case["golden"]["cloud_nonlinear"], dtype=np.float64).reshape(3, 4)
    np.testing.assert_allclose(got_mono.values, exp, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_chunked.values, exp, rtol=1e-11, atol=1e-12)

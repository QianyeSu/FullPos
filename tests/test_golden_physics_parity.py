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
    assert PHYSICS_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {PHYSICS_FIXTURE_PATH}"
    )
    assert PHYSICS_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(PHYSICS_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy49r1_physics.py"
    assert prov["routine_or_api"] == "SATUR,CUADJTQ,VEXCS,VUPDZ0,SPPCFL,VOSKIN"


@functools.cache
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
            got = fp_phys.diagnose_satur(
                p, t, flag=flag_name, linear_mixed=linear_mixed
            )
            exp = np.asarray(
                case["golden"][f"{flag_name}_{lin_label}"], dtype=np.float64
            )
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
        t_adj, q_adj = fp_phys.diagnose_cuadjtq(
            p, t, q, mode=mode_name, linear_mixed=False
        )
        exp = case["golden_nonlinear"][f"kcall_{kcall}"]
        np.testing.assert_allclose(
            t_adj, np.asarray(exp["t"], dtype=np.float64), rtol=rtol, atol=atol_t
        )
        np.testing.assert_allclose(
            q_adj, np.asarray(exp["q"], dtype=np.float64), rtol=rtol, atol=atol_q
        )

    t_adj6, q_adj6 = fp_phys.diagnose_cuadjtq(
        p, t, q, mode="updraft_water", linear_mixed=False
    )
    exp6 = case["golden_nonlinear"]["kcall_6_water_false"]
    np.testing.assert_allclose(
        t_adj6, np.asarray(exp6["t"], dtype=np.float64), rtol=rtol, atol=atol_t
    )
    np.testing.assert_allclose(
        q_adj6, np.asarray(exp6["q"], dtype=np.float64), rtol=rtol, atol=atol_q
    )

    for kcall, mode_name in (
        (0, "env_init"),
        (1, "updraft"),
        (2, "downdraft"),
        (4, "moist_masked"),
    ):
        t_lin, q_lin = fp_phys.diagnose_cuadjtq(
            p, t, q, mode=mode_name, linear_mixed=True
        )
        exp_lin = case["golden_linear"][f"kcall_{kcall}"]
        np.testing.assert_allclose(
            t_lin, np.asarray(exp_lin["t"], dtype=np.float64), rtol=rtol, atol=atol_t
        )
        np.testing.assert_allclose(
            q_lin, np.asarray(exp_lin["q"], dtype=np.float64), rtol=rtol, atol=atol_q
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vexcs_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import ThermodynamicConstants
    from fullpos import physics as fp_phys

    tc = ThermodynamicConstants()
    sc = fp_phys.SurfaceLayerConstants()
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
                res[py_key],
                np.asarray(exp[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )

        u_64 = u.astype(np.float64)
        v_64 = v.astype(np.float64)
        t_64 = t.astype(np.float64)
        q_64 = q.astype(np.float64)
        ps_64 = ps.astype(np.float64)
        geom_64 = geomlev.astype(np.float64)
        z0m_64 = z0m.astype(np.float64)
        z0q_64 = z0q.astype(np.float64)
        buom_64 = buom.astype(np.float64)
        uc_64 = ucurr.astype(np.float64)
        vc_64 = vcurr.astype(np.float64)
        pbl_h = float(case["pbl_height_m"])

        w_star_exp = np.where(
            (buom_64 > 0.0) & (pbl_h > 0.0), np.cbrt(buom_64 * pbl_h), 0.0
        )
        zdu2 = np.maximum(
            sc.repdu2, (u_64 - uc_64) ** 2 + (v_64 - vc_64) ** 2 + w_star_exp**2
        )
        zuabs = np.sqrt(zdu2)
        rho_64 = ps_64 / (t_64 * tc.rd * (1.0 + tc.retv * q_64))
        cd_exp = np.asarray(exp["pcfm"], dtype=np.float64) / (zuabs * rho_64)
        ch_exp = np.asarray(exp["pcfh"], dtype=np.float64) / (zuabs * rho_64)
        cq_exp = np.asarray(exp["pcfq"], dtype=np.float64) / (zuabs * rho_64)
        u_star_exp = np.sqrt(cd_exp) * zuabs

        zeta_gold = np.asarray(exp["pzdl"], dtype=np.float64)
        znlev_orig = geom_64 / tc.g + z0m_64
        obukhov_exp = np.where(
            zeta_gold == 0.0,
            np.inf,
            znlev_orig / np.where(zeta_gold == 0.0, 1.0, zeta_gold),
        )

        zl = znlev_orig / np.where(zeta_gold == 0.0, 1.0, zeta_gold)
        zeta_eff = np.where(
            zeta_gold > sc.rchbhdl,
            (sc.rchbhdl * zl + np.maximum(z0m_64, z0q_64)) / zl,
            zeta_gold,
        )
        z_neg = np.minimum(zeta_eff, 0.0)
        sq = np.sqrt(1.0 - sc.rcdhalf * z_neg)
        x_u = np.sqrt(sq)
        psi_m_unst = (
            np.log(((1.0 + x_u) ** 2) * (1.0 + sq) * 0.125)
            - 2.0 * np.arctan(x_u)
            + 0.5 * np.pi
        )
        psi_h_unst = 2.0 * np.log(0.5 * (1.0 + sq))

        z_pos = np.maximum(zeta_eff, 0.0)
        rchbcd = sc.rchbc / sc.rchbd
        rchbbcd = sc.rchbb * rchbcd
        rchb23a = (2.0 / 3.0) * sc.rchba
        exp_term = sc.rchbb * (z_pos - rchbcd) * np.exp(-sc.rchbd * z_pos)
        psi_m_stab = -exp_term - sc.rchba * z_pos - rchbbcd
        psi_h_stab = -exp_term - (1.0 + rchb23a * z_pos) ** 1.5 - rchbbcd + 1.0
        psi_m_exp = np.where(zeta_eff > 0.0, psi_m_stab, psi_m_unst)
        psi_h_exp = np.where(zeta_eff > 0.0, psi_h_stab, psi_h_unst)

        np.testing.assert_allclose(res["w_star"], w_star_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res["u_star"], u_star_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res["cd"], cd_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res["ch"], ch_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res["cq"], cq_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            res["obukhov_length"], obukhov_exp, rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(res["psi_m"], psi_m_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res["psi_h"], psi_h_exp, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vupdz0_and_sea_roughness_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import ThermodynamicConstants
    from fullpos import physics as fp_phys

    tc = ThermodynamicConstants()
    sc = fp_phys.SurfaceLayerConstants()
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
            np.cbrt(
                np.maximum(
                    np.asarray(diff_gold["pbuomti"][idx_slice], dtype=np.float64), 0.0
                )
                * 1000.0
            ),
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
        t_sl = _arr(case["t"][idx_slice], dt).astype(np.float64)
        q_sl = _arr(case["q"][idx_slice], dt).astype(np.float64)
        ps_sl = _arr(case["ps"][idx_slice], dt).astype(np.float64)
        ewss_sl = _arr(case["ewss"][idx_slice], dt).astype(np.float64)
        nsss_sl = _arr(case["nsss"][idx_slice], dt).astype(np.float64)
        buoy_gold = np.asarray(diff_gold["pbuomti"][idx_slice], dtype=np.float64)
        rho_exp = ps_sl / (t_sl * tc.rd * (1.0 + tc.retv * q_sl))
        w_star_gold = np.cbrt(np.maximum(buoy_gold, 0.0) * sc.pbl_height_m)
        ust2_exp = np.hypot(ewss_sl, nsss_sl) / rho_exp + np.where(
            buoy_gold > 0.0, sc.zcdfc * (w_star_gold**2), 0.0
        )
        u_star_exp = np.maximum(np.sqrt(ust2_exp), sc.repust)
        obukhov_exp = np.where(
            buoy_gold == 0.0,
            np.inf,
            -(u_star_exp**3) / (sc.kappa * np.where(buoy_gold == 0.0, 1.0, buoy_gold)),
        )
        np.testing.assert_allclose(res["rho"], rho_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(res["u_star"], u_star_exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            res["obukhov_length"], obukhov_exp, rtol=rtol, atol=atol
        )

        u_star = np.ascontiguousarray(res["u_star"], dtype=dt)
        z0m_s, z0h_s, z0q_s = fp_phys.diagnose_sea_roughness(
            u_star, charnock=char_val, sea_state_heat=True, charnock_hq=char_hq
        )
        np.testing.assert_allclose(
            z0m_s,
            np.asarray(sea_gold["pz0mti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            z0h_s,
            np.asarray(sea_gold["pz0hti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            z0q_s,
            np.asarray(sea_gold["pz0qti"][idx_slice], dtype=np.float64),
            rtol=rtol,
            atol=atol,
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
            res[py_key],
            np.asarray(exp[fort_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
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
    delta_rtol = 1e-4 if is_f32 else 1e-11
    delta_atol = 5e-4 if is_f32 else 1e-12
    ustar_rtol = 1e-5 if is_f32 else 1e-11
    ustar_atol = 1e-5 if is_f32 else 1e-12

    tc = fp_phys.ThermodynamicConstants()
    sc = fp_phys.SurfaceLayerConstants()
    retv_exact = (tc.rv - tc.rd) / tc.rd
    sshf_f64 = np.asarray(case["sshf"], dtype=np.float64)
    slhf_f64 = np.asarray(case["slhf"], dtype=np.float64)
    ewss_f64 = np.asarray(case["ewss"], dtype=np.float64)
    nsss_f64 = np.asarray(case["nsss"], dtype=np.float64)
    u_f64 = np.asarray(case["u"], dtype=np.float64)
    v_f64 = np.asarray(case["v"], dtype=np.float64)
    t_prev_f64 = np.asarray(case["t_skin_prev"], dtype=np.float64)
    sst_f64 = np.asarray(case["sst"], dtype=np.float64)
    if is_f32:
        sshf_in = _arr(case["sshf"], dt).astype(np.float64)
        slhf_in = _arr(case["slhf"], dt).astype(np.float64)
        ewss_in = _arr(case["ewss"], dt).astype(np.float64)
        nsss_in = _arr(case["nsss"], dt).astype(np.float64)
        u_in = _arr(case["u"], dt).astype(np.float64)
        v_in = _arr(case["v"], dt).astype(np.float64)
        t_prev_in = _arr(case["t_skin_prev"], dt).astype(np.float64)
    else:
        sshf_in, slhf_in = sshf_f64, slhf_f64
        ewss_in, nsss_in, u_in, v_in, t_prev_in = (
            ewss_f64,
            nsss_f64,
            u_f64,
            v_f64,
            t_prev_f64,
        )
    zrowq = slhf_in / tc.lv
    zrowt = sshf_in / tc.cp_dry
    zbuo = tc.g * (-retv_exact * zrowq - zrowt / t_prev_in) / sc.ocean_rho_a
    zwst2 = np.where(
        (zbuo < 0.0) | (sc.pbl_height_m <= 0.0),
        0.0,
        np.cbrt(np.maximum(zbuo * sc.pbl_height_m, 0.0)) ** 2,
    )
    zdu2 = np.maximum(sc.repdu2, u_in**2 + v_in**2)
    zust2 = (np.hypot(ewss_in, nsss_in) / sc.ocean_rho_a) * ((zdu2 + zwst2) / zdu2)
    u_star_air_exp = np.maximum(np.sqrt(zust2), sc.repust)
    delta_cool_exp = (
        np.asarray(case["golden"]["cool_skin_only"], dtype=np.float64) - sst_f64
    )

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
        gold_t_skin = np.asarray(case["golden"][label], dtype=np.float64)
        delta_warm_exp = (
            np.zeros_like(gold_t_skin)
            if not warm_layer
            else gold_t_skin - sst_f64 - delta_cool_exp
        )
        np.testing.assert_allclose(res["t_skin"], gold_t_skin, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            res["delta_cool"], delta_cool_exp, rtol=delta_rtol, atol=delta_atol
        )
        np.testing.assert_allclose(
            res["delta_warm"], delta_warm_exp, rtol=delta_rtol, atol=delta_atol
        )
        np.testing.assert_allclose(
            res["u_star_air"], u_star_air_exp, rtol=ustar_rtol, atol=ustar_atol
        )
        np.testing.assert_allclose(
            res["t_skin"],
            _arr(case["sst"], dt) + res["delta_warm"] + res["delta_cool"],
            rtol=1e-5 if is_f32 else 1e-12,
            atol=1e-4 if is_f32 else 1e-12,
        )


def test_voskin_default_config_matches_rust_domain_default() -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    from fullpos import physics as fp_phys

    case = _load_physics_cases()["voskin"]
    dt = np.dtype(np.float64)
    args = (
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
    )
    kw_stokes = {
        "u_stokes": _arr(case["u_stokes"], dt),
        "v_stokes": _arr(case["v_stokes"], dt),
    }
    res_default = fp_phys.diagnose_ocean_skin_temperature(*args, **kw_stokes)
    res_rust_default = fp_phys.diagnose_ocean_skin_temperature(
        *args,
        **kw_stokes,
        dt_seconds=900.0,
        cool_skin=True,
        warm_layer=True,
        langmuir=True,
    )
    for key in ("t_skin", "delta_cool", "delta_warm", "u_star_air"):
        np.testing.assert_array_equal(res_default[key], res_rust_default[key])
    # Confirm defaults are not the legacy 3600s / langmuir=False mismatch.
    assert not np.allclose(
        res_default["delta_warm"],
        np.asarray(case["golden"]["warm_and_cool_no_langmuir"], dtype=np.float64)
        - _arr(case["sst"], dt)
        - res_default["delta_cool"],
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
        p_da.chunk({"y": 1}),
        t_da.chunk({"y": 1}),
        flag="cloud",
        linear_mixed=False,
        chunks={"y": 1},
    )
    exp = np.asarray(case["golden"]["cloud_nonlinear"], dtype=np.float64).reshape(3, 4)
    np.testing.assert_allclose(got_mono.values, exp, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_chunked.values, exp, rtol=1e-11, atol=1e-12)

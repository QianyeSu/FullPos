"""Offline parity gates against compiled OpenIFS CY50R1 physics Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
PHYSICS_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy50r1_physics_v1.json"
EXPECTED_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"


def _has_rad_micro_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "physics_diagnose_cos_sza",
            "physics_diagnose_liquid_effective_radius",
            "physics_diagnose_ice_effective_radius",
            "physics_diagnose_cdnc_activation",
            "physics_diagnose_cdnc_activation_climatology",
        )
    )


def _has_downdraft_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "physics_diagnose_convective_lfs",
            "physics_diagnose_convective_downdraft",
            "physics_diagnose_simplified_updraft",
        )
    )


def _has_tactic_native() -> bool:
    try:
        from fullpos.physics import DUST_EMISSION_SCHEMES, SEA_SALT_SCHEMES
    except ImportError:
        return False
    return "tactic" in SEA_SALT_SCHEMES and "tactic" in DUST_EMISSION_SCHEMES


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(PHYSICS_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def test_openifs_cy50r1_physics_golden_fixture_valid() -> None:
    assert PHYSICS_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {PHYSICS_FIXTURE_PATH}"
    )
    assert PHYSICS_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(PHYSICS_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY50R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy50r1_physics.py"

    cases = payload["cases"]
    for key in ("cos_sza", "effective_radius", "aer_cld", "downdraft_cupdra", "tactic"):
        assert key in cases and cases[key], f"Missing case group {key!r}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_cos_sza_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_rad_micro_native():
        pytest.skip(
            "native extension does not expose CY50R1 radiation_microphysics symbols"
        )
    from fullpos.physics import diagnose_cos_sza

    case = _load_cases()["cos_sza"]
    dt = np.dtype(dtype)
    pgemu = _arr(case["pgemu"], dt)
    pgelam = _arr(case["pgelam"], dt)
    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (1e-5, 1e-6)

    for avg in (0, 1):
        for rad in (0, 1):
            label = f"avg{avg}_rad{rad}"
            solar_time = float(case["rwsovrm"] if rad else case["rwsovr"])
            got = diagnose_cos_sza(
                pgemu,
                pgelam,
                sin_decl=float(case["sidec"]),
                cos_decl=float(case["codec"]),
                solar_time_rad=solar_time,
                timestep_s=float(case["tstep"]),
                nradfr=int(case["nradfr"]),
                radiation_timestep=bool(rad),
                average_sza=bool(avg),
                centred_time_sza=True,
            )
            assert got.dtype == dt
            np.testing.assert_allclose(
                got,
                _arr(case["golden"][label], np.dtype(np.float64)),
                rtol=rtol,
                atol=atol,
                err_msg=label,
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_effective_radius_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_rad_micro_native():
        pytest.skip(
            "native extension does not expose CY50R1 radiation_microphysics symbols"
        )
    from fullpos.physics import (
        diagnose_ice_effective_radius,
        diagnose_liquid_effective_radius,
    )

    case = _load_cases()["effective_radius"]
    dt = np.dtype(dtype)
    pressure = _arr(case["pressure"], dt)
    temperature = _arr(case["temperature"], dt)
    cloud_frac = _arr(case["cloud_frac"], dt)
    q_liq = _arr(case["q_liq"], dt)
    q_rain = _arr(case["q_rain"], dt)
    q_ice = _arr(case["q_ice"], dt)
    q_snow = _arr(case["q_snow"], dt)
    land_frac = _arr(case["land_frac"], dt)
    ccn_land = _arr(case["ccn_land"], dt)
    ccn_sea = _arr(case["ccn_sea"], dt)
    pgemu = _arr(case["pgemu"], dt)
    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (1e-4, 1e-4)

    for scheme, use_l, use_s, label in (
        ("pressure", True, True, "nradlp0"),
        ("land_sea", True, True, "nradlp1"),
        ("martin", True, True, "nradlp2_ccn_fields"),
        ("martin", False, False, "nradlp2_ccn_const"),
    ):
        got_l = diagnose_liquid_effective_radius(
            pressure,
            temperature,
            cloud_frac,
            q_liq,
            q_rain,
            land_frac,
            ccn_land=ccn_land,
            ccn_sea=ccn_sea,
            scheme=scheme,
            use_ccn_land_field=use_l,
            use_ccn_sea_field=use_s,
            axis=0,
        )
        assert got_l.dtype == dt
        np.testing.assert_allclose(
            got_l,
            _arr(case["golden_liquid"][label], np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            err_msg=label,
        )

    for scheme, lat_min, label in (
        ("fixed", False, "nradip0"),
        ("liou_ou", False, "nradip1"),
        ("liou_ou_jakob_klein", False, "nradip2"),
        ("sun_rikus", False, "nradip3_const_min"),
        ("sun_rikus", True, "nradip3_lat_min"),
    ):
        got_i = diagnose_ice_effective_radius(
            pressure,
            temperature,
            cloud_frac,
            q_ice,
            q_snow,
            pgemu,
            scheme=scheme,
            lat_varying_min_ice=lat_min,
            axis=0,
        )
        assert got_i.dtype == dt
        np.testing.assert_allclose(
            got_i,
            _arr(case["golden_ice"][label], np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            err_msg=label,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_cdnc_activation_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_rad_micro_native():
        pytest.skip(
            "native extension does not expose CY50R1 radiation_microphysics symbols"
        )
    from fullpos.physics import (
        CdncActivationConstants,
        diagnose_cdnc_activation,
        diagnose_cdnc_activation_climatology,
    )

    case = _load_cases()["aer_cld"]
    dt = np.dtype(dtype)
    paph = _arr(case["paph"], dt)
    pap = _arr(case["pap"], dt)
    pt = _arr(case["pt"], dt)
    pq = _arr(case["pq"], dt)
    pqsat = _arr(case["pqsat"], dt)
    pl = _arr(case["pl"], dt)
    pi = _arr(case["pi"], dt)
    pa = _arr(case["pa"], dt)
    paero = _arr(case["paero"], dt)
    qaer = _arr(case["qaer"], dt)

    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (5e-4, 1e-4)

    prog_out = diagnose_cdnc_activation(
        pt,
        pap,
        pl,
        pi,
        pa,
        species=(paero[0], paero[6], paero[8], paero[10], paero[3]),
        axis=0,
    )
    for k, gold in case["aer_cld_golden"].items():
        assert prog_out[k].dtype == dt
        np.testing.assert_allclose(
            prog_out[k],
            _arr(gold, np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            err_msg=f"aer_cld.{k}",
        )

    clim_const = CdncActivationConstants(optical_wavelength_nm=550.0)
    clim_out = diagnose_cdnc_activation_climatology(
        paph,
        pap,
        pt,
        pq,
        pl,
        pi,
        pa,
        qaer_su=qaer[:, 0, :],
        qaer_ss=qaer[:, 1, :],
        qaer_dd=qaer[:, 2, :],
        qaer_bc=qaer[:, 3, :],
        pqsat=pqsat,
        cdnc_constants=clim_const,
        axis=0,
    )
    for k, gold in case["aer_clcld_golden"].items():
        assert clim_out[k].dtype == dt
        np.testing.assert_allclose(
            clim_out[k],
            _arr(gold, np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            err_msg=f"aer_clcld.{k}",
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_downdraft_and_cupdra_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_downdraft_native():
        pytest.skip("native extension does not expose CY50R1 downdraft/cupdra symbols")
    from fullpos.physics import (
        diagnose_convective_downdraft,
        diagnose_convective_lfs,
        diagnose_simplified_updraft,
    )

    c = _load_cases()["downdraft_cupdra"]
    dt = np.dtype(dtype)
    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (1e-4, 1e-4)
    nlev, ncol = int(c["nlev"]), int(c["ncol"])
    paph = _arr(c["paph"], dt)
    pgeo = _arr(c["pgeo"], dt)
    pgeoh = _arr(c["pgeoh"], dt)
    pten = _arr(c["pten"], dt)
    ptenh = _arr(c["ptenh"], dt)
    pqenh = _arr(c["pqenh"], dt)
    pqsen = _arr(c["pqsen"], dt)
    ptu = _arr(c["ptu"], dt)
    pqu = _arr(c["pqu"], dt)
    pmfu = _arr(c["pmfu"], dt)
    pmfub = _arr(c["pmfub"], dt)
    prfl_in = _arr(c["prfl_in"], dt)
    kcbot = np.asarray(c["kcbot_1idx"], dtype=np.uint32) - 1
    kctop = np.asarray(c["kctop_1idx"], dtype=np.uint32) - 1
    ktype = np.asarray(c["ktype"], dtype=np.uint8)
    ldcum = np.asarray(c["ldcum"], dtype=bool)

    lfs = diagnose_convective_lfs(
        ptenh,
        pqenh,
        pten,
        pqsen,
        pgeo,
        pgeoh,
        paph,
        ptu,
        pqu,
        pmfub,
        prfl_in,
        kcbot,
        kctop,
        ktype,
        ldcum,
        axis=0,
    )
    assert np.any(lfs["lddraf"]) and np.any(~lfs["lddraf"])
    lfs_gold = c["lfs_golden"]
    np.testing.assert_array_equal(
        lfs["lddraf"], np.asarray(lfs_gold["lddraf"], dtype=bool)
    )
    expected_kdtop = np.array(
        [np.iinfo(np.uint32).max if v < 0 else v - 1 for v in lfs_gold["kdtop_1idx"]],
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(lfs["kdtop"], expected_kdtop, err_msg="lfs.kdtop")
    for py_k, f_k in (
        ("prfl", "prfl_out"),
        ("t_d", "ptd"),
        ("q_d", "pqd"),
        ("mfd", "pmfd"),
        ("mfd_s", "pmfds"),
        ("mfd_q", "pmfdq"),
        ("dmf_dp", "pdmfdep"),
    ):
        assert lfs[py_k].dtype == dt
        np.testing.assert_allclose(
            lfs[py_k],
            _arr(lfs_gold[f_k], dt),
            rtol=rtol,
            atol=atol,
            err_msg=f"lfs.{py_k}",
        )

    dd_gold = c["downdraft_golden"]
    np.testing.assert_array_equal(
        lfs["lddraf"], np.asarray(dd_gold["lddraf"], dtype=bool)
    )
    active = lfs["lddraf"]
    np.testing.assert_array_equal(
        lfs["kdtop"][active] + 1,
        np.asarray(dd_gold["kdtop_1idx"], dtype=np.uint32)[active],
    )

    dd = diagnose_convective_downdraft(
        ptenh,
        pqenh,
        pgeo,
        pgeoh,
        paph,
        lfs["t_d"],
        lfs["q_d"],
        pmfu,
        lfs["mfd"],
        lfs["mfd_s"],
        lfs["mfd_q"],
        lfs["prfl"],
        lfs["lddraf"],
        dmf_dp_in=lfs["dmf_dp"],
        axis=0,
    )
    assert np.any(np.abs(dd["mfd"]) > 0) and np.any(dd["kine_d"] > 0)
    for py_k, f_k in (
        ("prfl", "prfl_out"),
        ("t_d", "ptd"),
        ("q_d", "pqd"),
        ("mfd", "pmfd"),
        ("mfd_s", "pmfds"),
        ("mfd_q", "pmfdq"),
        ("dmf_dp", "pdmfdep"),
        ("dmf_de", "pdmfde"),
        ("mfd_de_rate", "pmfdde_rate"),
        ("kine_d", "pkined"),
    ):
        assert dd[py_k].dtype == dt
        np.testing.assert_allclose(
            dd[py_k], _arr(dd_gold[f_k], dt), rtol=rtol, atol=atol, err_msg=f"dd.{py_k}"
        )

    # CUPDRA simplified updraft case
    from fullpos.physics import ThermodynamicConstants

    cp_d = float(ThermodynamicConstants().cp_dry)
    psenh = np.vstack([ptenh, pten[-1:, :] + dt.type(0.5)]) * dt.type(cp_d) + np.vstack(
        [pgeoh[:-1, :], np.zeros((1, ncol), dtype=dt)]
    )
    ptu_c = ptenh.copy()
    pqu_c = pqenh.copy()
    ptu_c[-1, 0] += dt.type(1.8)
    pqu_c[-1, 0] += dt.type(0.008)
    ptu_c[-1, 1] += dt.type(1.8)
    pqu_c[-1, 1] += dt.type(0.004)
    ptu_c[-1, 2] += dt.type(2.8)
    pqu_c[-1, 2] = dt.type(float(c["pqsen"][-1][2]) * 1.40)
    plu_c = np.zeros((nlev, ncol), dtype=dt)
    plu_c[-1, 2] = dt.type(6.5e-3)
    pwu2h_c = np.zeros((nlev, ncol), dtype=dt)
    pwu2h_c[-1, 0] = dt.type(1.2)
    pwu2h_c[-1, 1] = dt.type(1.2)
    pwu2h_c[-1, 2] = dt.type(8.0)
    psuh_c = psenh[:nlev, :].copy()
    psuh_c[-1, 0] += dt.type(cp_d * 1.8)
    psuh_c[-1, 1] += dt.type(cp_d * 1.8)
    psuh_c[-1, 2] += dt.type(cp_d * 2.8)
    pbuoh_c = np.zeros((nlev, ncol), dtype=dt)
    klab_c = np.zeros((nlev, ncol), dtype=np.uint8)
    klab_c[-1, :3] = 1
    llgo_on = np.array([True, True, True, False], dtype=bool)
    k_init = np.full(ncol, nlev - 1, dtype=np.uint32)

    up = diagnose_simplified_updraft(
        pqenh,
        pgeo,
        pgeoh,
        paph,
        pqsen,
        psenh,
        ptu_c,
        pqu_c,
        plu_c,
        pwu2h_c,
        psuh_c,
        pbuoh_c,
        klab_c,
        llgo_on,
        kcbot_in=k_init.copy(),
        kbotsc_in=k_init.copy(),
        kctop_in=k_init.copy(),
        kstup_in=k_init.copy(),
        kindex=nlev - 2,
        k_jkstart=nlev - 2,
        ldrain1d=False,
        ldmixs=True,
        axis=0,
    )
    cup_gold = c["cupdra_golden"]
    for py_k, f_k in (
        ("t_u", "ptu"),
        ("q_u", "pqu"),
        ("l_u", "plu"),
        ("wu2_h", "pwu2h"),
        ("s_uh", "psuh"),
        ("buo_h", "pbuoh"),
        ("l_glac", "plglac"),
        ("q_prcv", "pqprcv"),
        ("cape", "pcape"),
    ):
        assert up[py_k].dtype == dt
        np.testing.assert_allclose(
            up[py_k],
            _arr(cup_gold[f_k], dt),
            rtol=rtol,
            atol=atol,
            err_msg=f"cupdra.{py_k}",
        )
    np.testing.assert_array_equal(
        up["klab"], np.asarray(cup_gold["klab"], dtype=np.uint8)
    )
    assert np.any(up["l_glac"] > 0) and np.any(up["q_prcv"] > 0)
    np.testing.assert_array_equal(
        up["llgo_on"], np.asarray(cup_gold["llgo_on"], dtype=bool)
    )
    np.testing.assert_array_equal(
        up["ldcum"], np.asarray(cup_gold["ldcum"], dtype=bool)
    )
    np.testing.assert_array_equal(up["ldsc"], np.asarray(cup_gold["ldsc"], dtype=bool))
    for py_k, f_k in (
        ("kcbot", "kcbot_1idx"),
        ("kbotsc", "kbotsc_1idx"),
        ("kctop", "kctop_1idx"),
        ("kstup", "kstup_1idx"),
    ):
        expected_idx = np.array(
            [np.iinfo(np.uint32).max if v < 0 else v - 1 for v in cup_gold[f_k]],
            dtype=np.uint32,
        )
        np.testing.assert_array_equal(up[py_k], expected_idx, err_msg=f"cupdra.{py_k}")


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_tactic_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_tactic_native():
        pytest.skip("native extension does not expose CY50R1 TACTIC schemes")
    from fullpos.physics import (
        diagnose_dust_emission_potential,
        diagnose_sea_salt_emission,
    )

    tactic = _load_cases()["tactic"]
    dt = np.dtype(dtype)
    rtol, atol = (1e-11, 1e-16) if dt == np.float64 else (1e-5, 1e-16)

    ss = tactic["ssalt"]
    for scheme, label in (("tactic", "sst_dry"), ("tactic_nosst", "no_sst_dry")):
        got_ss = diagnose_sea_salt_emission(
            _arr(ss["pwind"], dt),
            _arr(ss["plsm"], dt),
            _arr(ss["pclk"], dt),
            _arr(ss["pci"], dt),
            _arr(ss["psst"], dt),
            _arr(ss["prh"], dt),
            scheme=scheme,
        )
        assert got_ss.dtype == dt
        np.testing.assert_allclose(
            got_ss,
            _arr(ss["golden"][label], np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            err_msg=f"tactic.{label}",
        )

    du = tactic["dust"]
    pfrti = _arr(du["pfrti"], dt)
    got_du = diagnose_dust_emission_potential(
        np.zeros_like(_arr(du["pwind"], dt)),
        _arr(du["pwind"], dt),
        pfrti[7],
        _arr(du["paerscc"], dt) * dt.type(0.01),
        _arr(du["pws1"], dt),
        _arr(du["psns"], dt),
        _arr(du["pz0m"], dt),
        _arr(du["prhos"], dt),
        sand_frac=_arr(du["paerdep"], dt) * dt.type(0.01),
        lsm=_arr(du["plsm"], dt),
        scheme="tactic",
    )
    assert got_du.dtype == dt
    np.testing.assert_allclose(
        got_du,
        _arr(du["golden"]["nddust2"], np.dtype(np.float64)),
        rtol=rtol,
        atol=atol,
        err_msg="tactic.nddust2",
    )

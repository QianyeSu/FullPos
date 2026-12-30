"""Regression tests for strict IEEE-754 NaN propagation across fullpos.physics."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np

import fullpos.physics as fp_physics

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CY50_PHYS_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "golden" / "openifs_cy50r1_physics_v1.json"
)
CY50_UPG_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "golden" / "openifs_cy50r1_upgrades_v1.json"
)


def _load_fixture(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_radiation_microphysics_nan_propagation_and_zero_aerosol_parity() -> None:
    cases = _load_fixture(CY50_PHYS_PATH)["cases"]

    er = cases["effective_radius"]
    p = np.ascontiguousarray(er["pressure"], dtype=np.float64)
    t = np.ascontiguousarray(er["temperature"], dtype=np.float64)
    cc = np.ascontiguousarray(er["cloud_frac"], dtype=np.float64)
    ql = np.ascontiguousarray(er["q_liq"], dtype=np.float64)
    qr = np.ascontiguousarray(er["q_rain"], dtype=np.float64)
    qi = np.ascontiguousarray(er["q_ice"], dtype=np.float64)
    qs = np.ascontiguousarray(er["q_snow"], dtype=np.float64)
    land = np.ascontiguousarray(er["land_frac"], dtype=np.float64)
    pgemu = np.ascontiguousarray(er["pgemu"], dtype=np.float64)

    t_nan = t.copy()
    t_nan[0, 0] = np.nan
    re_liq = fp_physics.diagnose_liquid_effective_radius(
        p, t_nan, cc, ql, qr, land, scheme="martin", axis=0
    )
    assert np.isnan(re_liq[0, 0])
    assert np.all(np.isfinite(re_liq[:, 1:]))

    re_lo = fp_physics.diagnose_ice_effective_radius(
        p, t_nan, cc, qi, qs, pgemu, scheme="liou_ou", axis=0
    )
    assert np.isnan(re_lo[0, 0])

    # Cloudy point with NaN sin_lat under Sun-Rikus must propagate NaN across the column.
    cc_cloud = np.maximum(cc, 0.5)
    qi_cloud = np.maximum(qi, 5e-5)
    pgemu_nan = pgemu.copy()
    pgemu_nan[1] = np.nan
    re_sr = fp_physics.diagnose_ice_effective_radius(
        p,
        t,
        cc_cloud,
        qi_cloud,
        qs,
        pgemu_nan,
        scheme="sun_rikus",
        lat_varying_min_ice=True,
        axis=0,
    )
    assert np.all(np.isfinite(re_sr[:, 0]))
    assert np.all(np.isnan(re_sr[:, 1]))

    # AER_CLD: finite aero_ss = 0.0 keeps zepstau floor parity, while NaN propagates.
    ac = cases["aer_cld"]
    pt = np.ascontiguousarray(ac["pt"], dtype=np.float64)
    pap = np.ascontiguousarray(ac["pap"], dtype=np.float64)
    pl = np.ascontiguousarray(ac["pl"], dtype=np.float64)
    pi = np.ascontiguousarray(ac["pi"], dtype=np.float64)
    pa = np.ascontiguousarray(ac["pa"], dtype=np.float64)
    paero = np.ascontiguousarray(ac["paero"], dtype=np.float64)
    aero_ss_zero = np.zeros_like(paero[0])
    aero_ss_zepstau = np.full_like(paero[0], 1e-20)
    aero_ss_nan = aero_ss_zero.copy()
    aero_ss_nan[0, 0] = np.nan

    res_zero = fp_physics.diagnose_cdnc_activation(
        pt,
        pap,
        pl,
        pi,
        pa,
        species=(
            aero_ss_zero,
            np.zeros_like(paero[0]),
            paero[8],
            np.zeros_like(paero[0]),
            paero[3],
        ),
        axis=0,
    )
    res_zepstau = fp_physics.diagnose_cdnc_activation(
        pt,
        pap,
        pl,
        pi,
        pa,
        species=(aero_ss_zepstau, aero_ss_zepstau, paero[8], aero_ss_zepstau, paero[3]),
        axis=0,
    )
    np.testing.assert_allclose(
        res_zero["pccn"], res_zepstau["pccn"], rtol=1e-11, atol=1e-12
    )
    assert np.all(np.isfinite(res_zero["pccn"]))

    res_nan = fp_physics.diagnose_cdnc_activation(
        pt,
        pap,
        pl,
        pi,
        pa,
        species=(
            aero_ss_nan,
            np.zeros_like(paero[0]),
            paero[8],
            np.zeros_like(paero[0]),
            paero[3],
        ),
        axis=0,
    )
    assert np.isnan(res_nan["pccn"][0, 0])
    assert np.isnan(res_nan["pre_liq"][0, 0])
    assert np.isnan(res_nan["plcrit_aer"][0, 0])


def test_surface_layer_and_pbl_nan_propagation() -> None:
    prof = fp_physics.diagnose_monin_obukhov_from_profile(
        u=np.array([6.0, 6.0]),
        v=np.array([2.0, 2.0]),
        temperature=np.array([292.0, 292.0]),
        specific_humidity=np.array([0.012, 0.012]),
        pressure=np.array([101325.0, 101325.0]),
        geopotential=np.array([30.0 * 9.80665, 30.0 * 9.80665]),
        dry_static_energy=np.array([1004.7 * 292.0 + 30.0 * 9.80665] * 2),
        surface_dry_static_energy=np.array([1004.7 * 295.0] * 2),
        surface_specific_humidity=np.array([0.018, 0.018]),
        z0m=np.array([0.001, 0.001]),
        z0h=np.array([0.0005, 0.0005]),
        z0q=np.array([0.0005, 0.0005]),
        buoyancy_flux=np.array([np.nan, 0.002]),
    )
    assert np.isnan(prof["w_star"][0])
    assert prof["w_star"][1] > 0.0

    ws = fp_physics.diagnose_convective_velocity_scale(
        khfl=np.array([np.nan, -0.1]),
        kqfl=np.array([-1.0e-5, -1.0e-5]),
        t_bot=np.array([295.0, 295.0]),
        q_bot=np.array([0.01, 0.01]),
        blh=np.array([800.0, 800.0]),
    )
    assert np.isnan(ws["w_star"][0])
    assert ws["w_star"][1] > 0.0

    # #419: monin_obukhov_from_fluxes with zero buoyancy_flux + NaN wind stress -> NaN obukhov_length
    res_mo = fp_physics.diagnose_monin_obukhov_from_fluxes(
        np.array([0.0]),
        np.array([0.0]),
        np.array([np.nan]),
        np.array([0.0]),
        np.array([288.0]),
        np.array([0.008]),
        np.array([101325.0]),
        np.array([10.0]),
    )
    assert np.isnan(res_mo["u_star"][0])
    assert np.isnan(res_mo["obukhov_length"][0])


def test_clouds_fog_and_icing_nan_propagation() -> None:
    p_half = np.array([[10000.0], [30000.0], [70000.0], [100000.0]], dtype=np.float64)
    p_mid = np.array([[20000.0], [50000.0], [85000.0]], dtype=np.float64)
    t = np.array([[220.0], [250.0], [285.0]], dtype=np.float64)
    cc = np.array([[0.2], [np.nan], [0.4]], dtype=np.float64)
    for scheme in ("maximum_random", "maximum", "random"):
        out = fp_physics.diagnose_cloud_cover(p_half, cc, scheme=scheme, axis=0)
        assert np.isnan(out["tcc"][0]), f"{scheme} swallowed NaN in tcc"

    out_gen = fp_physics.diagnose_cloud_cover(
        p_half,
        cc,
        scheme="generalized_exponential",
        p_mid=p_mid,
        t=t,
        axis=0,
    )
    assert np.isnan(out_gen["tcc"][0]), "generalized_exponential swallowed NaN in tcc"

    icing = fp_physics.diagnose_icing(
        np.array([np.nan, 268.15]),
        np.array([0.9, 0.9]),
    )
    assert np.isnan(icing[0])
    assert icing[1] > 0.0


def test_eddy_diffusivity_nan_propagation() -> None:
    case = _load_fixture(CY50_UPG_PATH)["cases"]["vdfexcu"]["integer_pa"]
    kmfl = np.ascontiguousarray(case["kmfl"], dtype=np.float64).copy()
    kmfl[0] = np.nan

    res = fp_physics.diagnose_eddy_diffusivity(
        np.ascontiguousarray(case["u"], dtype=np.float64),
        np.ascontiguousarray(case["v"], dtype=np.float64),
        np.ascontiguousarray(case["t"], dtype=np.float64),
        np.ascontiguousarray(case["q"], dtype=np.float64),
        np.ascontiguousarray(case["papm1"], dtype=np.float64),
        np.ascontiguousarray(case["geom1"], dtype=np.float64),
        np.ascontiguousarray(case["cptgz"], dtype=np.float64),
        np.ascontiguousarray(case["paphm1"], dtype=np.float64),
        np.ascontiguousarray(case["geoh"], dtype=np.float64),
        np.ascontiguousarray(case["z0mm"], dtype=np.float64),
        kmfl,
        np.ascontiguousarray(case["khfl"], dtype=np.float64),
        np.ascontiguousarray(case["kqfl"], dtype=np.float64),
        np.ascontiguousarray(case["khvfl"], dtype=np.float64),
        k_inv=np.asarray(case["kinv_1idx"], dtype=np.uint32) - 1,
        k_cbase=np.asarray(case["kcbase_1idx"], dtype=np.uint32) - 1,
        k_ctop=np.asarray(case["kctop_1idx"], dtype=np.uint32) - 1,
        pbl_type=np.asarray(case["kpbltype"], dtype=np.uint8),
        phr_lw=np.ascontiguousarray(case["hrlw"], dtype=np.float64),
        phr_sw=np.ascontiguousarray(case["hrsw"], dtype=np.float64),
        axis=0,
    )
    kinv0 = int(case["kinv_1idx"][0]) - 1
    assert np.all(np.isnan(res["km"][kinv0:-1, 0]))
    assert np.all(np.isnan(res["kh"][kinv0:-1, 0]))


def test_convection_downdraft_nan_propagation() -> None:
    c = _load_fixture(CY50_PHYS_PATH)["cases"]["downdraft_cupdra"]
    paph = np.ascontiguousarray(c["paph"], dtype=np.float64)
    pgeo = np.ascontiguousarray(c["pgeo"], dtype=np.float64)
    pgeoh = np.ascontiguousarray(c["pgeoh"], dtype=np.float64)
    pten = np.ascontiguousarray(c["pten"], dtype=np.float64)
    ptenh = np.ascontiguousarray(c["ptenh"], dtype=np.float64)
    pqenh = np.ascontiguousarray(c["pqenh"], dtype=np.float64)
    pqsen = np.ascontiguousarray(c["pqsen"], dtype=np.float64)
    ptu = np.ascontiguousarray(c["ptu"], dtype=np.float64)
    pqu = np.ascontiguousarray(c["pqu"], dtype=np.float64)
    pmfu = np.ascontiguousarray(c["pmfu"], dtype=np.float64)
    pmfub = np.ascontiguousarray(c["pmfub"], dtype=np.float64)
    prfl_in = np.ascontiguousarray(c["prfl_in"], dtype=np.float64)
    kcbot = np.asarray(c["kcbot_1idx"], dtype=np.uint32) - 1
    kctop = np.asarray(c["kctop_1idx"], dtype=np.uint32) - 1
    ktype = np.asarray(c["ktype"], dtype=np.uint8)
    ldcum = np.asarray(c["ldcum"], dtype=bool)

    lfs = fp_physics.diagnose_convective_lfs(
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
    active_cols = np.flatnonzero(lfs["lddraf"])
    assert active_cols.size >= 1
    col = int(active_cols[0])
    kt = int(lfs["kdtop"][col])
    t_d_nan = lfs["t_d"].copy()
    t_d_nan[kt, col] = np.nan

    dd = fp_physics.diagnose_convective_downdraft(
        ptenh,
        pqenh,
        pgeo,
        pgeoh,
        paph,
        t_d_nan,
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
    assert np.all(np.isnan(dd["t_d"][kt + 1 :, col]))
    assert np.all(np.isnan(dd["kine_d"][kt + 1 :, col]))

"""Offline parity gates against compiled official OpenIFS CY49R1 Hybrid Dynamics & GPMASSCOR Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
HYBRID_DYN_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy49r1_hybrid_dynamics_v1.json"
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_hybrid_dynamics_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "HybridDynamicsConstants",
            "StreamingColumnTracerAccumulator",
            "gphpre_extended",
            "gpgrxyb",
            "gpgrgeo",
            "gpgrp",
            "diagnose_geopotential_gradient",
            "diagnose_pressure_gradient_force",
            "gpcty",
            "gppwc",
            "gptco3",
        )
    )


def _has_gpmasscor_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return hasattr(rs, "MassCorrectionConstants") and hasattr(
        rs, "gpmasscor_surface_pressure"
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(HYBRID_DYN_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def test_openifs_cy49r1_hybrid_dynamics_golden_fixture_valid() -> None:
    assert HYBRID_DYN_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {HYBRID_DYN_FIXTURE_PATH}"
    )
    assert HYBRID_DYN_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(HYBRID_DYN_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert (
        prov["generated_by"]
        == "tools/golden_drivers/gen_openifs_cy49r1_hybrid_dynamics.py"
    )
    assert (
        prov["routine_or_api"]
        == "GPHPRE,GPGRXYB,GPGRGEO,GPGRP,GPCTY,GPPWC,GPTCO3,GPMASSCOR"
    )

    cases = payload["cases"]
    for key in (
        "constants",
        "gpgrxyb",
        "gpgrgeo_gpgrp",
        "gpcty",
        "gppwc_gptco3",
        "gpmasscor",
    ):
        assert key in cases and cases[key], f"Missing case group {key!r}"

    assert set(cases["gpgrxyb"]) == {
        "l19_ptop0_ndlnpr0",
        "l19_ptop0_ndlnpr1",
        "l15_ptop100_ndlnpr0",
    }
    for name, c in cases["gpgrxyb"].items():
        klev, ncol = int(c["klev"]), int(c["ncol"])
        assert np.asarray(c["presh"]).shape == (klev + 1, ncol), name
        for field in (
            "presf",
            "delp",
            "rdelp",
            "lnpr",
            "alph",
            "rtgr",
            "rpre",
            "rpp",
            "lnprl",
            "lnprm",
            "alphl",
            "alphm",
            "alphpll",
            "alphplm",
            "coefd",
            "coefa",
            "coefapl",
        ):
            arr = np.asarray(c[field], dtype=np.float64)
            assert arr.shape == (klev, ncol), f"{name}:{field}"
            assert np.all(np.isfinite(arr)), f"{name}:{field} non-finite"

    for name, c in cases["gpgrgeo_gpgrp"].items():
        klev, ncol = int(c["klev"]), int(c["ncol"])
        psgrtl = np.asarray(c["psgrtl"], dtype=np.float64)
        psgrtm = np.asarray(c["psgrtm"], dtype=np.float64)
        assert psgrtl.shape == (klev, ncol)
        assert psgrtm.shape == (klev, ncol)
        assert float(np.max(np.abs(psgrtl[:, 0]))) < 1e-13, name
        assert float(np.max(np.abs(psgrtm[:, 0]))) < 1e-13, name
        assert float(np.max(np.abs(psgrtl[:, 1]))) > 1e-4, name

    cty = cases["gpcty"]
    pevt = np.asarray(cty["pevt"], dtype=np.float64)
    for vname, var in cty["variants"].items():
        evel = np.asarray(var["evel"], dtype=np.float64)
        assert np.allclose(evel[-1], 0.0, atol=1e-13), vname
        if var["ldrubc"]:
            assert np.allclose(evel[0], pevt, atol=1e-13), vname
        else:
            assert np.allclose(evel[0], 0.0, atol=1e-13), vname

    pwc = cases["gppwc_gptco3"]
    pwch = np.asarray(pwc["pwch"], dtype=np.float64)
    pdtco3 = np.asarray(pwc["pdtco3"], dtype=np.float64)
    assert np.all(pwch[0] == 0.0)
    assert np.all(np.diff(pwch, axis=0) >= 0.0)
    assert pwch[-1, 0] > pwch[-1, 1] > pwch[-1, 2] > 0.0
    assert np.all(pdtco3 > 0.0)

    mc = cases["gpmasscor"]
    assert mc["nlat"] == 16 and mc["nlon"] == 32 and mc["trunc"] == 15
    pgmassi = float(mc["pgmassi"])
    for mode_name in ("proportional", "weighted"):
        m = mc["modes"][mode_name]
        assert abs(float(m["ps_mean_after"]) - pgmassi) / pgmassi < 1e-11
        assert abs(float(m["pgmassinc_out"])) < 1e-15


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gphpre_extended_and_gpgrxyb_parity(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_hybrid_dynamics_native():
        pytest.skip("compiled fullpos._fullpos_rs hybrid dynamics API not available")
    import fullpos as fp

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-4 if is_f32 else 1e-11
    atol = 1e-6 if is_f32 else 1e-12

    cases = _load_cases()
    top_p = float(cases["constants"]["toppres"])
    for name, c in cases["gpgrxyb"].items():
        ak = np.asarray(c["vah"], dtype=np.float64)
        bk = np.asarray(c["vbh"], dtype=np.float64)
        ps = np.asarray(c["ps"], dtype=np.float64)
        prel = _arr(c["prel"], dt)
        prem = _arr(c["prem"], dt)
        hd = fp.HybridDynamicsConstants(top_pressure_pa=top_p, ndlnpr=int(c["ndlnpr"]))

        if dt == np.float64:
            ext = fp.diagnose_gphpre_extended(
                ps, ak=ak, bk=bk, laprxpk=bool(c["laprxpk"]), hd_constants=hd, axis=0
            )
            for key in (
                "presh",
                "presf",
                "delp",
                "rdelp",
                "lnpr",
                "alph",
                "rtgr",
                "rpre",
                "rpp",
            ):
                np.testing.assert_allclose(
                    ext[key],
                    np.asarray(c[key], dtype=np.float64),
                    rtol=1e-11,
                    atol=1e-12,
                    err_msg=f"gphpre_extended {name}:{key}",
                )

        der = fp.diagnose_gpgrxyb(ps, prel, prem, ak=ak, bk=bk, hd_constants=hd, axis=0)
        for py_key, gold_key in (
            ("coefd", "coefd"),
            ("lnprl_der", "lnprl"),
            ("lnprm_der", "lnprm"),
            ("coefa", "coefa"),
            ("coefapl", "coefapl"),
            ("alphl_der", "alphl"),
            ("alphm_der", "alphm"),
            ("alphpll_der", "alphpll"),
            ("alphplm_der", "alphplm"),
        ):
            assert der[py_key].dtype == dt
            np.testing.assert_allclose(
                der[py_key],
                np.asarray(c[gold_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
                err_msg=f"gpgrxyb {name}:{py_key}",
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gpgrgeo_and_gpgrp_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_hybrid_dynamics_native():
        pytest.skip("compiled fullpos._fullpos_rs hybrid dynamics API not available")
    import fullpos as fp

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-4 if is_f32 else 1e-11
    atol_pgf = 2e-5 if is_f32 else 1e-12

    cases = _load_cases()
    top_p = float(cases["constants"]["toppres"])
    rd = float(cases["constants"]["rd"])

    for name, c in cases["gpgrgeo_gpgrp"].items():
        geo = fp.diagnose_gpgrgeo(
            _arr(c["prt"], dt),
            _arr(c["prtl"], dt),
            _arr(c["prtm"], dt),
            _arr(c["lnpr"], dt),
            _arr(c["alph"], dt),
            _arr(c["lnprl"], dt),
            _arr(c["lnprm"], dt),
            _arr(c["alphl"], dt),
            _arr(c["alphm"], dt),
            _arr(c["porogl"], dt),
            _arr(c["porogm"], dt),
            axis=0,
        )
        for key in ("phihl", "phihm", "phifl", "phifm"):
            assert geo[key].dtype == dt
            np.testing.assert_allclose(
                geo[key],
                np.asarray(c[key], dtype=np.float64),
                rtol=rtol,
                atol=1e-5 if is_f32 else 1e-12,
                err_msg=f"gpgrgeo {name}:{key}",
            )

        pgf = fp.diagnose_gpgrp(
            _arr(c["prt"], dt),
            _arr(c["prtl"], dt),
            _arr(c["prtm"], dt),
            _arr(c["alph"], dt),
            _arr(c["alphpll"], dt),
            _arr(c["alphplm"], dt),
            _arr(c["phihl"], dt),
            _arr(c["phihm"], dt),
            axis=0,
        )
        for key in ("psgrtl", "psgrtm"):
            assert pgf[key].dtype == dt
            np.testing.assert_allclose(
                pgf[key],
                np.asarray(c[key], dtype=np.float64),
                rtol=rtol,
                atol=atol_pgf,
                err_msg=f"gpgrp {name}:{key}",
            )

        # Fused PGF check for dry isothermal steep-slope column (col 0) and baroclinic column (col 1)
        ak = np.asarray(c["vah"], dtype=np.float64)
        bk = np.asarray(c["vbh"], dtype=np.float64)
        hd = fp.HybridDynamicsConstants(top_pressure_pa=top_p, ndlnpr=int(c["ndlnpr"]))
        t_dry = _arr(np.asarray(c["prt"], dtype=np.float64)[:, :2] / rd, dt)
        tl_dry = _arr(np.asarray(c["prtl"], dtype=np.float64)[:, :2] / rd, dt)
        tm_dry = _arr(np.asarray(c["prtm"], dtype=np.float64)[:, :2] / rd, dt)
        fused = fp.diagnose_pressure_gradient_force(
            t_dry,
            tl_dry,
            tm_dry,
            _arr(np.asarray(c["prel"], dtype=np.float64)[:2], dt),
            _arr(np.asarray(c["prem"], dtype=np.float64)[:2], dt),
            _arr(np.asarray(c["porogl"], dtype=np.float64)[:2], dt),
            _arr(np.asarray(c["porogm"], dtype=np.float64)[:2], dt),
            ak=ak,
            bk=bk,
            ps=_arr(np.asarray(c["ps"], dtype=np.float64)[:2], dt),
            axis=0,
            hd_constants=hd,
        )
        for key in ("phihl", "phihm", "phifl", "phifm", "psgrtl", "psgrtm"):
            np.testing.assert_allclose(
                fused[key],
                np.asarray(c[key], dtype=np.float64)[:, :2],
                rtol=rtol,
                atol=atol_pgf
                if key.startswith("psgrt")
                else (1e-5 if is_f32 else 1e-12),
                err_msg=f"fused_pgf {name}:{key}",
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gpcty_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_hybrid_dynamics_native():
        pytest.skip("compiled fullpos._fullpos_rs hybrid dynamics API not available")
    import fullpos as fp

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-4 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    cases = _load_cases()
    top_p = float(cases["constants"]["toppres"])
    c = cases["gpcty"]
    ak = np.asarray(c["vah"], dtype=np.float64)
    bk = np.asarray(c["vbh"], dtype=np.float64)
    hd = fp.HybridDynamicsConstants(top_pressure_pa=top_p, ndlnpr=int(c["ndlnpr"]))

    pu = _arr(c["pu"], dt)
    pv = _arr(c["pv"], dt)
    pd = _arr(c["pd"], dt)
    ps = _arr(c["ps"], dt)
    pspl = _arr(c["pspl"], dt)
    pspm = _arr(c["pspm"], dt)
    pevt = _arr(c["pevt"], dt)
    dphycty = _arr(c["dphycty"], dt)

    for vname, var in c["variants"].items():
        ldrubc = bool(var["ldrubc"])
        has_dphy = bool(var["has_dphycty"])
        res = fp.diagnose_gpcty(
            pu,
            pv,
            pd,
            pspl,
            pspm,
            ak=ak,
            bk=bk,
            ps=ps,
            pevt=pevt if ldrubc else None,
            dphycty=dphycty if has_dphy else None,
            ldrubc=ldrubc,
            hd_constants=hd,
            axis=0,
        )
        for key in ("evel", "vvel", "psdiv", "psdvbc", "divdp"):
            assert res[key].dtype == dt
            np.testing.assert_allclose(
                res[key],
                np.asarray(var[key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
                err_msg=f"gpcty {vname}:{key}",
            )
        assert res["omega"].dtype == dt
        assert res["dps_dt"].dtype == dt
        exp_omega = np.asarray(var["vvel"], dtype=np.float64) * np.asarray(
            c["presf"], dtype=np.float64
        )
        exp_dps_dt = -np.asarray(var["psdvbc"], dtype=np.float64)[-1]
        np.testing.assert_allclose(
            res["omega"],
            exp_omega,
            rtol=rtol,
            atol=atol,
            err_msg=f"gpcty {vname}:omega",
        )
        np.testing.assert_allclose(
            res["dps_dt"],
            exp_dps_dt,
            rtol=rtol,
            atol=atol,
            err_msg=f"gpcty {vname}:dps_dt",
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gppwc_and_gptco3_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_hybrid_dynamics_native():
        pytest.skip("compiled fullpos._fullpos_rs hybrid dynamics API not available")
    import fullpos as fp
    import fullpos._fullpos_rs as rs

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-11
    atol = 1e-6 if is_f32 else 1e-12

    c = _load_cases()["gppwc_gptco3"]
    presh = _arr(c["presh"], dt)
    delp = _arr(c["delp"], dt)
    pq = _arr(c["pq"], dt)
    po3 = _arr(c["po3"], dt)

    pwch = fp.diagnose_gppwc(pq, presh=presh, axis=0)
    assert pwch.dtype == dt
    np.testing.assert_allclose(
        pwch, np.asarray(c["pwch"], dtype=np.float64), rtol=rtol, atol=atol
    )

    tco3 = fp.diagnose_gptco3(po3, delp=delp, axis=0)
    assert tco3.dtype == dt
    np.testing.assert_allclose(
        tco3, np.asarray(c["pdtco3"], dtype=np.float64), rtol=rtol, atol=atol
    )

    # Tier 3 O(ncol) StreamingColumnTracerAccumulator parity (GPPWC + GPTCO3)
    nlev, ncol = int(c["klev"]), int(c["ncol"])
    delp_col = np.ascontiguousarray(np.asarray(c["delp"], dtype=np.float64).T)
    pq_col = np.ascontiguousarray(np.asarray(c["pq"], dtype=np.float64).T)
    po3_col = np.ascontiguousarray(np.asarray(c["po3"], dtype=np.float64).T)
    mid = nlev // 2

    acc_q = rs.StreamingColumnTracerAccumulator.delp(ncol, nlev)
    p1 = acc_q.update(0, mid, pq_col[:, :mid], delp_col[:, :mid], emit_pwch=True)
    p2 = acc_q.update(mid, nlev, pq_col[:, mid:], delp_col[:, mid:], emit_pwch=True)
    fin_q = acc_q.finalize()
    assert p1 is not None and p2 is not None
    np.testing.assert_allclose(
        np.concatenate([p1, p2], axis=1).T,
        np.asarray(c["pwch"], dtype=np.float64),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fin_q, np.asarray(c["pwch"], dtype=np.float64)[-1], rtol=1e-11, atol=1e-12
    )

    acc_o3 = rs.StreamingColumnTracerAccumulator.delp(ncol, nlev)
    assert (
        acc_o3.update(0, mid, po3_col[:, :mid], delp_col[:, :mid], emit_pwch=False)
        is None
    )
    assert (
        acc_o3.update(mid, nlev, po3_col[:, mid:], delp_col[:, mid:], emit_pwch=False)
        is None
    )
    fin_o3 = acc_o3.finalize()
    np.testing.assert_allclose(
        fin_o3, np.asarray(c["pdtco3"], dtype=np.float64), rtol=1e-11, atol=1e-12
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gpmasscor_f8_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_gpmasscor_native():
        pytest.skip("compiled fullpos._fullpos_rs gpmasscor API not available")
    import fullpos as fp
    from fullpos.grids import parse_grid

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-4 if is_f32 else 1e-11
    atol = 1e-4 if is_f32 else 1e-11

    mc = _load_cases()["gpmasscor"]
    nlat, nlon = int(mc["nlat"]), int(mc["nlon"])
    grid = parse_grid("F8")
    lnsp_in = _arr(np.asarray(mc["lnsp_in"], dtype=np.float64).reshape(nlat, nlon), dt)
    orog_in = _arr(np.asarray(mc["orog_in"], dtype=np.float64).reshape(nlat, nlon), dt)
    mc_const = fp.MassCorrectionConstants(
        earth_radius_m=float(mc["ra"]),
        r_dry=float(mc["rd"]),
        rcmslp0=float(mc["rcmslp0"]),
        rtsur_k=float(mc["rtsur"]),
    )

    ps_in_f64 = np.exp(np.asarray(mc["lnsp_in"], dtype=np.float64).reshape(nlat, nlon))
    rms_ps_in_f64 = float(np.sqrt(np.mean(ps_in_f64**2)))
    _, gauss_w = np.polynomial.legendre.leggauss(nlat)
    area_w = (gauss_w[:, None] / (2.0 * nlon)) * np.ones((1, nlon), dtype=np.float64)
    exp_mass_current = float(mc["pgmass0"])
    exp_mass_target = float(mc["pgmassi"])
    exp_dm = exp_mass_current - exp_mass_target
    exp_dm_ratio_pct = 100.0 * exp_dm / exp_mass_target

    for mode_name in ("proportional", "weighted"):
        gold = mc["modes"][mode_name]
        lnsp_gold = np.asarray(gold["lnsp_out"], dtype=np.float64).reshape(nlat, nlon)
        ps_gold = np.exp(lnsp_gold)
        delta_gold = ps_gold - ps_in_f64
        exp_max_diff_pct = 100.0 * float(np.max(np.abs(delta_gold))) / rms_ps_in_f64
        exp_rms_diff_pct = (
            100.0 * float(np.sqrt(np.mean(delta_gold**2))) / rms_ps_in_f64
        )
        res = fp.diagnose_gpmasscor(
            lnsp_in,
            grid=grid,
            orog=orog_in if mode_name == "weighted" else None,
            mass_target=exp_mass_target,
            mass_current=exp_mass_current,
            mode=mode_name,
            ntrunc=int(mc["trunc"]),
            constants=mc_const,
            axis=(-2, -1),
        )
        assert res["lnsp_corrected"].dtype == dt
        assert res["ps_corrected"].dtype == dt
        assert res["delta_ps"].dtype == dt
        np.testing.assert_allclose(
            res["lnsp_corrected"],
            lnsp_gold,
            rtol=rtol,
            atol=atol,
            err_msg=f"gpmasscor {mode_name}:lnsp_corrected",
        )
        np.testing.assert_allclose(
            res["ps_corrected"],
            ps_gold,
            rtol=rtol,
            atol=10.0 if is_f32 else atol,
            err_msg=f"gpmasscor {mode_name}:ps_corrected",
        )
        np.testing.assert_allclose(
            res["delta_ps"],
            delta_gold,
            rtol=5e-4 if is_f32 else 1e-8,
            atol=5e-2 if is_f32 else 1e-6,
            err_msg=f"gpmasscor {mode_name}:delta_ps",
        )
        np.testing.assert_allclose(
            res["mass_current"], exp_mass_current, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res["mass_target"], exp_mass_target, rtol=1e-12, atol=1e-12
        )
        if not is_f32:
            np.testing.assert_allclose(res["dm"], exp_dm, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(
                res["dm_ratio_pct"], exp_dm_ratio_pct, rtol=1e-11, atol=1e-11
            )
            np.testing.assert_allclose(
                res["max_diff_pct"], exp_max_diff_pct, rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                res["rms_diff_pct"], exp_rms_diff_pct, rtol=1e-10, atol=1e-10
            )
        else:
            np.testing.assert_allclose(res["dm"], exp_dm, rtol=1e-4, atol=1e-2)
            np.testing.assert_allclose(
                res["dm_ratio_pct"], exp_dm_ratio_pct, rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(
                res["max_diff_pct"], exp_max_diff_pct, rtol=5e-4, atol=5e-4
            )
            np.testing.assert_allclose(
                res["rms_diff_pct"], exp_rms_diff_pct, rtol=5e-4, atol=5e-4
            )

        if mode_name == "proportional":
            assert "weights" not in res
        else:
            assert "weights" in res
            assert res["weights"].dtype == dt
            assert np.all(res["weights"] >= 0.0)
            w_mean = float(
                np.sum(area_w * np.asarray(res["weights"], dtype=np.float64))
            )
            assert w_mean > 0.0
            lam = float(res["dm"]) / w_mean
            np.testing.assert_allclose(
                res["delta_ps"],
                -lam * np.asarray(res["weights"], dtype=np.float64),
                rtol=1e-5 if is_f32 else 1e-12,
                atol=1e-3 if is_f32 else 1e-10,
                err_msg=f"gpmasscor {mode_name}:weights",
            )

    if not is_f32:
        res_auto_mc = fp.diagnose_gpmasscor(
            lnsp_in,
            grid=grid,
            orog=orog_in,
            mass_target=exp_mass_target,
            mode="weighted",
            ntrunc=int(mc["trunc"]),
            constants=mc_const,
            axis=(-2, -1),
        )
        np.testing.assert_allclose(
            res_auto_mc["mass_current"],
            float(mc["modes"]["weighted"]["ps_mean_before"]),
            rtol=1e-12,
            atol=1e-10,
        )


def test_golden_hybrid_dynamics_xarray_chunked_parity() -> None:
    if not (_has_hybrid_dynamics_native() and _has_gpmasscor_native()):
        pytest.skip(
            "compiled fullpos._fullpos_rs hybrid dynamics / gpmasscor API not available"
        )
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp
    from fullpos.grids import parse_grid

    cases = _load_cases()
    top_p = float(cases["constants"]["toppres"])

    c_cty = cases["gpcty"]
    ak = np.asarray(c_cty["vah"], dtype=np.float64)
    bk = np.asarray(c_cty["vbh"], dtype=np.float64)
    hd = fp.HybridDynamicsConstants(top_pressure_pa=top_p, ndlnpr=0)
    col_chunks = {"column": 2}
    dims_full = ("level", "column")
    dims_sfc = ("column",)
    cty_res = fp.diagnose_gpcty(
        xr.DataArray(np.asarray(c_cty["pu"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(c_cty["pv"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(c_cty["pd"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(c_cty["pspl"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        xr.DataArray(np.asarray(c_cty["pspm"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        ak=ak,
        bk=bk,
        ps=xr.DataArray(np.asarray(c_cty["ps"], dtype=np.float64), dims=dims_sfc).chunk(
            col_chunks
        ),
        pevt=xr.DataArray(
            np.asarray(c_cty["pevt"], dtype=np.float64), dims=dims_sfc
        ).chunk(col_chunks),
        ldrubc=True,
        hd_constants=hd,
        vertical_dim="level",
        half_level_dim="half_level",
        chunks=col_chunks,
    )
    assert hasattr(cty_res["evel"].data, "__dask_graph__")
    gold_rubc = c_cty["variants"]["nonzero_rubc_pevt"]
    for key in ("evel", "vvel", "psdiv", "psdvbc", "divdp"):
        np.testing.assert_allclose(
            cty_res[key].compute().values,
            np.asarray(gold_rubc[key], dtype=np.float64),
            rtol=1e-11,
            atol=1e-12,
        )
    exp_omega = np.asarray(gold_rubc["vvel"], dtype=np.float64) * np.asarray(
        c_cty["presf"], dtype=np.float64
    )
    exp_dps_dt = -np.asarray(gold_rubc["psdvbc"], dtype=np.float64)[-1]
    np.testing.assert_allclose(
        cty_res["omega"].compute().values,
        exp_omega,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cty_res["dps_dt"].compute().values,
        exp_dps_dt,
        rtol=1e-11,
        atol=1e-12,
    )

    c_pwc = cases["gppwc_gptco3"]
    pwch_da = fp.diagnose_gppwc(
        xr.DataArray(np.asarray(c_pwc["pq"], dtype=np.float64), dims=dims_full).chunk(
            col_chunks
        ),
        presh=xr.DataArray(
            np.asarray(c_pwc["presh"], dtype=np.float64), dims=("half_level", "column")
        ).chunk(col_chunks),
        vertical_dim="level",
        half_level_dim="half_level",
        chunks=col_chunks,
    )
    assert hasattr(pwch_da.data, "__dask_graph__")
    np.testing.assert_allclose(
        pwch_da.compute().values,
        np.asarray(c_pwc["pwch"], dtype=np.float64),
        rtol=1e-11,
        atol=1e-12,
    )

    mc = cases["gpmasscor"]
    nlat, nlon = int(mc["nlat"]), int(mc["nlon"])
    grid = parse_grid("F8")
    lnsp_da = xr.DataArray(
        np.asarray(mc["lnsp_in"], dtype=np.float64).reshape(1, nlat, nlon),
        dims=("time", "lat", "lon"),
    ).chunk({"time": 1})
    orog_da = xr.DataArray(
        np.asarray(mc["orog_in"], dtype=np.float64).reshape(nlat, nlon),
        dims=("lat", "lon"),
    )
    mc_res = fp.diagnose_gpmasscor(
        lnsp_da,
        grid=grid,
        orog=orog_da,
        mass_target=float(mc["pgmassi"]),
        mass_current=float(mc["pgmass0"]),
        mode="weighted",
        ntrunc=int(mc["trunc"]),
        axis=(-2, -1),
    )
    w_gold_lnsp = np.asarray(
        mc["modes"]["weighted"]["lnsp_out"], dtype=np.float64
    ).reshape(nlat, nlon)
    w_gold_ps = np.exp(w_gold_lnsp)
    ps_in_mc = np.exp(np.asarray(mc["lnsp_in"], dtype=np.float64).reshape(nlat, nlon))
    w_gold_delta = w_gold_ps - ps_in_mc
    rms_ps_mc = float(np.sqrt(np.mean(ps_in_mc**2)))
    _, gauss_w_mc = np.polynomial.legendre.leggauss(nlat)
    area_w_mc = (gauss_w_mc[:, None] / (2.0 * nlon)) * np.ones(
        (1, nlon), dtype=np.float64
    )
    exp_mc_cur = float(mc["pgmass0"])
    exp_mc_tgt = float(mc["pgmassi"])
    exp_mc_dm = exp_mc_cur - exp_mc_tgt
    for key in (
        "lnsp_corrected",
        "ps_corrected",
        "delta_ps",
        "weights",
        "mass_current",
        "mass_target",
        "dm",
        "dm_ratio_pct",
        "max_diff_pct",
        "rms_diff_pct",
    ):
        assert hasattr(mc_res[key].data, "__dask_graph__")
    np.testing.assert_allclose(
        mc_res["lnsp_corrected"].compute().values[0],
        w_gold_lnsp,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        mc_res["ps_corrected"].compute().values[0], w_gold_ps, rtol=1e-11, atol=1e-11
    )
    w_delta_got = mc_res["delta_ps"].compute().values[0]
    w_weights_got = mc_res["weights"].compute().values[0]
    np.testing.assert_allclose(w_delta_got, w_gold_delta, rtol=1e-8, atol=1e-6)
    assert np.all(w_weights_got >= 0.0)
    lam_mc = exp_mc_dm / float(np.sum(area_w_mc * w_weights_got))
    np.testing.assert_allclose(
        w_delta_got, -lam_mc * w_weights_got, rtol=1e-12, atol=1e-10
    )
    np.testing.assert_allclose(
        mc_res["mass_current"].compute().values[0], exp_mc_cur, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        mc_res["mass_target"].compute().values[0], exp_mc_tgt, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        mc_res["dm"].compute().values[0], exp_mc_dm, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        mc_res["dm_ratio_pct"].compute().values[0],
        100.0 * exp_mc_dm / exp_mc_tgt,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        mc_res["max_diff_pct"].compute().values[0],
        100.0 * float(np.max(np.abs(w_gold_delta))) / rms_ps_mc,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        mc_res["rms_diff_pct"].compute().values[0],
        100.0 * float(np.sqrt(np.mean(w_gold_delta**2))) / rms_ps_mc,
        rtol=1e-10,
        atol=1e-10,
    )

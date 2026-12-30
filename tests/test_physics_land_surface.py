"""Unit, Golden CY50R1 parity, Xarray/Dask, constants, and edge-case tests for Issue #177."""

from __future__ import annotations

import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from tools.golden_reference import load_golden_fixture


def _has_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return hasattr(rs, "physics_diagnose_surface_kinematic_fluxes")


pytestmark = pytest.mark.skipif(
    not _has_native(),
    reason="compiled fullpos._fullpos_rs extension with CY50R1 land_surface not available",
)

GOLDEN_PATH = (
    pathlib.Path(__file__).resolve().parent
    / "fixtures"
    / "golden"
    / "openifs_cy50r1_land_surface_v1.json"
)


def _golden() -> dict:
    return load_golden_fixture(GOLDEN_PATH)["cases"]


def test_land_surface_lazy_imports_and_public_exports() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "import fullpos.api as fp_api\n"
        "import fullpos.physics as fp_phys\n"
        "for sym in (\n"
        "    'LandSurfaceConstants', 'LandSurfaceConstantsLike',\n"
        "    'diagnose_surface_kinematic_fluxes', 'diagnose_skin_conductivity',\n"
        "    'diagnose_surface_energy_balance', 'diagnose_surface_canopy_resistance',\n"
        "    'diagnose_surface_evap_partition', 'diagnose_urban_canyon_albedo',\n"
        "    'diagnose_surface_gust',\n"
        "):\n"
        "    assert sym in fullpos.__all__, f'fullpos: {sym}'\n"
        "    assert sym in fp_api.__all__, f'api: {sym}'\n"
        "    assert sym in fp_phys.__all__, f'physics: {sym}'\n"
        "blocked = [m for m in ('numpy', 'xarray', 'dask', 'fullpos._fullpos_rs') if m in sys.modules]\n"
        "assert not blocked, f'Unexpected eager imports: {blocked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_land_surface_constants_lifecycle_and_validation() -> None:
    from fullpos.physics import LandSurfaceConstants

    lc = LandSurfaceConstants()
    assert lc.is_default
    assert lc.overrides() == {}
    assert lc.kappa == pytest.approx(0.4)
    assert lc.rsigma == pytest.approx(5.6705085385054356e-8)
    assert lc.rurbtc == pytest.approx(35.0)
    assert lc.rugn == pytest.approx(7.2)
    assert repr(lc) == "LandSurfaceConstants()"

    custom = lc.replace(kappa=0.41, rclu=75.0, urban_wall_albedo=0.35)
    assert not custom.is_default
    assert custom.overrides() == {
        "kappa": 0.41,
        "rclu": 75.0,
        "urban_wall_albedo": 0.35,
    }
    assert LandSurfaceConstants.from_mapping(custom.to_dict()) == custom
    assert pickle.loads(pickle.dumps(custom)) == custom
    assert "kappa=0.41" in repr(custom)

    for bad in (
        {"kappa": 0.0},
        {"rsigma": -1.0},
        {"urban_wall_albedo": 1.2},
        {"urban_sky_scatter_frac": -0.1},
        {"rwcap": 0.17},
        {"rtf1": 272.16},
        {"rvtmp2": -0.5},
        {"kappa": float("nan")},
        {"unknown_field": 1.0},
    ):
        with pytest.raises((ValueError, TypeError)):
            LandSurfaceConstants.from_mapping(bad)


def test_golden_cy50r1_vsflx() -> None:
    from fullpos.physics import LandSurfaceConstants, diagnose_surface_kinematic_fluxes

    case = _golden()["vsflx"]
    g = case["golden"]
    res = diagnose_surface_kinematic_fluxes(
        np.asarray(case["u"], dtype=np.float64),
        np.asarray(case["v"], dtype=np.float64),
        np.asarray(case["t"], dtype=np.float64),
        np.asarray(case["q"], dtype=np.float64),
        np.asarray(case["ps"], dtype=np.float64),
        np.asarray(case["cptgz_lev"], dtype=np.float64),
        np.asarray(case["cpts"], dtype=np.float64),
        np.asarray(case["qs"], dtype=np.float64),
        np.asarray(case["cfm"], dtype=np.float64),
        np.asarray(case["cfh"], dtype=np.float64),
        np.asarray(case["cfq"], dtype=np.float64),
        np.asarray(case["cair"], dtype=np.float64),
        np.asarray(case["csat"], dtype=np.float64),
        u_curr=np.asarray(case["u_curr"], dtype=np.float64),
        v_curr=np.asarray(case["v_curr"], dtype=np.float64),
        dt=case["dt"],
        rvdifts=case["rvdifts"],
    )
    for k in ("kmfl", "khfl", "kqfl"):
        np.testing.assert_allclose(res[k], np.asarray(g[k]), rtol=1e-11, atol=1e-12)

    res_cust = diagnose_surface_kinematic_fluxes(
        np.asarray(case["u"]),
        np.asarray(case["v"]),
        np.asarray(case["t"]),
        np.asarray(case["q"]),
        np.asarray(case["ps"]),
        np.asarray(case["cptgz_lev"]),
        np.asarray(case["cpts"]),
        np.asarray(case["qs"]),
        np.asarray(case["cfm"]),
        np.asarray(case["cfh"]),
        np.asarray(case["cfq"]),
        np.asarray(case["cair"]),
        np.asarray(case["csat"]),
        land_constants=LandSurfaceConstants(rvtmp2=0.85),
    )
    assert not np.allclose(res_cust["khfl"], res["khfl"], rtol=1e-3, atol=0.0)


def test_golden_cy50r1_vlamsk() -> None:
    from fullpos.physics import LandSurfaceConstants, diagnose_skin_conductivity

    case = _golden()["vlamsk"]
    tskm1m = np.asarray(case["tskm1m"], dtype=np.float64)
    tsrf = np.asarray(case["tsrf"], dtype=np.float64)
    snm_top = np.asarray(case["snm_top"], dtype=np.float64)
    rsn_top = np.asarray(case["rsn_top"], dtype=np.float64)
    wsa_top = np.asarray(case["wsa_top"], dtype=np.float64)
    ldsice = np.asarray(case["ldsice"], dtype=bool)
    ktvl = np.asarray(case["ktvl"], dtype=np.uint8)
    ktvh = np.asarray(case["ktvh"], dtype=np.uint8)
    ksoty = np.asarray(case["ksoty"], dtype=np.uint8)

    for label in ("modern", "legacy"):
        spec = case["golden"][label]
        out = diagnose_skin_conductivity(
            tskm1m,
            tsrf,
            snm_top,
            rsn_top,
            ldsice,
            ktvl,
            ktvh,
            wsa_top=wsa_top,
            ksoty=ksoty,
            dt=case["dt"],
            lsicoup=spec["lsicoup"],
            leskti5=spec["leskti5"],
            leskti8=spec["leskti8"],
            axis=0,
        )
        np.testing.assert_allclose(
            out, np.asarray(spec["lamsk"]), rtol=1e-11, atol=1e-12
        )

    out_cust = diagnose_skin_conductivity(
        tskm1m,
        tsrf,
        snm_top,
        rsn_top,
        ldsice,
        ktvl,
        ktvh,
        wsa_top=wsa_top,
        ksoty=ksoty,
        land_constants=LandSurfaceConstants(rurbtc=52.0),
        axis=0,
    )
    assert np.allclose(out_cust[9, :], 52.0)


def test_golden_cy50r1_surfseb_ctl() -> None:
    from fullpos.physics import diagnose_surface_energy_balance

    case = _golden()["surfseb_ctl"]
    for label in ("rad_false", "rad_true"):
        spec = case["golden"][label]
        res = diagnose_surface_energy_balance(
            np.asarray(case["sskm1m"], dtype=np.float64),
            np.asarray(case["tskm1m"], dtype=np.float64),
            np.asarray(case["qskm1m"], dtype=np.float64),
            np.asarray(case["dqsdt"], dtype=np.float64),
            np.asarray(case["rhochu"], dtype=np.float64),
            np.asarray(case["rhocqu"], dtype=np.float64),
            np.asarray(case["alphal"], dtype=np.float64),
            np.asarray(case["alphas"], dtype=np.float64),
            np.asarray(case["ssrfl"], dtype=np.float64),
            np.asarray(case["frti"], dtype=np.float64),
            np.asarray(case["tsrf"], dtype=np.float64),
            np.asarray(case["lamsk"], dtype=np.float64),
            np.asarray(case["slrfl"], dtype=np.float64),
            np.asarray(case["tskrad"], dtype=np.float64),
            np.asarray(case["emis"], dtype=np.float64),
            np.asarray(case["asl"], dtype=np.float64),
            np.asarray(case["bsl"], dtype=np.float64),
            np.asarray(case["aql"], dtype=np.float64),
            np.asarray(case["bql"], dtype=np.float64),
            hlice=np.asarray(case["hlice"], dtype=np.float64),
            lelwdd=spec["lelwdd"],
            lelwtl=spec["lelwtl"],
            axis=0,
        )
        for key in ("js", "jq", "ssk", "tsk", "ssh", "slh", "str", "g0", "sl", "ql"):
            np.testing.assert_allclose(
                res[key], np.asarray(spec[key]), rtol=1e-11, atol=1e-12
            )


def test_golden_cy50r1_vsurf() -> None:
    from fullpos.physics import diagnose_surface_canopy_resistance

    case = _golden()["vsurf"]
    seed = case["seed_resistances"]
    wsa_m1m = np.asarray(case["wsa_m1m"], dtype=np.float64)
    tsa_m1m = np.asarray(case["tsa_m1m"], dtype=np.float64)
    t_lev = np.asarray(case["t_lev"], dtype=np.float64)
    q_lev = np.asarray(case["q_lev"], dtype=np.float64)
    p_surf = np.asarray(case["p_surf"], dtype=np.float64)
    tsk_m1m = np.asarray(case["tsk_m1m"], dtype=np.float64)
    srfd = np.asarray(case["srfd"], dtype=np.float64)
    raq = np.asarray(case["raq"], dtype=np.float64)
    plail = np.asarray(case["plail"], dtype=np.float64)
    plaih = np.asarray(case["plaih"], dtype=np.float64)
    frti_7 = np.asarray(case["frti_7"], dtype=np.float64)
    frti_8 = np.asarray(case["frti_8"], dtype=np.float64)
    frti_9 = np.asarray(case["frti_9"], dtype=np.float64)
    ktvl = np.asarray(case["ktvl"], dtype=np.uint8)
    ktvh = np.asarray(case["ktvh"], dtype=np.uint8)
    ksoty = np.asarray(case["ksoty"], dtype=np.uint8)

    for label, spec in case["golden"].items():
        if spec["tile"] == 4:
            res = diagnose_surface_canopy_resistance(
                wsa_m1m,
                tsa_m1m,
                t_lev,
                q_lev,
                p_surf,
                tsk_m1m,
                srfd,
                raq,
                plail,
                plaih,
                frti_7,
                frti_8,
                frti_9,
                ktvl,
                ktvh,
                ksoty,
                tile=spec["tile"],
                leocsa=spec["leocsa"],
                levgen=spec["levgen"],
                leurban=spec["leurban"],
                axis=0,
            )
        else:
            res = diagnose_surface_canopy_resistance(
                wsa_m1m,
                tsa_m1m,
                t_lev,
                q_lev,
                p_surf,
                tsk_m1m,
                srfd,
                raq,
                plail,
                plaih,
                frti_7,
                frti_8,
                frti_9,
                ktvl,
                ktvh,
                ksoty,
                tile=spec["tile"],
                leocsa=spec["leocsa"],
                levgen=spec["levgen"],
                leurban=spec["leurban"],
                wetb_in=np.asarray(seed["wetb"], dtype=np.float64),
                wetl_in=np.asarray(seed["wetl"], dtype=np.float64),
                wetlu_in=np.asarray(seed["wetlu"], dtype=np.float64),
                weth_in=np.asarray(seed["weth"], dtype=np.float64),
                weths_in=np.asarray(seed["weths"], dtype=np.float64),
                axis=0,
            )
        for key in (
            "qs",
            "dqs_dt",
            "qsam",
            "cpts",
            "wetb",
            "wetl",
            "wetlu",
            "weth",
            "weths",
        ):
            np.testing.assert_allclose(
                res[key],
                np.asarray(spec[key]),
                rtol=1e-11,
                atol=1e-12,
                err_msg=f"{label}:{key}",
            )


def test_golden_cy50r1_vevap() -> None:
    from fullpos.physics import diagnose_surface_evap_partition

    case = _golden()["vevap"]
    for spec in case["golden"].values():
        res = diagnose_surface_evap_partition(
            np.asarray(case["wlmx"], dtype=np.float64),
            np.asarray(case["t_lev"], dtype=np.float64),
            np.asarray(case["q_lev"], dtype=np.float64),
            np.asarray(case["p_surf"], dtype=np.float64),
            np.asarray(case["tsk_m1m"], dtype=np.float64),
            np.asarray(case["tsa_m1m"], dtype=np.float64),
            np.asarray(case["qs"], dtype=np.float64),
            np.asarray(case["cfq"], dtype=np.float64),
            np.asarray(case["wetb"], dtype=np.float64),
            np.asarray(case["wetl"], dtype=np.float64),
            np.asarray(case["wetlu"], dtype=np.float64),
            np.asarray(case["weth"], dtype=np.float64),
            np.asarray(case["weths"], dtype=np.float64),
            tile=spec["tile"],
            dt=case["dt"],
        )
        for key in ("cpts", "csat", "cair", "cptsu", "csatu", "cairu", "csnw"):
            np.testing.assert_allclose(
                res[key], np.asarray(spec[key]), rtol=1e-11, atol=1e-12
            )


def test_golden_cy50r1_canalb_and_sppgust_alignment() -> None:
    from fullpos import diagnose_wind_gust
    from fullpos.physics import (
        LandSurfaceConstants,
        diagnose_surface_gust,
        diagnose_urban_canyon_albedo,
    )

    canalb_case = _golden()["canalb"]
    mu0 = np.asarray(canalb_case["mu0"], dtype=np.float64)
    alb = diagnose_urban_canyon_albedo(mu0)
    np.testing.assert_allclose(
        alb, np.asarray(canalb_case["golden"]["canalb"]), rtol=1e-11, atol=1e-12
    )
    alb_cust = diagnose_urban_canyon_albedo(
        mu0, land_constants=LandSurfaceConstants(urban_wall_albedo=0.35)
    )
    assert not np.allclose(alb_cust, alb, rtol=1e-4, atol=0.0)

    gust_case = _golden()["sppgust"]
    z0m = np.asarray(gust_case["z0m"], dtype=np.float64)
    buom = np.asarray(gust_case["buom"], dtype=np.float64)
    ustar = np.asarray(gust_case["ustar"], dtype=np.float64)
    u10m = np.asarray(gust_case["u10m"], dtype=np.float64)
    v10m = np.asarray(gust_case["v10m"], dtype=np.float64)
    gust = diagnose_surface_gust(z0m, buom, ustar, u10m, v10m)
    np.testing.assert_allclose(
        gust, np.asarray(gust_case["golden"]["gust"]), rtol=1e-11, atol=1e-12
    )

    # Cross-check exact alignment with fullpos-vertical::weather::diagnose_wind_gust
    # (for regimes inside diagnose_wind_gust's zeta in [-1000, 1000] clamp)
    lc = LandSurfaceConstants()
    obukhov = np.where(
        buom[:4] == 0.0,
        0.0,
        -(ustar[:4] ** 3) / np.where(buom[:4] == 0.0, 1.0, lc.kappa * buom[:4]),
    )
    vertical_gust = diagnose_wind_gust(
        u10m[:4],
        v10m[:4],
        u_star=ustar[:4],
        obukhov_length=obukhov,
        c_ugn=lc.rugn,
        pbl_height=lc.pbl_height_m,
        convective_precip=None,
    )
    np.testing.assert_allclose(gust[:4], vertical_gust, rtol=1e-14, atol=1e-14)


def test_f32_nan_zero_length_noncontiguous_xarray_dask_and_errors() -> None:
    from fullpos.physics import (
        diagnose_skin_conductivity,
        diagnose_surface_canopy_resistance,
        diagnose_surface_energy_balance,
        diagnose_surface_evap_partition,
        diagnose_surface_gust,
        diagnose_surface_kinematic_fluxes,
        diagnose_urban_canyon_albedo,
    )

    dask_da = pytest.importorskip("dask.array")

    cases = _golden()
    c_alb = np.asarray(cases["canalb"]["mu0"], dtype=np.float32)
    alb32 = diagnose_urban_canyon_albedo(c_alb)
    assert alb32.dtype == np.float32
    np.testing.assert_allclose(
        alb32,
        np.asarray(cases["canalb"]["golden"]["canalb"], dtype=np.float32),
        rtol=1e-5,
        atol=1e-6,
    )

    # Zero-length and NaN propagation
    empty = np.empty((0,), dtype=np.float64)
    assert diagnose_urban_canyon_albedo(empty).shape == (0,)
    assert diagnose_surface_gust(empty, empty, empty, empty, empty).shape == (0,)
    assert diagnose_surface_kinematic_fluxes(*([empty] * 13))["kmfl"].shape == (0,)
    assert diagnose_surface_evap_partition(*([empty] * 13))["csat"].shape == (0,)

    nan_alb = diagnose_urban_canyon_albedo(
        np.array([0.0, 0.5, np.nan, -0.01, -0.5, -0.95])
    )
    assert np.isfinite(nan_alb[0]) and np.isfinite(nan_alb[1])
    assert np.all(np.isnan(nan_alb[2:]))

    vs_case = cases["vsurf"]
    hstr_nan = np.full(vs_case["ncol"], 0.03, dtype=np.float64)
    hstr_nan[1] = np.nan
    nan_vsurf = diagnose_surface_canopy_resistance(
        np.asarray(vs_case["wsa_m1m"], dtype=np.float64),
        np.asarray(vs_case["tsa_m1m"], dtype=np.float64),
        np.asarray(vs_case["t_lev"], dtype=np.float64),
        np.asarray(vs_case["q_lev"], dtype=np.float64),
        np.asarray(vs_case["p_surf"], dtype=np.float64),
        np.asarray(vs_case["tsk_m1m"], dtype=np.float64),
        np.asarray(vs_case["srfd"], dtype=np.float64),
        np.asarray(vs_case["raq"], dtype=np.float64),
        np.asarray(vs_case["plail"], dtype=np.float64),
        np.asarray(vs_case["plaih"], dtype=np.float64),
        np.asarray(vs_case["frti_7"], dtype=np.float64),
        np.asarray(vs_case["frti_8"], dtype=np.float64),
        np.asarray(vs_case["frti_9"], dtype=np.float64),
        np.asarray(vs_case["ktvl"], dtype=np.uint8),
        np.asarray(vs_case["ktvh"], dtype=np.uint8),
        np.asarray(vs_case["ksoty"], dtype=np.uint8),
        rvhstrl=hstr_nan,
        axis=0,
    )
    assert np.isfinite(nan_vsurf["wetl"][0]) and np.isnan(nan_vsurf["wetl"][1])

    flx_case = cases["vsflx"]
    flx_da = diagnose_surface_kinematic_fluxes(
        xr.DataArray(np.asarray(flx_case["u"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["v"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["t"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["q"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["ps"], dtype=np.float64), dims=("col",)),
        xr.DataArray(
            np.asarray(flx_case["cptgz_lev"], dtype=np.float64), dims=("col",)
        ),
        xr.DataArray(np.asarray(flx_case["cpts"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["qs"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["cfm"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["cfh"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["cfq"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["cair"], dtype=np.float64), dims=("col",)),
        xr.DataArray(np.asarray(flx_case["csat"], dtype=np.float64), dims=("col",)),
    )
    assert flx_da["kmfl"].attrs["units"] == "m2 s-2"
    assert flx_da["khfl"].attrs["units"] == "K m s-1"
    assert flx_da["kqfl"].attrs["units"] == "kg kg-1 m s-1"
    nan_gust = diagnose_surface_gust(
        np.array([0.05, 0.05]),
        np.array([0.002, 0.0]),
        np.array([0.3, 0.0]),
        np.array([4.0, 2.0]),
        np.array([3.0, 1.0]),
    )
    assert np.isfinite(nan_gust[0]) and np.isnan(nan_gust[1])

    # Non-contiguous 2D slices + Xarray + lazy Dask for pointwise operators
    mu0_2d = np.linspace(0.05, 0.95, 12).reshape(3, 4)[:, ::2]
    assert not mu0_2d.flags.c_contiguous
    da_mu0 = xr.DataArray(
        dask_da.from_array(mu0_2d, chunks=(2, 1)),
        dims=("lat", "lon"),
        coords={"lat": [10.0, 20.0, 30.0], "lon": [100.0, 110.0]},
    )
    da_alb = diagnose_urban_canyon_albedo(da_mu0)
    assert da_alb.chunks is not None
    comp = da_alb.compute()
    assert comp.dims == ("lat", "lon")
    assert comp.attrs["units"] == "1"
    assert "diagnose_urban_canyon_albedo" in comp.attrs["history"]
    np.testing.assert_allclose(
        comp.values, diagnose_urban_canyon_albedo(mu0_2d), rtol=1e-14
    )

    # Xarray + Dask for column-tiled operators (vlamsk, surfseb_ctl, vsurf)
    vl = cases["vlamsk"]
    tskm1m_da = xr.DataArray(
        dask_da.from_array(np.asarray(vl["tskm1m"], dtype=np.float64), chunks=(10, 2)),
        dims=("tile", "col"),
        coords={"tile": np.arange(1, 11), "col": np.arange(4)},
    )
    tsrf_da = xr.DataArray(
        np.asarray(vl["tsrf"], dtype=np.float64), dims=("tile", "col")
    )
    da_lamsk = diagnose_skin_conductivity(
        tskm1m_da,
        tsrf_da,
        snm_top=xr.DataArray(
            np.asarray(vl["snm_top"], dtype=np.float64), dims=("col",)
        ),
        rsn_top=xr.DataArray(
            np.asarray(vl["rsn_top"], dtype=np.float64), dims=("col",)
        ),
        ldsice=xr.DataArray(np.asarray(vl["ldsice"], dtype=bool), dims=("col",)),
        ktvl=xr.DataArray(np.asarray(vl["ktvl"], dtype=np.uint8), dims=("col",)),
        ktvh=xr.DataArray(np.asarray(vl["ktvh"], dtype=np.uint8), dims=("col",)),
        wsa_top=xr.DataArray(
            np.asarray(vl["wsa_top"], dtype=np.float64), dims=("col",)
        ),
        ksoty=xr.DataArray(np.asarray(vl["ksoty"], dtype=np.uint8), dims=("col",)),
        lsicoup=True,
        leskti5=True,
        leskti8=True,
    )
    assert da_lamsk.chunks is not None
    np.testing.assert_allclose(
        da_lamsk.compute().values,
        np.asarray(vl["golden"]["modern"]["lamsk"]),
        rtol=1e-11,
        atol=1e-12,
    )

    # Xarray for surfseb_ctl + vsurf
    seb = cases["surfseb_ctl"]
    seb_da = diagnose_surface_energy_balance(
        xr.DataArray(np.asarray(seb["sskm1m"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["tskm1m"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["qskm1m"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["dqsdt"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["rhochu"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["rhocqu"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["alphal"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["alphas"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["ssrfl"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["frti"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["tsrf"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["lamsk"]), dims=("tile", "col")),
        xr.DataArray(np.asarray(seb["slrfl"]), dims=("col",)),
        xr.DataArray(np.asarray(seb["tskrad"]), dims=("col",)),
        xr.DataArray(np.asarray(seb["emis"]), dims=("col",)),
        xr.DataArray(np.asarray(seb["asl"]), dims=("col",)),
        xr.DataArray(np.asarray(seb["bsl"]), dims=("col",)),
        xr.DataArray(np.asarray(seb["aql"]), dims=("col",)),
        xr.DataArray(np.asarray(seb["bql"]), dims=("col",)),
        hlice=xr.DataArray(np.asarray(seb["hlice"]), dims=("col",)),
    )
    assert isinstance(seb_da["sl"], xr.DataArray) and seb_da["sl"].dims == ("col",)

    vs = cases["vsurf"]
    vs_da = diagnose_surface_canopy_resistance(
        xr.DataArray(np.asarray(vs["wsa_m1m"]), dims=("soil_level", "col")),
        xr.DataArray(np.asarray(vs["tsa_m1m"]), dims=("soil_level", "col")),
        xr.DataArray(np.asarray(vs["t_lev"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["q_lev"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["p_surf"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["tsk_m1m"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["srfd"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["raq"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["plail"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["plaih"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["frti_7"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["frti_8"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["frti_9"]), dims=("col",)),
        xr.DataArray(np.asarray(vs["ktvl"], dtype=np.uint8), dims=("col",)),
        xr.DataArray(np.asarray(vs["ktvh"], dtype=np.uint8), dims=("col",)),
        xr.DataArray(np.asarray(vs["ksoty"], dtype=np.uint8), dims=("col",)),
        soil_depths=[0.07, 0.21, 0.72, 1.89],
    )
    np.testing.assert_allclose(
        vs_da["wetl"].values,
        np.asarray(vs["golden"]["tile4_levgen"]["wetl"]),
        rtol=1e-11,
        atol=1e-12,
    )

    # Invalid argument rejections
    one = np.array([1.0])
    with pytest.raises(ValueError):
        diagnose_surface_kinematic_fluxes(*([one] * 13), dt=0.0)
    with pytest.raises(ValueError):
        diagnose_surface_kinematic_fluxes(*([one] * 13), rvdifts=-1.0)
    with pytest.raises(ValueError):
        diagnose_surface_evap_partition(*([one] * 13), tile=11)
    with pytest.raises(TypeError):
        diagnose_surface_evap_partition(*([one] * 13), tile=True)
    with pytest.raises(ValueError):
        diagnose_surface_canopy_resistance(
            np.asarray(vs["wsa_m1m"]),
            np.asarray(vs["tsa_m1m"]),
            np.asarray(vs["t_lev"]),
            np.asarray(vs["q_lev"]),
            np.asarray(vs["p_surf"]),
            np.asarray(vs["tsk_m1m"]),
            np.asarray(vs["srfd"]),
            np.asarray(vs["raq"]),
            np.asarray(vs["plail"]),
            np.asarray(vs["plaih"]),
            np.asarray(vs["frti_7"]),
            np.asarray(vs["frti_8"]),
            np.asarray(vs["frti_9"]),
            np.asarray(vs["ktvl"], dtype=np.uint8),
            np.asarray(vs["ktvh"], dtype=np.uint8),
            np.asarray(vs["ksoty"], dtype=np.uint8),
            soil_depths=[0.07, -0.2, 0.72, 1.89],
            axis=0,
        )

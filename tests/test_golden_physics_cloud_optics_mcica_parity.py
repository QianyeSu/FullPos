"""Golden, xarray, Dask, NaN, and constants tests for Issue #181 cloud optics, visibility, precip, and McICA."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos.physics as fp_phys
from fullpos import (
    Acraneb2CloudOpticsConstants,
    AcranebCloudOpticsConstants,
    McicaConstants,
    MeteoFrancePrecipConstants,
    MeteoFranceVisibilityConstants,
    ResourceBudget,
    diagnose_ac_cloud_model,
    diagnose_ac_cloud_model2,
    diagnose_dprecips_xfu,
    diagnose_hydrometeor_visibility,
    diagnose_mcica_clouds,
    diagnose_mcica_generator,
    tabulate_mcica_xcw,
)

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

ACRANEB_KEYS = (
    "bsfsi",
    "bsfsl",
    "bsfti",
    "bsftl",
    "eoasi",
    "eoasl",
    "eoati",
    "eoatl",
    "eodsi",
    "eodsl",
    "eodti",
    "eodtl",
    "usai",
    "usal",
    "usbi",
    "usbl",
)
ACRANEB2_KEYS = tuple(sorted((*ACRANEB_KEYS, "eos_i_dir", "eos_l_dir")))
MCICA_KEYS = ("kncldy", "pliqwcin_s", "picewcin_s", "psnowcin_s")


def _load_fixture(filename: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / filename).read_text(encoding="utf-8"))


def _cloud_precip_fixture() -> dict[str, Any]:
    return _load_fixture("openifs_cy50r1_cloud_precip_v1.json")


def _mcica_fixture() -> dict[str, Any]:
    return _load_fixture("openifs_cy50r1_mcica_v1.json")


def _to_cols_first(flat: list[float], nlev: int, ncol: int, dtype: Any) -> np.ndarray:
    return np.asarray(flat, dtype=dtype).reshape(nlev, ncol).T.copy()


def _mcica_expected_sub(
    flat: list[float], nx_loc: int, nlev: int, ncol: int
) -> np.ndarray:
    return np.moveaxis(
        np.asarray(flat, dtype=np.float64).reshape(nx_loc, nlev, ncol), 1, 2
    )


def test_lazy_imports_issue181() -> None:
    repo_src = REPO_ROOT / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})
import fullpos
import fullpos.api
import fullpos.physics
blocked = sorted({{"numpy", "xarray", "dask", "pandas", "fullpos._fullpos_rs", "fullpos.xarray_accessor"}} & set(sys.modules))
assert not blocked, f"Unexpected eager imports: {{blocked}}"
for sym in (
    "MeteoFranceVisibilityConstants",
    "MeteoFranceVisibilityConstantsLike",
    "MeteoFrancePrecipConstants",
    "MeteoFrancePrecipConstantsLike",
    "AcranebCloudOpticsConstants",
    "AcranebCloudOpticsConstantsLike",
    "Acraneb2CloudOpticsConstants",
    "Acraneb2CloudOpticsConstantsLike",
    "McicaConstants",
    "McicaConstantsLike",
    "PRECIP_XFU_STATS",
    "diagnose_hydrometeor_visibility",
    "diagnose_dprecips_xfu",
    "diagnose_ac_cloud_model",
    "diagnose_ac_cloud_model2",
    "diagnose_mcica_clouds",
    "diagnose_mcica_generator",
    "tabulate_mcica_xcw",
):
    assert sym in fullpos.__all__, sym
    assert sym in fullpos.api.__all__, sym
    assert sym in fullpos.physics.__all__, sym
blocked_after = sorted({{"numpy", "xarray", "dask", "pandas", "fullpos._fullpos_rs", "fullpos.xarray_accessor"}} & set(sys.modules))
assert not blocked_after, f"Unexpected imports inspecting exports: {{blocked_after}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_all_five_constants_bundles_lifecycle_and_validation() -> None:
    arome = MeteoFranceVisibilityConstants.arome()
    arpege = MeteoFranceVisibilityConstants.arpege()
    assert arome == MeteoFranceVisibilityConstants()
    assert arome.is_default
    assert not arpege.is_default
    assert arpege.overrides()["coef_cm2"] == pytest.approx(arpege.coef_cm2)

    bundles = [
        (MeteoFranceVisibilityConstants(), {"hvisi": 22000.0}, "hvisi"),
        (
            MeteoFrancePrecipConstants(),
            {"hail_code": 12, "severity_order": (12, 11, 1, 7, 8, 9, 5, 6, 193, 10, 3)},
            "hail_code",
        ),
        (
            AcranebCloudOpticsConstants(),
            {"lclsatur": False, "eps_tau": 1.0e-10},
            "eps_tau",
        ),
        (
            Acraneb2CloudOpticsConstants(),
            {"lclsatur": False, "ztrli": 1.0e-100},
            "ztrli",
        ),
        (
            McicaConstants(),
            {"sigma_scale": 50.0, "sigma_offset": 2.0, "nstep": 7},
            "sigma_scale",
        ),
    ]
    for base, patch, key in bundles:
        cls = type(base)
        assert base.is_default
        assert base.overrides() == {}
        d = base.to_dict()
        assert cls.from_mapping(d) == base
        updated = base.replace(**patch)
        assert updated != base
        assert not updated.is_default
        assert getattr(updated, key) == patch[key]
        assert cls.from_mapping(updated.to_dict()) == updated
        assert pickle.loads(pickle.dumps(updated)) == updated
        assert cls.__name__ in repr(updated)

        with pytest.raises(ValueError):
            cls.from_mapping({"unknown_field_xyz": 1.0})

    with pytest.raises(ValueError, match="duplicate"):
        MeteoFrancePrecipConstants(
            severity_order=(11, 11, 7, 8, 9, 5, 6, 193, 10, 12, 3)
        )
    with pytest.raises(ValueError, match="non-zero"):
        MeteoFrancePrecipConstants(hail_code=0)
    with pytest.raises(ValueError):
        McicaConstants(sigma_scale=0.0)
    with pytest.raises(ValueError):
        MeteoFranceVisibilityConstants(visibility_min_m=5000.0, visibility_max_m=1000.0)
    with pytest.raises(ValueError):
        AcranebCloudOpticsConstants(fcm_del_a=(1.0,))
    with pytest.raises(ValueError):
        Acraneb2CloudOpticsConstants(fcm_iwc2de=((1.0, 2.0),))


def test_golden_sudvisi_and_hydrometeor_visibility() -> None:
    fx = _cloud_precip_fixture()["cases"]["sudvisi_defaults"]
    for preset_name, obj in (
        ("arome", MeteoFranceVisibilityConstants.arome()),
        ("arpege", MeteoFranceVisibilityConstants.arpege()),
    ):
        d = obj.to_dict()
        for k, v in fx[preset_name].items():
            assert d[k] == pytest.approx(v, rel=1e-12, abs=1e-12)

    rho = np.array([1.2, 1.15, 1.1, 1.0], dtype=np.float64)
    qr = np.array([0.0, 1.0e-4, 5.0e-4, 0.0], dtype=np.float64)
    qi = np.array([0.0, 0.0, 2.0e-4, 1.0e-5], dtype=np.float64)
    qs = np.array([0.0, 2.0e-4, 0.0, 3.0e-4], dtype=np.float64)
    qg = np.array([0.0, 0.0, 1.0e-4, 5.0e-5], dtype=np.float64)
    beta_c = np.array([0.0, 0.5, 2.0, 0.1], dtype=np.float64)

    arome = MeteoFranceVisibilityConstants.arome()
    arpege = MeteoFranceVisibilityConstants.arpege()

    vis_arome = diagnose_hydrometeor_visibility(
        rho, qr, qi, qs, qg, visibility_constants=arome
    )
    vis_custom = diagnose_hydrometeor_visibility(
        rho,
        qr,
        qi,
        qs,
        qg,
        visibility_constants=arome.replace(coef_rm1=6.0),
    )
    assert vis_arome.dtype == np.float64
    assert vis_arome[0] == pytest.approx(arome.visibility_max_m, rel=1e-12, abs=1e-12)
    assert arome != arpege
    assert not np.allclose(vis_arome[1:3], vis_custom[1:3])

    vis_with_beta = diagnose_hydrometeor_visibility(
        rho, qr, qi, qs, qg, beta_cloud_km=beta_c, visibility_constants=arome
    )
    zcoeff = -np.log(arome.koschmieder_contrast)
    beta_exp = (
        beta_c
        + arome.coef_rm1 * (np.maximum(0.0, qr) * rho * 1.0e3) ** arome.coef_rm2
        + arome.coef_im1 * (np.maximum(0.0, qi) * rho * 1.0e3) ** arome.coef_im2
        + arome.coef_sm1 * (np.maximum(0.0, qs) * rho * 1.0e3) ** arome.coef_sm2
        + arome.coef_gm1 * (np.maximum(0.0, qg) * rho * 1.0e3) ** arome.coef_gm2
    )
    expected = np.clip(
        zcoeff * 1.0e3 / np.maximum(beta_exp, 1.0e-30),
        arome.visibility_min_m,
        arome.visibility_max_m,
    )
    np.testing.assert_allclose(vis_with_beta, expected, rtol=1e-11, atol=1e-12)

    vis_f32 = diagnose_hydrometeor_visibility(
        rho.astype(np.float32),
        qr.astype(np.float32),
        qi.astype(np.float32),
        qs.astype(np.float32),
        qg.astype(np.float32),
        beta_cloud_km=beta_c.astype(np.float32),
        visibility_constants=arome,
    )
    assert vis_f32.dtype == np.float32
    np.testing.assert_allclose(
        vis_f32, expected.astype(np.float32), rtol=1e-5, atol=1e-4
    )

    qr_nan = qr.copy()
    qr_nan[2] = np.nan
    vis_nan = diagnose_hydrometeor_visibility(rho, qr_nan, qi, qs, qg)
    assert np.isnan(vis_nan[2])
    assert np.all(np.isfinite(vis_nan[[0, 1, 3]]))


def test_golden_dprecips_xfu_and_custom_severity() -> None:
    cases = _cloud_precip_fixture()["cases"]
    defaults = MeteoFrancePrecipConstants().to_dict()
    for k, v in cases["sudprecips_defaults"].items():
        assert defaults[k] == pytest.approx(v, rel=1e-12, abs=1e-12)

    for tag in ("n12", "n24", "n6"):
        c = cases["dprecips_xfu"][tag]
        arr64 = np.asarray(c["dprecips"], dtype=np.float64).reshape(
            c["ndtprec"], c["ncol"]
        )
        arr32 = arr64.astype(np.float32)

        freq_r = diagnose_dprecips_xfu(arr64, stat="frequent", reset=True, axis=0)
        sev_r = diagnose_dprecips_xfu(arr64, stat="severe", reset=True, axis=0)
        assert freq_r.dtype == np.float64
        np.testing.assert_allclose(freq_r, c["frequent_reset"], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(sev_r, c["severe_reset"], rtol=1e-11, atol=1e-12)

        # Non-trailing vs trailing axis check (axis=1)
        np.testing.assert_allclose(
            diagnose_dprecips_xfu(arr64.T, stat="frequent", reset=True, axis=1),
            c["frequent_reset"],
            rtol=1e-11,
            atol=1e-12,
        )
        # float32 parity
        freq_32 = diagnose_dprecips_xfu(arr32, stat="frequent", reset=True, axis=0)
        assert freq_32.dtype == np.float32
        np.testing.assert_allclose(
            freq_32,
            np.asarray(c["frequent_reset"], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )

        if "frequent_noreset" in c:
            np.testing.assert_allclose(
                diagnose_dprecips_xfu(arr64, stat="frequent", reset=False, axis=0),
                c["frequent_noreset"],
                rtol=1e-11,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                diagnose_dprecips_xfu(arr64, stat="severe", reset=False, axis=0),
                c["severe_noreset"],
                rtol=1e-11,
                atol=1e-12,
            )

    # Custom severity_order and hail_code sensitivity
    step_codes = np.array(
        [[11.0], [11.0], [11.0], [3.0], [3.0], [3.0]], dtype=np.float64
    )
    default_sev = diagnose_dprecips_xfu(step_codes, stat="severe", reset=True, axis=0)
    assert default_sev[0] == pytest.approx(3.0)
    custom_pc = MeteoFrancePrecipConstants(
        severity_order=(3, 1, 7, 8, 9, 5, 6, 193, 10, 12, 11),
        hail_code=11,
    )
    custom_sev = diagnose_dprecips_xfu(
        step_codes, stat="severe", reset=True, precip_constants=custom_pc, axis=0
    )
    assert custom_sev[0] == pytest.approx(11.0)

    # NaN propagation
    nan_in = step_codes.copy()
    nan_in[1, 0] = np.nan
    nan_out = diagnose_dprecips_xfu(nan_in, stat="frequent", axis=0)
    assert np.isnan(nan_out[0])


def test_golden_ac_cloud_model() -> None:
    case = _cloud_precip_fixture()["cases"]["ac_cloud_model"]
    nlev, ncol = case["nlev"], case["ncol"]
    pepsneb = float(case["pepsneb"])
    inputs64 = {
        k: _to_cols_first(case[k], nlev, ncol, np.float64)
        for k in ("pdelp", "pneb", "pqi", "pql", "pr", "paprsf", "pt")
    }
    inputs32 = {k: v.astype(np.float32) for k, v in inputs64.items()}

    for _mode_name, mode in case["modes"].items():
        oc = AcranebCloudOpticsConstants(
            lclsatur=bool(mode["lclsatur"]),
            lrnumx=bool(mode.get("lrnumx", True)),
        )
        out64 = diagnose_ac_cloud_model(
            **inputs64, pepsneb=pepsneb, optics_constants=oc
        )
        assert tuple(sorted(out64)) == ACRANEB_KEYS
        for key in ACRANEB_KEYS:
            assert out64[key].dtype == np.float64
            expected = _to_cols_first(mode["outputs"][key], nlev, ncol, np.float64)
            np.testing.assert_allclose(out64[key], expected, rtol=1e-11, atol=1e-12)

        # Non-trailing vertical axis=0 on (nlev, ncol)
        inputs64_axis0 = {k: v.T for k, v in inputs64.items()}
        out64_axis0 = diagnose_ac_cloud_model(
            **inputs64_axis0, pepsneb=pepsneb, optics_constants=oc, axis=0
        )
        for key in ACRANEB_KEYS:
            np.testing.assert_allclose(
                out64_axis0[key].T, out64[key], rtol=1e-12, atol=1e-12
            )

        out32 = diagnose_ac_cloud_model(
            **inputs32, pepsneb=pepsneb, optics_constants=oc
        )
        for key in ACRANEB_KEYS:
            assert out32[key].dtype == np.float32
            expected32 = _to_cols_first(mode["outputs"][key], nlev, ncol, np.float32)
            np.testing.assert_allclose(out32[key], expected32, rtol=1e-5, atol=1e-5)

    # NaN propagation on one column
    pdelp_nan = inputs64["pdelp"].copy()
    pdelp_nan[1, 0] = np.nan
    out_nan = diagnose_ac_cloud_model(
        **{**inputs64, "pdelp": pdelp_nan}, pepsneb=pepsneb
    )
    for key in ACRANEB_KEYS:
        assert np.all(np.isnan(out_nan[key][1, :]))
        assert np.all(np.isfinite(out_nan[key][0, :]))


def test_golden_ac_cloud_model2() -> None:
    case = _cloud_precip_fixture()["cases"]["ac_cloud_model2"]
    nlev, ncol = case["nlev"], case["ncol"]
    inputs64 = {
        k: _to_cols_first(case[k], nlev, ncol, np.float64)
        for k in ("pdelp", "pneb", "pqi", "pql", "pr", "paprsf", "pt")
    }
    pdeosa64 = _to_cols_first(case["pdeosa"], nlev + 1, ncol, np.float64)
    inputs32 = {k: v.astype(np.float32) for k, v in inputs64.items()}
    pdeosa32 = pdeosa64.astype(np.float32)

    for _mode_name, mode in case["modes"].items():
        oc = Acraneb2CloudOpticsConstants(lclsatur=bool(mode["lclsatur"]))
        mask = (
            None
            if mode.get("daylight_mask") is None
            else np.asarray(mode["daylight_mask"], dtype=bool)
        )
        out64 = diagnose_ac_cloud_model2(
            **inputs64, pdeosa=pdeosa64, daylight_mask=mask, optics_constants=oc
        )
        assert tuple(sorted(out64)) == ACRANEB2_KEYS
        for key in ACRANEB2_KEYS:
            assert out64[key].dtype == np.float64
            expected = _to_cols_first(mode["outputs"][key], nlev, ncol, np.float64)
            np.testing.assert_allclose(out64[key], expected, rtol=1e-11, atol=1e-12)

        out32 = diagnose_ac_cloud_model2(
            **inputs32, pdeosa=pdeosa32, daylight_mask=mask, optics_constants=oc
        )
        for key in ACRANEB2_KEYS:
            assert out32[key].dtype == np.float32
            expected32 = _to_cols_first(mode["outputs"][key], nlev, ncol, np.float32)
            np.testing.assert_allclose(out32[key], expected32, rtol=1e-4, atol=1e-5)

    pneb_nan = inputs64["pneb"].copy()
    pneb_nan[2, 1] = np.nan
    out_nan = diagnose_ac_cloud_model2(
        **{**inputs64, "pneb": pneb_nan}, pdeosa=pdeosa64
    )
    for key in ACRANEB2_KEYS:
        assert np.all(np.isnan(out_nan[key][2, :]))
        assert np.all(np.isfinite(out_nan[key][0, :]))


def test_golden_mcica_xcw_clouds_and_generator() -> None:
    case = _mcica_fixture()["cases"]["mcica"]
    nlev, ncol, nx_loc = case["nlev"], case["ncol"], case["nx_loc"]
    mc = McicaConstants(
        nindat=case["nindat"],
        nsssss=case["nsssss"],
        nstep=case["nstep"],
        tstep=case["tstep"],
        rplrg=case["rplrg"],
    )

    xcw_expected = np.asarray(case["xcw"], dtype=np.float64).reshape(
        case["nmci1"], case["nmci2"]
    )

    # Closed-form Gamma(nu=1, scale=1) == Exponential(1) quantile oracle (sigma = 1.0)
    mc_exp = McicaConstants(sigma_scale=1.0, sigma_offset=0.0)
    xcw_exp = tabulate_mcica_xcw(64, 2, mcica_constants=mc_exp)
    probs_exp = (np.arange(64, dtype=np.float64) + 0.5) / 64.0
    np.testing.assert_allclose(
        xcw_exp[:, 0], -np.log(1.0 - probs_exp), rtol=1e-11, atol=1e-12
    )

    xcw_built = tabulate_mcica_xcw(200, 12, mcica_constants=mc)
    assert xcw_built.shape == (200, 12)
    assert np.all(xcw_built > 0.0)
    assert np.all(np.diff(xcw_built, axis=0) >= 0.0)
    np.testing.assert_allclose(xcw_built.mean(axis=0), 1.0, atol=2.0e-2)
    sigmas = (np.arange(1, 13, dtype=np.float64) + mc.sigma_offset) / mc.sigma_scale
    np.testing.assert_allclose(xcw_built.var(axis=0), sigmas**2, rtol=0.15, atol=1.0e-2)
    if importlib.util.find_spec("scipy") is not None:
        from scipy.stats import gamma as scipy_gamma

        probs_200 = (np.arange(200, dtype=np.float64) + 0.5) / 200.0
        nu_vec = 1.0 / (sigmas**2)
        expected_gamma = scipy_gamma.ppf(
            probs_200[:, None],
            a=nu_vec[None, :],
            scale=1.0 / nu_vec[None, :],
        )
        np.testing.assert_allclose(xcw_built, expected_gamma, rtol=1e-10, atol=1e-12)

    # Custom sigma_scale/sigma_offset must drive tabulate_mcica_xcw
    xcw_custom = tabulate_mcica_xcw(
        8,
        12,
        mcica_constants=McicaConstants(sigma_scale=30.0, sigma_offset=5.0),
    )
    xcw_default_small = tabulate_mcica_xcw(8, 12)
    assert not np.allclose(xcw_custom, xcw_default_small)

    pglat64 = np.asarray(case["pglat"], dtype=np.float64)
    pglon64 = np.asarray(case["pglon"], dtype=np.float64)
    f64 = {
        k: _to_cols_first(case[k], nlev, ncol, np.float64)
        for k in (
            "pnua",
            "pliqwcin",
            "picewcin",
            "psnowcin",
            "pavg_qlw",
            "pavg_qiw",
            "pavg_qsw",
            "pzf",
            "prlc_cf",
            "prlc_cw",
            "psigma_qcw",
            "pt",
            "pap",
        )
    }
    f32 = {k: v.astype(np.float32) for k, v in f64.items()}
    pglat32 = pglat64.astype(np.float32)
    pglon32 = pglon64.astype(np.float32)

    for _mode_name, mode in case["mcica_cld_gen"].items():
        ldpph = bool(mode["ldpph"])
        ldmaxran = bool(mode["ldmaxran"])
        out64 = diagnose_mcica_clouds(
            f64["pnua"],
            f64["pliqwcin"],
            f64["picewcin"],
            f64["psnowcin"],
            f64["prlc_cf"],
            f64["prlc_cw"],
            pglat64,
            pglon64,
            f64["psigma_qcw"],
            f64["pt"],
            f64["pap"],
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=xcw_expected,
            mcica_constants=mc,
        )
        assert tuple(out64.keys()) == MCICA_KEYS
        np.testing.assert_array_equal(
            out64["kncldy"], np.asarray(mode["kncldy"], dtype=np.int32)
        )
        for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
            assert out64[sk].dtype == np.float64
            np.testing.assert_allclose(
                out64[sk],
                _mcica_expected_sub(mode[sk], nx_loc, nlev, ncol),
                rtol=1e-11,
                atol=1e-12,
            )

        out32 = diagnose_mcica_clouds(
            f32["pnua"],
            f32["pliqwcin"],
            f32["picewcin"],
            f32["psnowcin"],
            f32["prlc_cf"],
            f32["prlc_cw"],
            pglat32,
            pglon32,
            f32["psigma_qcw"],
            f32["pt"],
            f32["pap"],
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=xcw_expected,
            mcica_constants=mc,
        )
        np.testing.assert_array_equal(out32["kncldy"], out64["kncldy"])
        for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
            assert out32[sk].dtype == np.float32
            np.testing.assert_allclose(
                out32[sk], out64[sk].astype(np.float32), rtol=1e-4, atol=1e-5
            )

    for _mode_name, mode in case["mcica_cld_generator"].items():
        ldpph = bool(mode["ldpph"])
        ldmaxran = bool(mode["ldmaxran"])
        out64 = diagnose_mcica_generator(
            f64["pzf"],
            f64["pnua"],
            f64["pavg_qlw"],
            f64["pavg_qiw"],
            f64["pavg_qsw"],
            pglat64,
            pglon64,
            f64["prlc_cf"],
            f64["prlc_cw"],
            f64["psigma_qcw"],
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=xcw_expected,
            mcica_constants=mc,
        )
        assert tuple(out64.keys()) == MCICA_KEYS
        np.testing.assert_array_equal(
            out64["kncldy"], np.asarray(mode["kncldy"], dtype=np.int32)
        )
        for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
            assert out64[sk].dtype == np.float64
            np.testing.assert_allclose(
                out64[sk],
                _mcica_expected_sub(mode[sk], nx_loc, nlev, ncol),
                rtol=1e-11,
                atol=1e-12,
            )

        out32 = diagnose_mcica_generator(
            f32["pzf"],
            f32["pnua"],
            f32["pavg_qlw"],
            f32["pavg_qiw"],
            f32["pavg_qsw"],
            pglat32,
            pglon32,
            f32["prlc_cf"],
            f32["prlc_cw"],
            f32["psigma_qcw"],
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=xcw_expected,
            mcica_constants=mc,
        )
        assert tuple(out32.keys()) == MCICA_KEYS
        np.testing.assert_array_equal(out32["kncldy"], out64["kncldy"])
        for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
            assert out32[sk].dtype == np.float32
            np.testing.assert_allclose(
                out32[sk], out64[sk].astype(np.float32), rtol=1e-4, atol=1e-5
            )

    # NaN propagation on clouds & generator
    pnua_nan = f64["pnua"].copy()
    pnua_nan[1, 0] = np.nan
    clouds_nan = diagnose_mcica_clouds(
        pnua_nan,
        f64["pliqwcin"],
        f64["picewcin"],
        f64["psnowcin"],
        f64["prlc_cf"],
        f64["prlc_cw"],
        pglat64,
        pglon64,
        f64["psigma_qcw"],
        f64["pt"],
        f64["pap"],
        nx_loc=nx_loc,
        mcica_constants=mc,
    )
    assert clouds_nan["kncldy"][1] == 0
    assert np.all(np.isnan(clouds_nan["pliqwcin_s"][:, 1, :]))
    assert np.all(np.isfinite(clouds_nan["pliqwcin_s"][:, 0, :]))

    gen_nan = diagnose_mcica_generator(
        f64["pzf"],
        pnua_nan,
        f64["pavg_qlw"],
        f64["pavg_qiw"],
        f64["pavg_qsw"],
        pglat64,
        pglon64,
        f64["prlc_cf"],
        f64["prlc_cw"],
        f64["psigma_qcw"],
        nx_loc=nx_loc,
        mcica_constants=mc,
    )
    assert gen_nan["kncldy"][1] == 0
    assert np.all(np.isnan(gen_nan["pliqwcin_s"][:, 1, :]))
    assert np.all(np.isfinite(gen_nan["pliqwcin_s"][:, 0, :]))

    # +/-inf inputs (including psigma_qcw=+inf with ldpph=False) & non-positive (p, t) pairs
    pnua_bad = f64["pnua"].copy()
    pnua_bad[3, -1] = 0.0
    sigma_bad = f64["psigma_qcw"].copy()
    sigma_bad[1, 1] = np.inf
    pt_bad = f64["pt"].copy()
    pap_bad = f64["pap"].copy()
    pt_bad[2, :] = -pt_bad[2, :]
    pap_bad[2, :] = -pap_bad[2, :]
    pap_bad[3, -1] = 0.0
    clouds_bad = diagnose_mcica_clouds(
        pnua_bad,
        f64["pliqwcin"],
        f64["picewcin"],
        f64["psnowcin"],
        f64["prlc_cf"],
        f64["prlc_cw"],
        pglat64,
        pglon64,
        sigma_bad,
        pt_bad,
        pap_bad,
        nx_loc=nx_loc,
        ldpph=False,
        ldmaxran=False,
        mcica_constants=mc,
    )
    for col_idx in (1, 2, 3):
        assert clouds_bad["kncldy"][col_idx] == 0
        for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
            assert np.all(np.isnan(clouds_bad[sk][:, col_idx, :]))
    for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
        assert np.all(np.isfinite(clouds_bad[sk][:, 0, :]))

    pzf_bad = f64["pzf"].copy()
    pzf_bad[2, -1] = -np.inf
    gen_bad = diagnose_mcica_generator(
        pzf_bad,
        f64["pnua"],
        f64["pavg_qlw"],
        f64["pavg_qiw"],
        f64["pavg_qsw"],
        pglat64,
        pglon64,
        f64["prlc_cf"],
        f64["prlc_cw"],
        sigma_bad,
        nx_loc=nx_loc,
        ldpph=False,
        ldmaxran=False,
        mcica_constants=mc,
    )
    for col_idx in (1, 2):
        assert gen_bad["kncldy"][col_idx] == 0
        for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
            assert np.all(np.isnan(gen_bad[sk][:, col_idx, :]))
    for sk in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
        assert np.all(np.isfinite(gen_bad[sk][:, 0, :]))


def test_xarray_fp_accessors_slabbed_budget_and_dask() -> None:
    has_dask = importlib.util.find_spec("dask") is not None
    cp_fx = _cloud_precip_fixture()["cases"]
    mc_fx = _mcica_fixture()["cases"]["mcica"]

    # 1) Visibility DataArray + Dataset + slabbed + Dask
    dims_2d = ("lat", "lon")
    rho_da = xr.DataArray(np.full((2, 3), 1.2), dims=dims_2d, name="rho")
    qr_da = xr.DataArray(np.full((2, 3), 2.0e-4), dims=dims_2d, name="qr")
    qi_da = xr.DataArray(np.full((2, 3), 1.0e-5), dims=dims_2d, name="qi")
    qs_da = xr.DataArray(np.full((2, 3), 5.0e-5), dims=dims_2d, name="qs")
    qg_da = xr.DataArray(np.zeros((2, 3)), dims=dims_2d, name="qg")
    vis_ds = xr.Dataset(
        {"rho": rho_da, "qr": qr_da, "qi": qi_da, "qs": qs_da, "qg": qg_da}
    )

    vis_ref = fp_phys.diagnose_hydrometeor_visibility(
        rho_da, qr_da, qi_da, qs_da, qg_da
    )
    xr.testing.assert_allclose(
        rho_da.fp.diagnose_hydrometeor_visibility(qr_da, qi_da, qs_da, qg_da), vis_ref
    )
    xr.testing.assert_allclose(vis_ds.fp.diagnose_hydrometeor_visibility(), vis_ref)
    assert "diagnose_hydrometeor_visibility" in vis_ref.attrs["history"]
    vis_slab = diagnose_hydrometeor_visibility(
        rho_da.values,
        qr_da.values,
        qi_da.values,
        qs_da.values,
        qg_da.values,
        chunks=1,
        budget=ResourceBudget(max_mem=256),
    )
    np.testing.assert_allclose(vis_slab, vis_ref.values, equal_nan=True)
    if has_dask:
        vis_dask = rho_da.chunk({"lat": 1}).fp.diagnose_hydrometeor_visibility(
            qr_da.chunk({"lat": 1}),
            qi_da.chunk({"lat": 1}),
            qs_da.chunk({"lat": 1}),
            qg_da.chunk({"lat": 1}),
        )
        xr.testing.assert_allclose(vis_dask.compute(), vis_ref)

    # 2) dprecips_xfu DataArray + Dataset + non-trailing dim + slabbed + Dask
    dc = cp_fx["dprecips_xfu"]["n12"]
    dp_arr = np.asarray(dc["dprecips"], dtype=np.float64).reshape(
        dc["ndtprec"], 2, dc["ncol"] // 2
    )
    dp_da = xr.DataArray(dp_arr, dims=("step", "lat", "lon"), name="dprecips")
    dp_ds = xr.Dataset({"dprecips": dp_da})
    dp_ref = diagnose_dprecips_xfu(dp_da, dim="step")
    xr.testing.assert_allclose(dp_da.fp.diagnose_dprecips_xfu(dim="step"), dp_ref)
    xr.testing.assert_allclose(dp_ds.fp.diagnose_dprecips_xfu(dim="step"), dp_ref)
    xr.testing.assert_allclose(
        diagnose_dprecips_xfu(dp_da, dim="step", chunks={"lat": 1}), dp_ref
    )
    if has_dask:
        xr.testing.assert_allclose(
            dp_da.chunk({"lat": 1}).fp.diagnose_dprecips_xfu(dim="step").compute(),
            dp_ref,
        )

    # 3) ACRANEB / ACRANEB2 DataArray + Dataset + non-trailing vertical_dim + slabbed + Dask
    ac2 = cp_fx["ac_cloud_model2"]
    nlev, ncol = ac2["nlev"], ac2["ncol"]
    # Shape (time=1, level=nlev, lat=2, lon=ncol//2) -> non-trailing level axis
    shp_4d = (1, nlev, ncol, 1)
    shp_half = (1, nlev + 1, ncol, 1)
    ac_vars = {
        k: xr.DataArray(
            np.asarray(ac2[k], dtype=np.float64)
            .reshape(nlev, 1, ncol, 1)
            .swapaxes(0, 1),
            dims=("time", "level", "lat", "lon"),
            name=k,
        )
        for k in ("pdelp", "pneb", "pqi", "pql", "pr", "paprsf", "pt")
    }
    pdeosa_da = xr.DataArray(
        np.asarray(ac2["pdeosa"], dtype=np.float64)
        .reshape(nlev + 1, 1, ncol, 1)
        .swapaxes(0, 1),
        dims=("time", "half_level", "lat", "lon"),
        name="pdeosa",
    )
    assert all(v.shape == shp_4d for v in ac_vars.values())
    assert pdeosa_da.shape == shp_half

    ac1_ds = xr.Dataset(ac_vars)
    ac1_ref = diagnose_ac_cloud_model(**ac_vars, vertical_dim="level")
    ac1_da = ac_vars["pdelp"].fp.diagnose_ac_cloud_model(
        ac_vars["pneb"],
        ac_vars["pqi"],
        ac_vars["pql"],
        ac_vars["pr"],
        ac_vars["paprsf"],
        ac_vars["pt"],
        vertical_dim="level",
    )
    ac1_ds_out = ac1_ds.fp.diagnose_ac_cloud_model(vertical_dim="level")
    ac1_slab = diagnose_ac_cloud_model(
        **ac_vars, vertical_dim="level", chunks={"lat": 2}
    )
    for k in ACRANEB_KEYS:
        xr.testing.assert_allclose(ac1_da[k], ac1_ref[k])
        xr.testing.assert_allclose(ac1_ds_out[k], ac1_ref[k])
        xr.testing.assert_allclose(ac1_slab[k], ac1_ref[k])
    if has_dask:
        ac1_dask = ac1_ds.chunk({"lat": 2}).fp.diagnose_ac_cloud_model(
            vertical_dim="level"
        )
        xr.testing.assert_allclose(ac1_dask["bsfsi"].compute(), ac1_ref["bsfsi"])

    ac2_ds = xr.Dataset({**ac_vars, "pdeosa": pdeosa_da})
    ac2_ref = diagnose_ac_cloud_model2(
        **ac_vars, pdeosa=pdeosa_da, vertical_dim="level", half_level_dim="half_level"
    )
    ac2_ds_out = ac2_ds.fp.diagnose_ac_cloud_model2(
        vertical_dim="level", half_level_dim="half_level"
    )
    for k in ACRANEB2_KEYS:
        xr.testing.assert_allclose(ac2_ds_out[k], ac2_ref[k])
    if has_dask:
        ac2_dask = ac2_ds.chunk({"lat": 2}).fp.diagnose_ac_cloud_model2(
            vertical_dim="level", half_level_dim="half_level"
        )
        xr.testing.assert_allclose(
            ac2_dask["eos_l_dir"].compute(), ac2_ref["eos_l_dir"]
        )

    # 4) McICA DataArray + Dataset + non-trailing vertical axis + eager/DA slabbing + Dask
    mnlev, mncol, msub = mc_fx["nlev"], mc_fx["ncol"], 4
    mc = McicaConstants(
        nindat=mc_fx["nindat"],
        nsssss=mc_fx["nsssss"],
        nstep=mc_fx["nstep"],
        tstep=mc_fx["tstep"],
        rplrg=mc_fx["rplrg"],
    )
    mc_full = {
        k: xr.DataArray(
            np.asarray(mc_fx[k], dtype=np.float64)
            .reshape(mnlev, 2, mncol // 2)
            .swapaxes(0, 1),
            dims=("lat", "level", "lon"),
            name=k,
        )
        for k in (
            "pnua",
            "pliqwcin",
            "picewcin",
            "psnowcin",
            "pzf",
            "pavg_qlw",
            "pavg_qiw",
            "pavg_qsw",
            "prlc_cf",
            "prlc_cw",
            "psigma_qcw",
            "pt",
            "pap",
        )
    }
    mc_sfc = {
        k: xr.DataArray(
            np.asarray(mc_fx[k], dtype=np.float64).reshape(2, mncol // 2),
            dims=("lat", "lon"),
            name=k,
        )
        for k in ("pglat", "pglon")
    }
    mc_ds = xr.Dataset({**mc_full, **mc_sfc, "pavg_cf": mc_full["pnua"]})
    assert mc_ds.fp.tabulate_mcica_xcw(8, 12).shape == (8, 12)

    mc_cld_ref = diagnose_mcica_clouds(
        mc_full["pnua"],
        mc_full["pliqwcin"],
        mc_full["picewcin"],
        mc_full["psnowcin"],
        mc_full["prlc_cf"],
        mc_full["prlc_cw"],
        mc_sfc["pglat"],
        mc_sfc["pglon"],
        mc_full["psigma_qcw"],
        mc_full["pt"],
        mc_full["pap"],
        nx_loc=msub,
        mcica_constants=mc,
        vertical_dim="level",
    )
    mc_cld_ds = mc_ds.fp.diagnose_mcica_clouds(
        nx_loc=msub, mcica_constants=mc, vertical_dim="level"
    )
    mc_cld_da = mc_full["pnua"].fp.diagnose_mcica_clouds(
        mc_full["pliqwcin"],
        mc_full["picewcin"],
        mc_full["psnowcin"],
        mc_full["prlc_cf"],
        mc_full["prlc_cw"],
        mc_sfc["pglat"],
        mc_sfc["pglon"],
        mc_full["psigma_qcw"],
        mc_full["pt"],
        mc_full["pap"],
        nx_loc=msub,
        mcica_constants=mc,
        vertical_dim="level",
    )
    mc_cld_slab = diagnose_mcica_clouds(
        mc_full["pnua"],
        mc_full["pliqwcin"],
        mc_full["picewcin"],
        mc_full["psnowcin"],
        mc_full["prlc_cf"],
        mc_full["prlc_cw"],
        mc_sfc["pglat"],
        mc_sfc["pglon"],
        mc_full["psigma_qcw"],
        mc_full["pt"],
        mc_full["pap"],
        nx_loc=msub,
        mcica_constants=mc,
        vertical_dim="level",
        chunks={"lat": 1},
    )
    # NumPy slabbed vs NumPy unchunked with non-trailing axis=1
    mc_cld_np_ref = diagnose_mcica_clouds(
        mc_full["pnua"].values,
        mc_full["pliqwcin"].values,
        mc_full["picewcin"].values,
        mc_full["psnowcin"].values,
        mc_full["prlc_cf"].values,
        mc_full["prlc_cw"].values,
        mc_sfc["pglat"].values,
        mc_sfc["pglon"].values,
        mc_full["psigma_qcw"].values,
        mc_full["pt"].values,
        mc_full["pap"].values,
        nx_loc=msub,
        mcica_constants=mc,
        axis=1,
    )
    mc_cld_np_slab = diagnose_mcica_clouds(
        mc_full["pnua"].values,
        mc_full["pliqwcin"].values,
        mc_full["picewcin"].values,
        mc_full["psnowcin"].values,
        mc_full["prlc_cf"].values,
        mc_full["prlc_cw"].values,
        mc_sfc["pglat"].values,
        mc_sfc["pglon"].values,
        mc_full["psigma_qcw"].values,
        mc_full["pt"].values,
        mc_full["pap"].values,
        nx_loc=msub,
        mcica_constants=mc,
        axis=1,
        chunks=2,
    )
    for k in MCICA_KEYS:
        xr.testing.assert_allclose(mc_cld_ds[k], mc_cld_ref[k])
        xr.testing.assert_allclose(mc_cld_da[k], mc_cld_ref[k])
        xr.testing.assert_allclose(mc_cld_slab[k], mc_cld_ref[k])
        np.testing.assert_allclose(mc_cld_np_slab[k], mc_cld_np_ref[k], equal_nan=True)

    mc_gen_ref = diagnose_mcica_generator(
        mc_full["pzf"],
        mc_full["pnua"],
        mc_full["pavg_qlw"],
        mc_full["pavg_qiw"],
        mc_full["pavg_qsw"],
        mc_sfc["pglat"],
        mc_sfc["pglon"],
        mc_full["prlc_cf"],
        mc_full["prlc_cw"],
        mc_full["psigma_qcw"],
        nx_loc=msub,
        mcica_constants=mc,
        vertical_dim="level",
    )
    mc_gen_ds = mc_ds.fp.diagnose_mcica_generator(
        nx_loc=msub, mcica_constants=mc, vertical_dim="level"
    )
    for k in MCICA_KEYS:
        xr.testing.assert_allclose(mc_gen_ds[k], mc_gen_ref[k])

    if has_dask:
        mc_cld_dask = mc_ds.chunk({"lat": 1}).fp.diagnose_mcica_clouds(
            nx_loc=msub, mcica_constants=mc, vertical_dim="level"
        )
        mc_gen_dask = mc_ds.chunk({"lat": 1}).fp.diagnose_mcica_generator(
            nx_loc=msub, mcica_constants=mc, vertical_dim="level"
        )
        for k in MCICA_KEYS:
            xr.testing.assert_allclose(mc_cld_dask[k].compute(), mc_cld_ref[k])
            xr.testing.assert_allclose(mc_gen_dask[k].compute(), mc_gen_ref[k])

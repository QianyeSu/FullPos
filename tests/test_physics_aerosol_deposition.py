"""Golden OpenIFS CY50R1 parity and contract tests for EQSAM4clim and deposition."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

import fullpos
from fullpos import api as fp_api, physics as fp_physics
from fullpos._physics import aerosol_deposition as fp_ad
from fullpos.physics import (
    AEROSOL_DRYDEP_SCHEMES,
    DRYDEP_LAMINAR_SCHEMES,
    DRYDEP_SEASON_SCHEMES,
    DRYDEP_SURF_SCHEMES,
    GAS_DRYDEP_SCHEMES,
    DryDepositionConstants,
    Eqsam4ClimConstants,
    diagnose_aerosol_dry_deposition_velocity,
    diagnose_aerosol_gravitational_settling,
    diagnose_drydep_laminar_resistance,
    diagnose_drydep_season_landuse,
    diagnose_drydep_surface_resistance,
    diagnose_eqsam4clim,
    diagnose_eqsam4clim_ifs,
    diagnose_gas_dry_deposition_velocity,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "tools"))

from golden_reference import load_golden_fixture  # noqa: E402

GOLDEN_PATH = (
    _REPO_ROOT
    / "tests"
    / "fixtures"
    / "golden"
    / "openifs_cy50r1_aerosol_deposition_v1.json"
)
GOLDEN = load_golden_fixture(GOLDEN_PATH)["cases"]


def _arr(val: object, dtype: object = np.float64) -> np.ndarray:
    return np.asarray(val, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Exact OpenIFS CY50R1 gfortran Golden Parity (f64, rtol=1e-11, atol=1e-12)
# ---------------------------------------------------------------------------


def test_golden_eqsam4clim_f64() -> None:
    case = GOLDEN["eqsam4clim"]
    inp = case["inputs"]
    res = diagnose_eqsam4clim(
        _arr(inp["pressure"]),
        _arr(inp["temperature"]),
        _arr(inp["rh"]),
        nh4=_arr(inp["nh4"]),
        na=_arr(inp["na"]),
        k=_arr(inp["k"]),
        ca=_arr(inp["ca"]),
        mg=_arr(inp["mg"]),
        so4=_arr(inp["so4"]),
        hso4=_arr(inp["hso4"]),
        no3=_arr(inp["no3"]),
        cl=_arr(inp["cl"]),
        cloud_water=_arr(inp["cloud_water"]),
        rain_water=_arr(inp["rain_water"]),
        aer_water_in=_arr(inp["aer_water_in"]),
        dry_diameter=_arr(inp["dry_diameter"]),
    )
    for field, ref in case["outputs"].items():
        np.testing.assert_allclose(
            res[field],
            _arr(ref),
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"AER_EQSAM4CLIM mismatch for {field!r}",
        )


def test_golden_eqsam4clim_ifs_f64() -> None:
    case = GOLDEN["eqsam4clim_ifs"]
    inp = case["inputs"]
    res = diagnose_eqsam4clim_ifs(
        _arr(inp["pressure"]),
        _arr(inp["temperature"]),
        _arr(inp["rho"]),
        _arr(inp["dz"]),
        _arr(inp["dp"]),
        _arr(inp["rh"]),
        _arr(inp["so4"]),
        _arr(inp["no3_1"]),
        _arr(inp["no3_2"]),
        _arr(inp["nh4"]),
        _arr(inp["nh3"]),
        _arr(inp["hno3"]),
        dust1=_arr(inp["dust1"]),
        dust2=_arr(inp["dust2"]),
        dust3=_arr(inp["dust3"]),
        om1=_arr(inp["om1"]),
        om2=_arr(inp["om2"]),
        bc1=_arr(inp["bc1"]),
        bc2=_arr(inp["bc2"]),
        soa1=_arr(inp["soa1"]),
        soa2=_arr(inp["soa2"]),
        ss1=_arr(inp["ss1"]),
        ss2=_arr(inp["ss2"]),
        ss3=_arr(inp["ss3"]),
        ql=_arr(inp["ql"]),
        cloud_frac=_arr(inp["cloud_frac"]),
        precip_cov=_arr(inp["precip_cov"]),
        flxr=_arr(inp["flxr"]),
        flxs=_arr(inp["flxs"]),
        flxrc=_arr(inp["flxrc"]),
        flxsc=_arr(inp["flxsc"]),
        aer_ph_in=_arr(inp["aer_ph_in"]),
        cloud_ph_in=_arr(inp["cloud_ph_in"]),
        rain_ph_in=_arr(inp["rain_ph_in"]),
        k_trop=_arr(inp["k_trop"], dtype=np.int32),
        frac_ca1=_arr(inp["frac_ca1"]),
        frac_ca2=_arr(inp["frac_ca2"]),
        dt=float(inp["dt"]),
        axis=-1,
    )
    for field, ref in case["outputs"].items():
        np.testing.assert_allclose(
            res[field],
            _arr(ref),
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"AER_EQSAM4CLIM_IFS mismatch for {field!r}",
        )


def test_golden_vgrav_f64() -> None:
    case = GOLDEN["vgrav"]
    for i, moment in enumerate(case["moment"]):
        got = diagnose_aerosol_gravitational_settling(
            np.array([case["diameter"][i]], dtype=np.float64),
            np.array([case["sigma"][i]], dtype=np.float64),
            np.array([case["dvisc"][i]], dtype=np.float64),
            np.array([case["mfpa"][i]], dtype=np.float64),
            np.array([case["rho_p"][i]], dtype=np.float64),
            moment=moment,
        )
        np.testing.assert_allclose(
            got,
            np.array([case["v_grav"][i]], dtype=np.float64),
            rtol=1e-11,
            atol=1e-12,
        )


def test_golden_aerosol_drydepvel_f64() -> None:
    case = GOLDEN["aerosol_drydepvel"]
    inp = case["inputs"]
    ra = np.full(len(inp["rho_p"]), 25.0, dtype=np.float64)
    for scheme, ref_rs in case["surface_resistance"].items():
        res_no_ra = diagnose_aerosol_dry_deposition_velocity(
            _arr(inp["season_we"], np.int32),
            _arr(inp["veg_zh"], np.int32),
            _arr(inp["rho_p"]),
            _arr(inp["wet_diameter"]),
            _arr(inp["sigma"]),
            _arr(inp["z0m"]),
            _arr(inp["ustar"]),
            _arr(inp["temperature"]),
            _arr(inp["rho_air"]),
            veg_ifs=_arr(inp["veg_ifs"], np.int32),
            lai=_arr(inp["lai"]),
            dust_rebound=_arr(inp["dust_rebound"]),
            scheme=scheme,
        )
        ref_arr = _arr(ref_rs)
        np.testing.assert_allclose(
            res_no_ra["surface_resistance"],
            ref_arr,
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"aerosol_drydepvel({scheme!r}) surface_resistance mismatch",
        )
        np.testing.assert_allclose(
            res_no_ra["deposition_velocity"],
            1.0 / ref_arr,
            rtol=1e-11,
            atol=1e-12,
        )

        res_ra = diagnose_aerosol_dry_deposition_velocity(
            _arr(inp["season_we"], np.int32),
            _arr(inp["veg_zh"], np.int32),
            _arr(inp["rho_p"]),
            _arr(inp["wet_diameter"]),
            _arr(inp["sigma"]),
            _arr(inp["z0m"]),
            _arr(inp["ustar"]),
            _arr(inp["temperature"]),
            _arr(inp["rho_air"]),
            veg_ifs=_arr(inp["veg_ifs"], np.int32),
            lai=_arr(inp["lai"]),
            dust_rebound=_arr(inp["dust_rebound"]),
            ra=ra,
            scheme=scheme,
        )
        np.testing.assert_allclose(
            res_ra["deposition_velocity"],
            1.0 / (ra + ref_arr),
            rtol=1e-11,
            atol=1e-12,
        )


def test_golden_season_landuse_f64() -> None:
    case = GOLDEN["season_landuse"]
    inp = case["inputs"]
    lat = _arr(inp["lat"])
    tile = _arr(inp["tile"], np.int32)
    veg = _arr(inp["veg_ifs"], np.int32)
    for key, rec in case["schemes"].items():
        scheme = "zhang_one" if key.startswith("zhang_one") else key.split("_")[0]
        got = diagnose_drydep_season_landuse(
            lat,
            tile,
            veg,
            month=int(rec["month"]),
            day=int(rec["day"]),
            scheme=scheme,
        )
        np.testing.assert_array_equal(got["season"], _arr(rec["season"], np.int32))
        np.testing.assert_array_equal(got["veg_type"], _arr(rec["veg_type"], np.int32))


def test_golden_laminar_resistance_f64() -> None:
    case = GOLDEN["laminar_res"]
    inp = case["inputs"]
    got_w = diagnose_drydep_laminar_resistance(
        _arr(inp["ustar"]),
        _arr(inp["diffusivity_ratio"]),
        scheme="wesely",
    )
    np.testing.assert_allclose(got_w, _arr(case["wesely"]), rtol=1e-11, atol=1e-12)

    got_gc = diagnose_drydep_laminar_resistance(
        _arr(inp["ustar"]),
        _arr(inp["diffusivity_ratio"]),
        ts=_arr(inp["ts"]),
        pressure=_arr(inp["pressure"]),
        molar_mass=_arr(inp["molar_mass"]),
        scheme="geos_chem",
    )
    np.testing.assert_allclose(got_gc, _arr(case["geos_chem"]), rtol=1e-11, atol=1e-12)


def test_golden_surface_resistance_f64() -> None:
    case = GOLDEN["surf_res"]
    inp = case["inputs"]
    ts = _arr(inp["ts"])
    fso = _arr(inp["solar_rad"])
    rsto = _arr(inp["rsto"])
    tile = _arr(inp["tile"], np.int32)
    tile_nw = _arr(inp["tile_nowet"], np.int32)
    sea = _arr(inp["season_we"], np.int32)
    veg = _arr(inp["veg_type"], np.int32)
    lai = _arr(inp["lai"])
    csza = _arr(inp["cos_sza"])
    pres = _arr(inp["pressure"])

    for sp_name, spec in case["species"].items():
        kw = dict(
            species=sp_name,
            henry=float(spec["henry"]),
            henry_exp=float(spec["henry_exp"]),
            diffusivity_ratio=float(spec["diffusivity_ratio"]),
            reactivity=float(spec["reactivity"]),
            molar_mass=float(spec["molar_mass"]),
        )
        got_w = diagnose_drydep_surface_resistance(
            ts, fso, rsto, tile, tile_nw, veg, season_we=sea, scheme="wesely", **kw
        )
        np.testing.assert_allclose(
            got_w, _arr(spec["rc"]["wesely"]), rtol=1e-11, atol=1e-12
        )

        got_gc = diagnose_drydep_surface_resistance(
            ts, fso, rsto, tile, tile_nw, veg, lai=lai, scheme="geos_chem", **kw
        )
        np.testing.assert_allclose(
            got_gc, _arr(spec["rc"]["geos_chem"]), rtol=1e-11, atol=1e-12
        )

        for kchem, key in [(3, "geos_chem_v2_k3"), (4, "geos_chem_v2_k4")]:
            got_v2 = diagnose_drydep_surface_resistance(
                ts,
                fso,
                rsto,
                tile,
                tile_nw,
                veg,
                lai=lai,
                cos_sza=csza,
                pressure=pres,
                kchem_drydep=kchem,
                scheme="geos_chem_v2",
                **kw,
            )
            np.testing.assert_allclose(
                got_v2, _arr(spec["rc"][key]), rtol=1e-11, atol=1e-12
            )


def test_golden_gas_dry_deposition_velocity_f64() -> None:
    case = GOLDEN["gas_drydep"]
    inp = case["inputs"]
    for label, run in case["cases"].items():
        got = diagnose_gas_dry_deposition_velocity(
            _arr(inp["tile_fracs"]),
            _arr(inp["lat"]),
            _arr(inp["pcvl"]),
            _arr(inp["pcvh"]),
            _arr(inp["plail"]),
            _arr(inp["plaih"]),
            _arr(inp["ktvl"], np.int32),
            _arr(inp["ktvh"], np.int32),
            _arr(inp["pcrl"]),
            _arr(inp["pcrh"]),
            _arr(inp["pcrhs"]),
            _arr(inp["ts"]),
            _arr(inp["solar_rad"]),
            _arr(inp["kclev"]),
            _arr(inp["ustar"]),
            pressure=_arr(inp["pressure"]),
            cos_sza=_arr(inp["cos_sza"]),
            month=int(inp["month"]),
            species=str(run["species"]),
            henry=float(run["henry"]),
            henry_exp=float(run["henry_exp"]),
            diffusivity_ratio=float(run["diffusivity_ratio"]),
            reactivity=float(run["reactivity"]),
            molar_mass=float(run["molar_mass"]),
            kchem_drydep=int(run["kchem_drydep"]),
            scheme=str(run["scheme"]),
            axis=-1,
        )
        np.testing.assert_allclose(
            got,
            _arr(run["v_dep"]),
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"DEPVEL mismatch for {label!r}",
        )


# ---------------------------------------------------------------------------
# 2. float32, NaN propagation, zero-length, strided slices
# ---------------------------------------------------------------------------


def test_f32_nan_zero_length_and_strided_behavior() -> None:
    case = GOLDEN["eqsam4clim"]
    inp = case["inputs"]
    res32 = diagnose_eqsam4clim(
        _arr(inp["pressure"], np.float32),
        _arr(inp["temperature"], np.float32),
        _arr(inp["rh"], np.float32),
        nh4=_arr(inp["nh4"], np.float32),
        so4=_arr(inp["so4"], np.float32),
        no3=_arr(inp["no3"], np.float32),
    )
    assert res32["aer_water"].dtype == np.float32
    assert np.all(np.isfinite(res32["aer_water"]))

    # Non-contiguous strided views on settling + laminar + aerosol drydep
    v_case = GOLDEN["vgrav"]
    dp_rev = _arr(v_case["diameter"])[::-1]
    sg_rev = _arr(v_case["sigma"])[::-1]
    dv_rev = _arr(v_case["dvisc"])[::-1]
    mf_rev = _arr(v_case["mfpa"])[::-1]
    rp_rev = _arr(v_case["rho_p"])[::-1]
    v_s = diagnose_aerosol_gravitational_settling(
        dp_rev[::2], sg_rev[::2], dv_rev[::2], mf_rev[::2], rp_rev[::2], moment=3
    )
    assert v_s.dtype == np.float64 and np.all(np.isfinite(v_s))

    lam_inp = GOLDEN["laminar_res"]["inputs"]
    lam_ref = diagnose_drydep_laminar_resistance(
        _arr(lam_inp["ustar"]),
        _arr(lam_inp["diffusivity_ratio"]),
        ts=_arr(lam_inp["ts"]),
        pressure=_arr(lam_inp["pressure"]),
        molar_mass=_arr(lam_inp["molar_mass"]),
        scheme="geos_chem",
    )
    lam_s = diagnose_drydep_laminar_resistance(
        _arr(lam_inp["ustar"])[::-2],
        _arr(lam_inp["diffusivity_ratio"])[::-2],
        ts=_arr(lam_inp["ts"])[::-2],
        pressure=_arr(lam_inp["pressure"])[::-2],
        molar_mass=_arr(lam_inp["molar_mass"])[::-2],
        scheme="geos_chem",
    )
    assert lam_s.dtype == np.float64
    np.testing.assert_allclose(lam_s, lam_ref[::-2], rtol=1e-12, atol=1e-12)

    ad_case = GOLDEN["aerosol_drydepvel"]
    ad_inp = ad_case["inputs"]
    ad_ra = np.full(len(ad_inp["rho_p"]), 25.0, dtype=np.float64)
    ad_ref = diagnose_aerosol_dry_deposition_velocity(
        _arr(ad_inp["season_we"], np.int32),
        _arr(ad_inp["veg_zh"], np.int32),
        _arr(ad_inp["rho_p"]),
        _arr(ad_inp["wet_diameter"]),
        _arr(ad_inp["sigma"]),
        _arr(ad_inp["z0m"]),
        _arr(ad_inp["ustar"]),
        _arr(ad_inp["temperature"]),
        _arr(ad_inp["rho_air"]),
        veg_ifs=_arr(ad_inp["veg_ifs"], np.int32),
        lai=_arr(ad_inp["lai"]),
        dust_rebound=_arr(ad_inp["dust_rebound"]),
        ra=ad_ra,
        scheme="zhang14",
    )
    ad_strided = diagnose_aerosol_dry_deposition_velocity(
        _arr(ad_inp["season_we"], np.int32)[::-2],
        _arr(ad_inp["veg_zh"], np.int32)[::-2],
        _arr(ad_inp["rho_p"])[::-2],
        _arr(ad_inp["wet_diameter"])[::-2],
        _arr(ad_inp["sigma"])[::-2],
        _arr(ad_inp["z0m"])[::-2],
        _arr(ad_inp["ustar"])[::-2],
        _arr(ad_inp["temperature"])[::-2],
        _arr(ad_inp["rho_air"])[::-2],
        veg_ifs=_arr(ad_inp["veg_ifs"], np.int32)[::-2],
        lai=_arr(ad_inp["lai"])[::-2],
        dust_rebound=_arr(ad_inp["dust_rebound"])[::-2],
        ra=ad_ra[::-2],
        scheme="zhang14",
    )
    np.testing.assert_allclose(
        ad_strided["deposition_velocity"],
        ad_ref["deposition_velocity"][::-2],
        rtol=1e-12,
        atol=1e-12,
    )

    # Mixed float32 + int32 precision preservation (must NOT silently upcast to float64)
    ad32 = diagnose_aerosol_dry_deposition_velocity(
        _arr(ad_inp["season_we"], np.int32),
        _arr(ad_inp["veg_zh"], np.int32),
        _arr(ad_inp["rho_p"], np.float32),
        _arr(ad_inp["wet_diameter"], np.float32),
        _arr(ad_inp["sigma"], np.float32),
        _arr(ad_inp["z0m"], np.float32),
        _arr(ad_inp["ustar"], np.float32),
        _arr(ad_inp["temperature"], np.float32),
        _arr(ad_inp["rho_air"], np.float32),
        veg_ifs=_arr(ad_inp["veg_ifs"], np.int32),
        lai=_arr(ad_inp["lai"], np.float32),
        dust_rebound=_arr(ad_inp["dust_rebound"], np.float32),
        ra=ad_ra.astype(np.float32),
        scheme="zhang14",
    )
    assert ad32["surface_resistance"].dtype == np.float32
    assert ad32["deposition_velocity"].dtype == np.float32

    sl_case = GOLDEN["season_landuse"]
    sl32 = diagnose_drydep_season_landuse(
        _arr(sl_case["inputs"]["lat"], np.float32),
        _arr(sl_case["inputs"]["tile"], np.int32),
        _arr(sl_case["inputs"]["veg_ifs"], np.int32),
        month=7,
        day=15,
        scheme="wesely",
    )
    assert sl32["season"].dtype == np.int32 and sl32["veg_type"].dtype == np.int32

    sr_case = GOLDEN["surf_res"]["inputs"]
    sr32 = diagnose_drydep_surface_resistance(
        _arr(sr_case["ts"], np.float32),
        _arr(sr_case["solar_rad"], np.float32),
        _arr(sr_case["rsto"], np.float32),
        _arr(sr_case["tile"], np.int32),
        _arr(sr_case["tile_nowet"], np.int32),
        _arr(sr_case["veg_type"], np.int32),
        species="O3",
        lai=_arr(sr_case["lai"], np.float32),
        cos_sza=_arr(sr_case["cos_sza"], np.float32),
        pressure=_arr(sr_case["pressure"], np.float32),
        kchem_drydep=3,
        scheme="geos_chem_v2",
    )
    assert sr32.dtype == np.float32 and np.all(np.isfinite(sr32))

    # NaN propagation (EQSAM IFS frac_ca1/frac_ca2, surf_res, gas_drydep scalars)
    t_nan = np.array([290.0, np.nan, 285.0], dtype=np.float64)
    p_arr = np.array([101325.0, 95000.0, 90000.0], dtype=np.float64)
    rh_arr = np.array([0.8, 0.7, 0.6], dtype=np.float64)
    eq_nan = diagnose_eqsam4clim(p_arr, t_nan, rh_arr, so4=np.full(3, 1e-8))
    assert np.isnan(eq_nan["ph"][1]) and np.isfinite(eq_nan["ph"][0])

    ifs_case = GOLDEN["eqsam4clim_ifs"]["inputs"]
    ifs_ca_nan = diagnose_eqsam4clim_ifs(
        _arr(ifs_case["pressure"]),
        _arr(ifs_case["temperature"]),
        _arr(ifs_case["rho"]),
        _arr(ifs_case["dz"]),
        _arr(ifs_case["dp"]),
        _arr(ifs_case["rh"]),
        _arr(ifs_case["so4"]),
        _arr(ifs_case["no3_1"]),
        _arr(ifs_case["no3_2"]),
        _arr(ifs_case["nh4"]),
        _arr(ifs_case["nh3"]),
        _arr(ifs_case["hno3"]),
        frac_ca1=np.full_like(_arr(ifs_case["frac_ca1"]), np.nan),
        frac_ca2=_arr(ifs_case["frac_ca2"]),
        axis=-1,
    )
    assert np.all(np.isnan(ifs_ca_nan["ptnh4"][..., 10:]))
    assert np.all(np.isnan(ifs_ca_nan["pfnh4"]))

    rb_nan = diagnose_drydep_laminar_resistance(
        np.array([0.3, np.nan], dtype=np.float64),
        np.array([1.6, 1.6], dtype=np.float64),
    )
    assert np.isfinite(rb_nan[0]) and np.isnan(rb_nan[1])

    rc_nan = diagnose_drydep_surface_resistance(
        np.array([292.0, np.nan], dtype=np.float64),
        np.array([400.0, 400.0], dtype=np.float64),
        np.array([150.0, 150.0], dtype=np.float64),
        np.array([4, 4], dtype=np.int32),
        np.array([4, 4], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        lai=np.array([2.5, 2.5], dtype=np.float64),
        cos_sza=np.array([0.7, 0.7], dtype=np.float64),
        pressure=np.array([101000.0, 101000.0], dtype=np.float64),
        kchem_drydep=3,
        scheme="geos_chem_v2",
    )
    assert np.isfinite(rc_nan[0]) and np.isnan(rc_nan[1])

    vd_zero_tile = diagnose_gas_dry_deposition_velocity(
        np.zeros((2, 8), dtype=np.float64),
        np.array([0.7, 0.5]),
        np.array([0.7, 0.7]),
        np.array([0.3, 0.3]),
        np.array([2.0, 2.0]),
        np.array([3.0, 3.0]),
        np.array([1, 1], dtype=np.int32),
        np.array([3, 3], dtype=np.int32),
        np.array([150.0, 150.0]),
        np.array([200.0, 200.0]),
        np.array([400.0, 400.0]),
        np.array([292.0, 292.0]),
        np.array([450.0, 450.0]),
        np.array([0.02, 0.02]),
        np.array([0.35, 0.35]),
        pressure=np.array([101000.0, 101000.0]),
        cos_sza=np.array([0.7, 0.7]),
        henry=float("nan"),
        kchem_drydep=3,
        scheme="geos_chem",
        axis=-1,
    )
    assert np.all(np.isnan(vd_zero_tile))

    # Zero-length inputs
    empty = np.empty((0,), dtype=np.float64)
    empty_i = np.empty((0,), dtype=np.int32)
    assert diagnose_aerosol_gravitational_settling(
        empty, empty, empty, empty, empty
    ).shape == (0,)
    assert diagnose_drydep_laminar_resistance(empty, empty).shape == (0,)
    assert diagnose_drydep_season_landuse(empty, empty_i, empty_i)["season"].shape == (
        0,
    )
    assert diagnose_aerosol_dry_deposition_velocity(
        empty_i,
        empty_i,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        veg_ifs=empty_i,
        scheme="zhang14",
    )["deposition_velocity"].shape == (0,)
    assert diagnose_drydep_surface_resistance(
        empty, empty, empty, empty_i, empty_i, empty_i, scheme="wesely"
    ).shape == (0,)

    ifs_empty = diagnose_eqsam4clim_ifs(
        *(np.empty((0, 4), dtype=np.float64) for _ in range(12)),
        axis=-1,
    )
    assert ifs_empty["ptnh4"].shape == (0, 4)
    assert ifs_empty["pfnh4"].shape == (0,)


# ---------------------------------------------------------------------------
# 3. Xarray DataArray/Dataset and Lazy Dask Execution
# ---------------------------------------------------------------------------


def test_xarray_and_lazy_dask_support() -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    case = GOLDEN["gas_drydep"]
    inp = case["inputs"]
    run = case["cases"]["geos_chem_k3_o3"]

    tile_fracs = xr.DataArray(
        da.from_array(_arr(inp["tile_fracs"]), chunks=(2, 8)),
        dims=("col", "tile"),
        coords={"col": np.arange(5)},
    )
    lat = xr.DataArray(da.from_array(_arr(inp["lat"]), chunks=(2,)), dims=("col",))

    def _c(name: str, dt: object = np.float64) -> xr.DataArray:
        return xr.DataArray(
            da.from_array(_arr(inp[name], dt), chunks=(2,)), dims=("col",)
        )

    lazy_v = diagnose_gas_dry_deposition_velocity(
        tile_fracs,
        lat,
        _c("pcvl"),
        _c("pcvh"),
        _c("plail"),
        _c("plaih"),
        _c("ktvl", np.int32),
        _c("ktvh", np.int32),
        _c("pcrl"),
        _c("pcrh"),
        _c("pcrhs"),
        _c("ts"),
        _c("solar_rad"),
        _c("kclev"),
        _c("ustar"),
        pressure=_c("pressure"),
        cos_sza=_c("cos_sza"),
        month=int(inp["month"]),
        species="O3",
        henry=0.01,
        henry_exp=2300.0,
        diffusivity_ratio=1.6,
        reactivity=1.0,
        molar_mass=0.048,
        kchem_drydep=3,
        scheme="geos_chem",
        tile_dim="tile",
    )
    assert hasattr(lazy_v.data, "dask")
    assert lazy_v.dims == ("col",)
    np.testing.assert_allclose(
        lazy_v.compute().values, _arr(run["v_dep"]), rtol=1e-11, atol=1e-12
    )

    # Xarray Dataset return on eqsam4clim
    ds = diagnose_eqsam4clim(
        xr.DataArray([101325.0, 95000.0], dims=("pt",), coords={"pt": [0, 1]}),
        xr.DataArray([290.0, 285.0], dims=("pt",)),
        xr.DataArray([0.85, 0.70], dims=("pt",)),
        so4=xr.DataArray([3e-8, 2e-8], dims=("pt",)),
        nh4=xr.DataArray([6e-8, 4e-8], dims=("pt",)),
        no3=xr.DataArray([4e-8, 2e-8], dims=("pt",)),
    )
    assert isinstance(ds, xr.Dataset)
    assert "aer_water" in ds and "history" in ds.attrs


# ---------------------------------------------------------------------------
# 4. Constants Contract, Validation, Sensitivity & Lazy Re-Exports
# ---------------------------------------------------------------------------


def test_constants_exposure_validation_and_sensitivity() -> None:
    ec = Eqsam4ClimConstants()
    assert ec.is_default
    assert ec.overrides() == {}
    ec_rep = ec.replace(gamma_hno3=0.05)
    assert not ec_rep.is_default
    assert ec_rep.overrides() == {"gamma_hno3": 0.05}
    assert Eqsam4ClimConstants.from_mapping(ec_rep.to_dict()) == ec_rep
    assert pickle.loads(pickle.dumps(ec_rep)) == ec_rep
    assert "Eqsam4ClimConstants" in repr(ec_rep)

    with pytest.raises(ValueError):
        Eqsam4ClimConstants(rh_min=0.95, rh_max=0.90)
    with pytest.raises(ValueError):
        Eqsam4ClimConstants(gamma_hno3=-0.1)

    dc = DryDepositionConstants()
    assert dc.is_default
    assert dc.overrides() == {}
    dc_rep = dc.replace(rsmax=2500.0, ppkarman=0.41)
    assert not dc_rep.is_default
    assert dc_rep.overrides() == {"rsmax": 2500.0, "ppkarman": 0.41}
    assert DryDepositionConstants.from_mapping(dc_rep.to_dict()) == dc_rep
    assert pickle.loads(pickle.dumps(dc_rep)) == dc_rep
    assert "DryDepositionConstants" in repr(dc_rep)

    with pytest.raises(ValueError):
        DryDepositionConstants(ppkarman=0.0)
    with pytest.raises(ValueError):
        DryDepositionConstants(min_tile_frac=1.5)

    # Sensitivity: modifying rho_water alters EQSAM water/GF; modifying ppkarman alters Rb
    e_def = diagnose_eqsam4clim(
        np.array([101325.0]),
        np.array([293.15]),
        np.array([0.85]),
        nh4=np.array([8e-8]),
        so4=np.array([3e-8]),
        no3=np.array([6e-8]),
    )
    e_mod = diagnose_eqsam4clim(
        np.array([101325.0]),
        np.array([293.15]),
        np.array([0.85]),
        nh4=np.array([8e-8]),
        so4=np.array([3e-8]),
        no3=np.array([6e-8]),
        eqsam_constants={"rho_h2o": 1200.0},
    )
    assert not np.allclose(e_mod["growth_factor"], e_def["growth_factor"])

    rb_def = diagnose_drydep_laminar_resistance(np.array([0.4]), np.array([1.6]))
    rb_mod = diagnose_drydep_laminar_resistance(
        np.array([0.4]),
        np.array([1.6]),
        drydep_constants={"ppkarman": 0.5},
    )
    assert not np.allclose(rb_mod, rb_def)

    # New constants exposure checks (keq_ano_ref & rmes_reactivity_coeff / zh14_lai_exp_coeff)
    e_keq = diagnose_eqsam4clim(
        np.array([101325.0]),
        np.array([293.15]),
        np.array([0.45]),
        nh4=np.array([8e-7]),
        so4=np.array([1e-7]),
        no3=np.array([6e-7]),
        eqsam_constants={"keq_ano_ref": 1.0e-4},
    )
    assert not np.allclose(
        e_keq["hno3_gas"],
        diagnose_eqsam4clim(
            np.array([101325.0]),
            np.array([293.15]),
            np.array([0.45]),
            nh4=np.array([8e-7]),
            so4=np.array([1e-7]),
            no3=np.array([6e-7]),
        )["hno3_gas"],
    )

    rc_def = diagnose_drydep_surface_resistance(
        np.array([292.0]),
        np.array([400.0]),
        np.array([150.0]),
        np.array([4], np.int32),
        np.array([4], np.int32),
        np.array([2], np.int32),
        lai=np.array([2.5]),
        cos_sza=np.array([0.7]),
        pressure=np.array([101000.0]),
        kchem_drydep=3,
        scheme="geos_chem_v2",
    )
    rc_mod = diagnose_drydep_surface_resistance(
        np.array([292.0]),
        np.array([400.0]),
        np.array([150.0]),
        np.array([4], np.int32),
        np.array([4], np.int32),
        np.array([2], np.int32),
        lai=np.array([2.5]),
        cos_sza=np.array([0.7]),
        pressure=np.array([101000.0]),
        kchem_drydep=3,
        scheme="geos_chem_v2",
        drydep_constants={"rmes_reactivity_coeff": 25.0},
    )
    assert not np.allclose(rc_mod, rc_def)


def test_invalid_arguments_and_lazy_reexports() -> None:
    with pytest.raises(ValueError, match="scheme"):
        diagnose_aerosol_dry_deposition_velocity(
            np.array([1], np.int32),
            np.array([1], np.int32),
            np.array([1760.0]),
            np.array([2e-7]),
            np.array([1.6]),
            np.array([0.1]),
            np.array([0.3]),
            np.array([290.0]),
            np.array([1.2]),
            scheme="bad_scheme",
        )
    with pytest.raises(ValueError, match="moment"):
        diagnose_aerosol_gravitational_settling(
            np.array([2e-7]),
            np.array([1.6]),
            np.array([1.8e-5]),
            np.array([6.6e-8]),
            np.array([1760.0]),
            moment=2,
        )
    with pytest.raises(ValueError, match="month"):
        diagnose_drydep_season_landuse(
            np.array([0.5]), np.array([4], np.int32), np.array([2], np.int32), month=13
        )
    with pytest.raises(ValueError, match="geos_chem"):
        diagnose_drydep_laminar_resistance(
            np.array([0.3]), np.array([1.6]), scheme="geos_chem"
        )
    with pytest.raises(ValueError, match="geos_chem_v2"):
        diagnose_drydep_surface_resistance(
            np.array([290.0]),
            np.array([300.0]),
            np.array([100.0]),
            np.array([4], np.int32),
            np.array([4], np.int32),
            np.array([2], np.int32),
            kchem_drydep=3,
            scheme="geos_chem_v2",
        )

    # Strict TypeError for float/bool passed to integer index arrays
    for bad_idx in ([1.5], np.array([True])):
        with pytest.raises(TypeError):
            diagnose_aerosol_dry_deposition_velocity(
                bad_idx,
                np.array([1], np.int32),
                np.array([1760.0]),
                np.array([2e-7]),
                np.array([1.6]),
                np.array([0.1]),
                np.array([0.3]),
                np.array([290.0]),
                np.array([1.2]),
            )
        with pytest.raises(TypeError):
            diagnose_drydep_season_landuse(
                np.array([0.5]), bad_idx, np.array([2], np.int32), month=6
            )
        with pytest.raises(TypeError):
            diagnose_drydep_surface_resistance(
                np.array([290.0]),
                np.array([300.0]),
                np.array([100.0]),
                bad_idx,
                np.array([4], np.int32),
                np.array([2], np.int32),
                scheme="wesely",
            )

    # Omitted veg_ifs rejected for zhang14; empty n == 0 validates month / kchem_drydep
    with pytest.raises(ValueError, match="veg_ifs"):
        diagnose_aerosol_dry_deposition_velocity(
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            scheme="zhang14",
        )
    with pytest.raises(ValueError, match="month"):
        diagnose_drydep_season_landuse(
            np.empty(0), np.empty(0, np.int32), np.empty(0, np.int32), month=13
        )
    with pytest.raises(ValueError, match="kchem_drydep"):
        diagnose_drydep_surface_resistance(
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            kchem_drydep=2,
            scheme="geos_chem_v2",
        )
    with pytest.raises(ValueError, match="kchem_drydep"):
        diagnose_gas_dry_deposition_velocity(
            np.empty((8, 0)),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            pressure=np.empty(0),
            kchem_drydep=5,
            scheme="geos_chem",
            axis=-1,
        )

    assert AEROSOL_DRYDEP_SCHEMES == ("zhang01", "zhang14", "emerson20")
    assert DRYDEP_SEASON_SCHEMES == ("wesely", "zhang", "zhang_one")
    assert DRYDEP_LAMINAR_SCHEMES == ("wesely", "geos_chem")
    assert DRYDEP_SURF_SCHEMES == ("wesely", "geos_chem", "geos_chem_v2")
    assert GAS_DRYDEP_SCHEMES == ("wesely", "geos_chem")

    assert fullpos.Eqsam4ClimConstants is Eqsam4ClimConstants
    assert fullpos.DryDepositionConstants is DryDepositionConstants
    assert fp_api.Eqsam4ClimConstants is Eqsam4ClimConstants
    assert fp_api.DryDepositionConstants is DryDepositionConstants
    assert fp_physics.diagnose_eqsam4clim is diagnose_eqsam4clim
    assert (
        fp_ad.diagnose_gas_dry_deposition_velocity
        is diagnose_gas_dry_deposition_velocity
    )


def test_wesely_urban_tile_10_eqsam4clim_nan_pad_and_drydep_tile_dim() -> None:
    """Regression coverage for Wesely tile 10, EQSAM4clim-IFS NaN pad, and xarray tile_dim inference."""
    import xarray as xr

    rc_urban = fp_physics.diagnose_drydep_surface_resistance(
        np.array([290.0]),
        np.array([300.0]),
        np.array([150.0]),
        np.array([10], dtype=np.int32),
        np.array([10], dtype=np.int32),
        np.array([8], dtype=np.int32),
        species="O3",
        scheme="wesely",
    )
    rc_bare = fp_physics.diagnose_drydep_surface_resistance(
        np.array([290.0]),
        np.array([300.0]),
        np.array([150.0]),
        np.array([8], dtype=np.int32),
        np.array([8], dtype=np.int32),
        np.array([8], dtype=np.int32),
        species="O3",
        scheme="wesely",
    )
    assert np.isfinite(rc_urban[0]) and rc_urban[0] > 0.0
    np.testing.assert_allclose(rc_urban, rc_bare, rtol=1e-11, atol=1e-12)

    tf = np.zeros((10, 1), dtype=np.float64)
    tf[9, 0] = 1.0
    s1 = np.ones(1, dtype=np.float64)
    i1 = np.ones(1, dtype=np.int32)
    vd_urban = fp_physics.diagnose_gas_dry_deposition_velocity(
        tf,
        s1 * 45.0,
        s1 * 0.1,
        s1 * 0.1,
        s1 * 1.0,
        s1 * 1.0,
        i1,
        i1,
        s1 * 100.0,
        s1 * 100.0,
        s1 * 200.0,
        s1 * 290.0,
        s1 * 400.0,
        s1 * 0.02,
        s1 * 0.3,
        species="O3",
        scheme="wesely",
        axis=0,
    )
    assert np.isfinite(vd_urban[0]) and vd_urban[0] > 0.0

    # DataArray tile_dim inference without explicit tile_dim=...
    tf_da = xr.DataArray(np.full((2, 10), 0.1), dims=("col", "tile"))
    s_da = xr.DataArray(np.ones(2), dims=("col",))
    i_da = xr.DataArray(np.ones(2, dtype=np.int32), dims=("col",))
    vd_da = fp_physics.diagnose_gas_dry_deposition_velocity(
        tf_da,
        s_da * 0.5,
        s_da * 0.1,
        s_da * 0.1,
        s_da * 1.0,
        s_da * 1.0,
        i_da,
        i_da,
        s_da * 100.0,
        s_da * 100.0,
        s_da * 200.0,
        s_da * 290.0,
        s_da * 400.0,
        s_da * 0.02,
        s_da * 0.3,
        species="O3",
        scheme="wesely",
    )
    assert vd_da.dims == ("col",) and bool(np.all(np.isfinite(vd_da.values)))

    # EQSAM4clim-IFS lowest-level NaN must propagate into pad while low-ion skips yield 0.0
    ez = np.full((2, 1), 1e-9)
    eq_nan = fp_physics.diagnose_eqsam4clim_ifs(
        np.array([[85000.0], [np.nan]]),
        np.array([[270.0], [288.0]]),
        np.array([[1.1], [1.2]]),
        np.array([[500.0], [500.0]]),
        np.array([[5000.0], [5000.0]]),
        np.array([[0.7], [0.8]]),
        ez,
        ez,
        ez,
        ez,
        ez,
        ez,
        trop_offset=0,
        axis=0,
    )
    assert np.isnan(eq_nan["pad"][0]) and np.isnan(eq_nan["pfnh4"][0])

    ez0 = np.zeros((2, 1))
    eq_low = fp_physics.diagnose_eqsam4clim_ifs(
        np.array([[85000.0], [95000.0]]),
        np.array([[270.0], [288.0]]),
        np.array([[1.1], [1.2]]),
        np.array([[500.0], [500.0]]),
        np.array([[5000.0], [5000.0]]),
        np.array([[0.7], [0.8]]),
        ez0,
        ez0,
        ez0,
        ez0,
        ez0,
        ez0,
        trop_offset=0,
        axis=0,
    )
    assert eq_low["pad"][0] == 0.0

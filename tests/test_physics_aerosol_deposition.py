"""Golden OpenIFS CY50R1 parity and contract tests for EQSAM4clim and deposition."""

from __future__ import annotations

from pathlib import Path
import pickle
import sys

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

    # NaN propagation
    t_nan = np.array([290.0, np.nan, 285.0], dtype=np.float64)
    p_arr = np.array([101325.0, 95000.0, 90000.0], dtype=np.float64)
    rh_arr = np.array([0.8, 0.7, 0.6], dtype=np.float64)
    eq_nan = diagnose_eqsam4clim(p_arr, t_nan, rh_arr, so4=np.full(3, 1e-8))
    assert np.isnan(eq_nan["ph"][1]) and np.isfinite(eq_nan["ph"][0])

    rb_nan = diagnose_drydep_laminar_resistance(
        np.array([0.3, np.nan], dtype=np.float64),
        np.array([1.6, 1.6], dtype=np.float64),
    )
    assert np.isfinite(rb_nan[0]) and np.isnan(rb_nan[1])

    # Zero-length inputs
    empty = np.empty((0,), dtype=np.float64)
    empty_i = np.empty((0,), dtype=np.int32)
    assert diagnose_aerosol_gravitational_settling(empty, empty, empty, empty, empty).shape == (0,)
    assert diagnose_drydep_laminar_resistance(empty, empty).shape == (0,)
    assert diagnose_drydep_season_landuse(empty, empty_i, empty_i)["season"].shape == (0,)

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
    np.testing.assert_allclose(lazy_v.compute().values, _arr(run["v_dep"]), rtol=1e-11, atol=1e-12)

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
    assert fp_ad.diagnose_gas_dry_deposition_velocity is diagnose_gas_dry_deposition_velocity

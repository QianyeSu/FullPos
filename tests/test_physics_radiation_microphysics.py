"""Unit and integration tests for OpenIFS CY50R1 solar geometry, effective radius, and CDNC activation."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import pytest

import fullpos._physics as _phys_pkg
import fullpos._physics.radiation_microphysics as rm_mod
import fullpos.native as native_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa
from fullpos._resource_budget import PlannerPolicy, ResourceBudget


def _has_rad_micro_native() -> bool:
    try:
        native_mod.load_native_fn("physics_diagnose_cos_sza")
        native_mod.load_native_fn("physics_diagnose_liquid_effective_radius")
        native_mod.load_native_fn("physics_diagnose_ice_effective_radius")
        native_mod.load_native_fn("physics_diagnose_cdnc_activation")
        native_mod.load_native_fn("physics_diagnose_cdnc_activation_climatology")
        native_mod.load_native_fn("SolarZenithConstants")
        native_mod.load_native_fn("LiquidEffectiveRadiusConstants")
        native_mod.load_native_fn("IceEffectiveRadiusConstants")
        native_mod.load_native_fn("CdncActivationConstants")
    except Exception:
        return False
    return True


def _synthetic_rad_micro_state(dtype: Any = np.float64) -> dict[str, Any]:
    nlev, ncol = 4, 3
    p = np.repeat(
        np.array([25000.0, 50000.0, 75000.0, 95000.0], dtype=dtype)[:, None],
        ncol,
        axis=1,
    )
    paph = np.zeros((nlev + 1, ncol), dtype=dtype)
    paph[0, :] = dtype(10000.0)
    paph[1:-1, :] = dtype(0.5) * (p[:-1, :] + p[1:, :])
    paph[-1, :] = dtype(101325.0)
    t = np.repeat(
        np.array([220.0, 250.0, 272.0, 285.0], dtype=dtype)[:, None], ncol, axis=1
    )
    q = np.repeat(
        np.array([2.0e-5, 5.0e-4, 4.0e-3, 1.0e-2], dtype=dtype)[:, None], ncol, axis=1
    )
    cc = np.array(
        [
            [0.4, 0.0, 0.5],
            [0.6, 0.2, 0.0],
            [0.8, 0.0, 0.7],
            [0.9, 0.1, 0.5],
        ],
        dtype=dtype,
    )
    ql = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0e-5, 0.0, 0.0],
            [2.0e-4, 0.0, 1.5e-4],
            [3.5e-4, 5.0e-5, 2.5e-4],
        ],
        dtype=dtype,
    )
    qr = np.zeros_like(ql)
    qr[-1, 0] = dtype(5.0e-5)
    qi = np.array(
        [
            [5.0e-5, 0.0, 3.0e-5],
            [2.0e-5, 1.0e-5, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=dtype,
    )
    qs = np.zeros_like(qi)
    qs[0, 2] = dtype(2.0e-5)

    land = np.array([0.0, 1.0, 0.2], dtype=dtype)
    sin_lat = np.array([0.0, 0.7, -0.4], dtype=dtype)
    lon_rad = np.array([0.0, 1.5, 4.2], dtype=dtype)
    ccn_sea = np.array([80.0, 90.0, 110.0], dtype=dtype)
    ccn_land = np.array([700.0, 1100.0, 850.0], dtype=dtype)

    species = {
        "aero_ss": np.full((nlev, ncol), 1.5e-9, dtype=dtype),
        "aero_om": np.full((nlev, ncol), 2.5e-9, dtype=dtype),
        "aero_bc": np.full((nlev, ncol), 4.0e-10, dtype=dtype),
        "aero_su": np.full((nlev, ncol), 3.0e-9, dtype=dtype),
        "aero_du": np.full((nlev, ncol), 1.2e-9, dtype=dtype),
    }
    qaer = {
        "qaer_su": np.full((nlev, ncol), 0.008, dtype=dtype),
        "qaer_ss": np.full((nlev, ncol), 0.004, dtype=dtype),
        "qaer_dd": np.full((nlev, ncol), 0.002, dtype=dtype),
        "qaer_bc": np.full((nlev, ncol), 0.001, dtype=dtype),
    }
    return {
        "nlev": nlev,
        "ncol": ncol,
        "p": p,
        "paph": paph,
        "t": t,
        "q": q,
        "cc": cc,
        "ql": ql,
        "qr": qr,
        "qi": qi,
        "qs": qs,
        "land": land,
        "sin_lat": sin_lat,
        "lon_rad": lon_rad,
        "ccn_sea": ccn_sea,
        "ccn_land": ccn_land,
        "species": species,
        "qaer": qaer,
    }


def test_lazy_imports_and_public_exports() -> None:
    expected = {
        "CdncActivationConstants",
        "IceEffectiveRadiusConstants",
        "LiquidEffectiveRadiusConstants",
        "SolarZenithConstants",
        "diagnose_cdnc_activation",
        "diagnose_cdnc_activation_climatology",
        "diagnose_cos_sza",
        "diagnose_ice_effective_radius",
        "diagnose_liquid_effective_radius",
    }
    assert expected.issubset(set(fp_physics.__all__))
    assert expected.issubset(set(_phys_pkg.__all__))
    for name in expected:
        assert hasattr(xa.FullposDataArrayAccessor, name) or name.endswith("Constants")
        assert hasattr(xa.FullposDatasetAccessor, name) or name.endswith("Constants")

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    code = (
        "import sys; import fullpos; import fullpos.physics; "
        "loaded = {m for m in ('numpy', 'xarray', 'pandas', 'dask') if m in sys.modules}; "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True, env=env)


def test_budget_policy_resolution_and_aerosol_helpers() -> None:
    assert rm_mod._resolve_budget_and_policy(None, None, None, None) is None
    pol = PlannerPolicy(slab_budget_fraction=0.5)
    b = rm_mod._resolve_budget_and_policy(
        ResourceBudget(max_mem="128MiB"),
        pol,
        None,
        True,
    )
    assert b is not None
    assert b.policy == pol
    assert b.clamp_low_ram is True

    # Verify 11-species sequence mapping matches NAECLSS=1, NAECLDU=4, NAECLOM=7, NAECLBC=9, NAECLSU=11
    seq11 = list(range(11))
    ss, om, bc, su, du = rm_mod._resolve_prog_aerosols(
        seq11,
        {
            "aero_ss": None,
            "aero_om": None,
            "aero_bc": None,
            "aero_su": None,
            "aero_du": None,
        },
    )
    assert (ss, om, bc, su, du) == (0, 6, 8, 10, 3)

    with pytest.raises(ValueError, match="missing aerosol"):
        rm_mod._resolve_prog_aerosols(
            None,
            {
                "aero_ss": 1,
                "aero_om": None,
                "aero_bc": None,
                "aero_su": None,
                "aero_du": None,
            },
        )
    with pytest.raises(ValueError, match="at least 4"):
        rm_mod._resolve_clim_qaer(
            [1, 2],
            {"qaer_su": None, "qaer_ss": None, "qaer_dd": None, "qaer_bc": None},
        )


@pytest.mark.skipif(
    not _has_rad_micro_native(), reason="native rad-micro bindings unavailable"
)
def test_constants_bundles_validation_and_pickle() -> None:
    sc = fp_physics.SolarZenithConstants()
    lc = fp_physics.LiquidEffectiveRadiusConstants()
    ic = fp_physics.IceEffectiveRadiusConstants()
    cc = fp_physics.CdncActivationConstants()

    for inst in (sc, lc, ic, cc):
        assert inst.is_default
        assert inst.overrides() == {}
        rt = pickle.loads(pickle.dumps(inst))
        assert rt == inst
        cls = type(inst)
        assert cls.from_mapping(inst.to_dict()) == inst

    assert fp_physics.SolarZenithConstants(rday=86400.0).is_default
    assert fp_physics.LiquidEffectiveRadiusConstants(min_re_um=5.0).min_re_um == 5.0
    assert fp_physics.IceEffectiveRadiusConstants(rminice=35.0).rminice == 35.0
    assert (
        fp_physics.CdncActivationConstants(
            optical_wavelength_nm=550.0
        ).optical_wavelength_nm
        == 550.0
    )

    with pytest.raises(ValueError):
        fp_physics.SolarZenithConstants(rday=-1.0)
    with pytest.raises(ValueError):
        fp_physics.LiquidEffectiveRadiusConstants(min_re_um=40.0, max_re_um=30.0)
    with pytest.raises(ValueError):
        fp_physics.IceEffectiveRadiusConstants(rminice=200.0)
    with pytest.raises(ValueError):
        fp_physics.CdncActivationConstants(optical_wavelength_nm=600.0)


@pytest.mark.skipif(
    not _has_rad_micro_native(), reason="native rad-micro bindings unavailable"
)
def test_cos_sza_and_effective_radius_numpy_f32_f64() -> None:
    st64 = _synthetic_rad_micro_state(np.float64)
    st32 = _synthetic_rad_micro_state(np.float32)

    mu64 = fp_physics.diagnose_cos_sza(
        st64["sin_lat"],
        st64["lon_rad"],
        sin_decl=0.0,
        cos_decl=1.0,
        solar_time_rad=np.pi,
        average_sza=False,
    )
    mu32 = fp_physics.diagnose_cos_sza(
        st32["sin_lat"],
        st32["lon_rad"],
        sin_decl=0.0,
        cos_decl=1.0,
        solar_time_rad=np.pi,
        average_sza=False,
    )
    assert mu64.dtype == np.float64
    assert mu32.dtype == np.float32
    np.testing.assert_allclose(mu64[0], 1.0, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(mu32.astype(np.float64), mu64, rtol=1e-5, atol=1e-6)

    re_liq64 = fp_physics.diagnose_liquid_effective_radius(
        st64["p"],
        st64["t"],
        st64["cc"],
        st64["ql"],
        st64["qr"],
        st64["land"],
        ccn_land=st64["ccn_land"],
        ccn_sea=st64["ccn_sea"],
        scheme="martin",
        axis=0,
    )
    re_liq32 = fp_physics.diagnose_liquid_effective_radius(
        st32["p"],
        st32["t"],
        st32["cc"],
        st32["ql"],
        st32["qr"],
        st32["land"],
        ccn_land=st32["ccn_land"],
        ccn_sea=st32["ccn_sea"],
        scheme="martin",
        axis=0,
    )
    assert re_liq64.dtype == np.float64
    assert re_liq32.dtype == np.float32
    assert np.all((re_liq64 >= 4.0) & (re_liq64 <= 30.0))
    np.testing.assert_allclose(
        re_liq32.astype(np.float64), re_liq64, rtol=1e-4, atol=1e-4
    )

    re_ice64 = fp_physics.diagnose_ice_effective_radius(
        st64["p"],
        st64["t"],
        st64["cc"],
        st64["qi"],
        st64["qs"],
        st64["sin_lat"],
        scheme="sun_rikus",
        axis=0,
    )
    re_ice32 = fp_physics.diagnose_ice_effective_radius(
        st32["p"],
        st32["t"],
        st32["cc"],
        st32["qi"],
        st32["qs"],
        st32["sin_lat"],
        scheme="sun_rikus",
        axis=0,
    )
    assert re_ice64.dtype == np.float64
    assert re_ice32.dtype == np.float32
    np.testing.assert_allclose(re_ice64[0, 1], 80.0 * 0.64952, rtol=1e-12)
    assert 10.0 * 0.64952 <= re_ice64[1, 1] <= 155.0 * 0.64952
    np.testing.assert_allclose(
        re_ice32.astype(np.float64), re_ice64, rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(
    not _has_rad_micro_native(), reason="native rad-micro bindings unavailable"
)
def test_cdnc_activation_and_effective_radius_coupling() -> None:
    st = _synthetic_rad_micro_state(np.float64)

    prog = fp_physics.diagnose_cdnc_activation(
        st["t"],
        st["p"],
        st["ql"],
        st["qi"],
        st["cc"],
        species=st["species"],
        axis=0,
    )
    clim = fp_physics.diagnose_cdnc_activation_climatology(
        st["paph"],
        st["p"],
        st["t"],
        st["q"],
        st["ql"],
        st["qi"],
        st["cc"],
        qaer=st["qaer"],
        axis=0,
    )
    for out in (prog, clim):
        assert set(out) == {
            "plcrit_aer",
            "picrit_aer",
            "pre_liq",
            "pre_ice",
            "pccn",
            "pnice",
        }
        assert np.all(out["pccn"] > 0.0)
        assert np.all(out["pnice"] > 0.0)
        assert np.all(out["plcrit_aer"] > 0.0)
        assert np.all(out["picrit_aer"] > 0.0)

    assert np.all(clim["pccn"] >= 50.0)

    # Connect diagnosed surface-level CCN into Martin liquid effective radius
    re_coupled = fp_physics.diagnose_liquid_effective_radius(
        st["p"],
        st["t"],
        st["cc"],
        st["ql"],
        st["qr"],
        st["land"],
        ccn_land=prog["pccn"][-1, :],
        ccn_sea=prog["pccn"][-1, :],
        scheme="martin",
        axis=0,
    )
    assert np.all((re_coupled >= 4.0) & (re_coupled <= 30.0))


@pytest.mark.skipif(
    not _has_rad_micro_native(), reason="native rad-micro bindings unavailable"
)
def test_xarray_accessors_and_dask_budget_policy_parity() -> None:
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")

    st = _synthetic_rad_micro_state(np.float64)
    dims_3d = ("level", "col")
    coords_3d = {"level": np.arange(st["nlev"]), "col": np.arange(st["ncol"])}
    coords_1d = {"col": np.arange(st["ncol"])}

    ds = xr.Dataset(
        {
            "p": xr.DataArray(st["p"], dims=dims_3d, coords=coords_3d),
            "paph": xr.DataArray(
                st["paph"],
                dims=("half_level", "col"),
                coords={"half_level": np.arange(st["nlev"] + 1), **coords_1d},
            ),
            "t": xr.DataArray(st["t"], dims=dims_3d, coords=coords_3d),
            "q": xr.DataArray(st["q"], dims=dims_3d, coords=coords_3d),
            "cc": xr.DataArray(st["cc"], dims=dims_3d, coords=coords_3d),
            "ql": xr.DataArray(st["ql"], dims=dims_3d, coords=coords_3d),
            "qr": xr.DataArray(st["qr"], dims=dims_3d, coords=coords_3d),
            "qi": xr.DataArray(st["qi"], dims=dims_3d, coords=coords_3d),
            "qs": xr.DataArray(st["qs"], dims=dims_3d, coords=coords_3d),
            "land_frac": xr.DataArray(st["land"], dims=("col",), coords=coords_1d),
            "sin_lat": xr.DataArray(st["sin_lat"], dims=("col",), coords=coords_1d),
            "lon_rad": xr.DataArray(st["lon_rad"], dims=("col",), coords=coords_1d),
            "ccn_land": xr.DataArray(st["ccn_land"], dims=("col",), coords=coords_1d),
            "ccn_sea": xr.DataArray(st["ccn_sea"], dims=("col",), coords=coords_1d),
            **{
                k: xr.DataArray(v, dims=dims_3d, coords=coords_3d)
                for k, v in st["species"].items()
            },
            **{
                k: xr.DataArray(v, dims=dims_3d, coords=coords_3d)
                for k, v in st["qaer"].items()
            },
        }
    )

    budget = ResourceBudget(max_mem="64MiB")
    policy = PlannerPolicy(slab_budget_fraction=0.25)

    # .fp DataArray & Dataset accessors + Dask lazy parity
    mu_da = ds["sin_lat"].fp.diagnose_cos_sza(
        ds["lon_rad"],
        sin_decl=0.3,
        cos_decl=0.95,
        solar_time_rad=2.5,
        budget=budget,
        policy=policy,
    )
    mu_ds = ds.fp.diagnose_cos_sza(
        sin_decl=0.3,
        cos_decl=0.95,
        solar_time_rad=2.5,
        budget=budget,
        policy=policy,
    )
    np.testing.assert_allclose(mu_da.values, mu_ds.values, rtol=1e-13, atol=1e-14)

    mu_lazy = (
        ds["sin_lat"]
        .chunk({"col": 2})
        .fp.diagnose_cos_sza(
            ds["lon_rad"].chunk({"col": 2}),
            sin_decl=0.3,
            cos_decl=0.95,
            solar_time_rad=2.5,
            budget=budget,
            policy=policy,
        )
    )
    assert isinstance(mu_lazy.data, da_mod.Array)
    np.testing.assert_allclose(
        mu_lazy.compute().values, mu_da.values, rtol=1e-13, atol=1e-14
    )

    re_liq_ds = ds.fp.diagnose_liquid_effective_radius(
        ccn_land="ccn_land",
        ccn_sea="ccn_sea",
        budget=budget,
        policy=policy,
    )
    re_liq_lazy = (
        ds["p"]
        .chunk({"col": 2})
        .fp.diagnose_liquid_effective_radius(
            ds["t"].chunk({"col": 2}),
            ds["cc"].chunk({"col": 2}),
            ds["ql"].chunk({"col": 2}),
            ds["qr"].chunk({"col": 2}),
            ds["land_frac"].chunk({"col": 2}),
            ccn_land=ds["ccn_land"].chunk({"col": 2}),
            ccn_sea=ds["ccn_sea"].chunk({"col": 2}),
            budget=budget,
            policy=policy,
        )
    )
    assert isinstance(re_liq_lazy.data, da_mod.Array)
    np.testing.assert_allclose(
        re_liq_lazy.compute().values, re_liq_ds.values, rtol=1e-13, atol=1e-14
    )

    re_ice_ds = ds.fp.diagnose_ice_effective_radius(budget=budget, policy=policy)
    assert re_ice_ds.attrs["units"] == "um"

    cdnc_ds = ds.fp.diagnose_cdnc_activation(budget=budget, policy=policy)
    cdnc_lazy = (
        ds["t"]
        .chunk({"col": 2})
        .fp.diagnose_cdnc_activation(
            ds["p"].chunk({"col": 2}),
            ds["ql"].chunk({"col": 2}),
            ds["qi"].chunk({"col": 2}),
            ds["cc"].chunk({"col": 2}),
            species=[
                ds[k].chunk({"col": 2})
                for k in ("aero_ss", "aero_om", "aero_bc", "aero_su", "aero_du")
            ],
            budget=budget,
            policy=policy,
        )
    )
    assert isinstance(cdnc_lazy["pccn"].data, da_mod.Array)
    np.testing.assert_allclose(
        cdnc_lazy["pccn"].compute().values,
        cdnc_ds["pccn"].values,
        rtol=1e-13,
        atol=1e-14,
    )

    clim_ds = ds.fp.diagnose_cdnc_activation_climatology(budget=budget, policy=policy)
    assert clim_ds["pccn"].attrs["units"] == "cm-3"
    assert np.all(clim_ds["pccn"].values >= 50.0)

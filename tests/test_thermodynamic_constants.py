"""Tests for validated ThermodynamicConstants across Rust bindings, Python APIs, and accessors."""

from __future__ import annotations

import pickle
import sys
from types import MappingProxyType

import numpy as np
import pytest
import xarray as xr


def _ifs_ab(nlev: int = 6) -> tuple[np.ndarray, np.ndarray]:
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.zeros(nlev + 1, dtype=np.float64)
    for k in range(1, nlev):
        eta = k / nlev
        b = eta**3
        ak[k] = 100_000.0 * (eta - b)
        bk[k] = b
    bk[-1] = 1.0
    return ak, bk


def _make_hybrid_dataset(*, dtype=np.float64, nlev: int = 6) -> xr.Dataset:
    ak, bk = _ifs_ab(nlev)
    ny, nx = 2, 2
    lats = np.array([30.0, 45.0], dtype=np.float64)
    lons = np.array([0.0, 10.0], dtype=np.float64)
    levels = np.arange(1, nlev + 1, dtype=np.int64)

    t_prof = np.linspace(218.0, 292.0, nlev)
    q_prof = np.array([1e-5, 5e-5, 2e-4, 8e-4, 2.5e-3, 8.0e-3], dtype=np.float64)[:nlev]
    u_prof = np.linspace(24.0, 4.0, nlev)
    v_prof = np.linspace(-3.0, 5.0, nlev)
    w_prof = np.linspace(-0.2, 0.4, nlev)
    cc_prof = np.array([0.0, 0.0, 0.2, 0.8, 0.3, 0.0], dtype=np.float64)[:nlev]
    pv_prof = np.linspace(4.0e-6, 0.2e-6, nlev)

    t_vals = np.broadcast_to(t_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    t_vals[:, 1, 1] -= np.asarray(3.0, dtype=dtype)
    q_vals = np.broadcast_to(q_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    u_vals = np.broadcast_to(u_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    v_vals = np.broadcast_to(v_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    w_vals = np.broadcast_to(w_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    cc_vals = (
        np.broadcast_to(cc_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    )
    pv_vals = (
        np.broadcast_to(pv_prof[:, None, None], (nlev, ny, nx)).astype(dtype).copy()
    )

    ps = np.array([[101200.0, 99500.0], [97000.0, 94000.0]], dtype=np.float64)
    orog = np.array([[0.0, 1500.0], [3500.0, 6000.0]], dtype=np.float64)
    coriolis = np.broadcast_to(
        (2.0 * 7.2921150e-5 * np.sin(np.deg2rad(lats)))[:, None],
        (ny, nx),
    ).copy()

    ds = xr.Dataset(
        data_vars={
            "t": (("hybrid", "lat", "lon"), t_vals, {"units": "K", "history": "raw"}),
            "q": (
                ("hybrid", "lat", "lon"),
                q_vals,
                {"units": "kg kg-1", "history": "raw"},
            ),
            "u": (
                ("hybrid", "lat", "lon"),
                u_vals,
                {"units": "m s-1", "history": "raw"},
            ),
            "v": (
                ("hybrid", "lat", "lon"),
                v_vals,
                {"units": "m s-1", "history": "raw"},
            ),
            "w": (
                ("hybrid", "lat", "lon"),
                w_vals,
                {"units": "Pa s-1", "history": "raw"},
            ),
            "cc": (("hybrid", "lat", "lon"), cc_vals, {"units": "1", "history": "raw"}),
            "pv": (("hybrid", "lat", "lon"), pv_vals, {"units": "K m2 kg-1 s-1"}),
            "sp": (("lat", "lon"), ps, {"units": "Pa"}),
            "z_sfc": (("lat", "lon"), orog, {"units": "m2 s-2"}),
            "coriolis": (("lat", "lon"), coriolis, {"units": "s-1"}),
        },
        coords={
            "hybrid": ("hybrid", levels, {"units": "1"}),
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
            "hyai": ("nhalf", ak),
            "hybi": ("nhalf", bk),
        },
        attrs={"history": "raw"},
    )
    return ds


def test_thermodynamic_constants_exports_immutability_and_lazy_import() -> None:
    import fullpos
    import fullpos._vertical as v_pkg
    import fullpos.vertical as vertical

    tc_cls = fullpos.ThermodynamicConstants
    assert vertical.ThermodynamicConstants is tc_cls
    assert v_pkg.ThermodynamicConstants is tc_cls

    default = tc_cls()
    assert default.is_default
    assert default.rd == pytest.approx(287.0596736665907, rel=0.0, abs=1e-12)
    assert default.rv == pytest.approx(461.5249933083879, rel=0.0, abs=1e-12)
    assert default.retv == pytest.approx(
        default.rv / default.rd - 1.0, rel=0.0, abs=1e-14
    )
    assert default.g == 9.80665
    assert default.t_ref == 273.16
    assert default.top_pressure == 0.1
    assert default.standard_surface_pressure == 101_325.0
    assert default.es_triple_point == 611.21
    assert default.r3les == 17.502
    assert default.r4les == 32.19
    assert default.r3ies == 22.587
    assert default.r4ies == -0.7
    assert default.rtice_offset == 23.0
    assert default.rkappa == pytest.approx(
        default.rd / default.cp_dry, rel=0.0, abs=1e-15
    )
    assert default.overrides() == {}
    assert repr(default) == "ThermodynamicConstants()"
    assert tc_cls(standard_surface_pressure=101_325.0).is_default

    with pytest.raises(AttributeError):
        default.g = 9.81  # type: ignore[misc]

    derived = tc_cls(rd=287.05, rv=461.50)
    assert not derived.is_default
    assert derived.retv == pytest.approx(461.50 / 287.05 - 1.0, rel=0.0, abs=1e-15)
    assert derived.overrides() == {
        "rd": 287.05,
        "rv": 461.50,
        "retv": derived.retv,
    }

    explicit = tc_cls(rd=287.05, rv=461.50, retv=0.61)
    assert explicit.retv == 0.61

    replaced = derived.replace(rd=287.0, g=9.81)
    assert replaced.g == 9.81
    assert replaced.rd == 287.0
    assert replaced.retv == pytest.approx(461.50 / 287.0 - 1.0, rel=0.0, abs=1e-15)

    # Explicit retv is preserved on replace when rd changes unless retv is also passed.
    replaced_exp = explicit.replace(rd=287.0)
    assert replaced_exp.retv == 0.61

    proxy = MappingProxyType({"g": 9.81, "cp_dry": 1005.0})
    from_map = tc_cls.from_mapping(proxy)
    assert from_map == tc_cls(g=9.81, cp_dry=1005.0)
    assert tc_cls.from_mapping(from_map.to_dict()) == from_map
    assert pickle.loads(pickle.dumps(from_map)) == from_map

    # Confirm importing top-level package without touching attributes stays lazy.
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, fullpos; assert 'fullpos._fullpos_rs' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_thermodynamic_constants_validation_errors() -> None:
    from fullpos import (
        ThermodynamicConstants,
        column_integral,
        diagnose_tcwv,
        vertical_interpolate,
    )

    fields = (
        "rd",
        "rv",
        "retv",
        "g",
        "cp_dry",
        "cp_vapor",
        "c_liquid",
        "lv",
        "t_ref",
        "top_pressure",
        "standard_surface_pressure",
        "es_triple_point",
        "r3les",
        "r3ies",
        "rtice_offset",
    )
    for field in fields:
        for bad in (0.0, -1.5, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                ThermodynamicConstants(**{field: bad})
        with pytest.raises(TypeError):
            ThermodynamicConstants(**{field: True})  # type: ignore[arg-type]

    for field in ("r4les", "r4ies"):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                ThermodynamicConstants(**{field: bad})
        with pytest.raises(TypeError):
            ThermodynamicConstants(**{field: True})  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        ThermodynamicConstants(r4les=273.16)
    with pytest.raises(ValueError):
        ThermodynamicConstants(r4ies=272.5)

    # Derived retv <= 0 when rv <= rd
    with pytest.raises(ValueError):
        ThermodynamicConstants(rd=400.0, rv=300.0)

    # Unknown / duplicate / bad mapping values
    with pytest.raises(ValueError):
        ThermodynamicConstants.from_mapping({"unknown_field": 1.0})
    with pytest.raises(ValueError):
        ThermodynamicConstants.from_mapping({"g": -9.81})
    with pytest.raises(TypeError):
        ThermodynamicConstants.from_mapping(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ThermodynamicConstants.from_mapping({1: 9.81})  # type: ignore[dict-item]

    ds = _make_hybrid_dataset()
    ak, bk = _ifs_ab()
    hc = (ak, bk)

    with pytest.raises(ValueError):
        column_integral(
            ds["q"],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            constants={"g": 0.0},
        )
    with pytest.raises(ValueError):
        diagnose_tcwv(
            ds["q"],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            constants={"unknown": 1.0},
        )
    with pytest.raises(ValueError):
        vertical_interpolate(
            ds["t"],
            target="eta",
            levels=[1, 2],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            constants={"rd": -100.0},
        )
    with pytest.raises(TypeError):
        vertical_interpolate(
            ds["t"],
            target="pressure",
            levels=[85000.0],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            constants="invalid",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_column_integrals_constants_parity_and_scaling(dtype) -> None:
    import fullpos.xarray_accessor  # noqa: F401
    from fullpos import (
        ThermodynamicConstants,
        column_integral,
        diagnose_column_energy,
        diagnose_ivt,
    )

    ds = _make_hybrid_dataset(dtype=dtype)
    ak, bk = _ifs_ab()
    hc = (ak, bk)
    default = ThermodynamicConstants()
    custom_g = 9.81
    custom = {
        "rd": 287.0,
        "rv": 461.5,
        "g": custom_g,
        "cp_dry": 1005.0,
        "cp_vapor": 1850.0,
        "c_liquid": 4186.0,
        "lv": 2.501e6,
        "t_ref": 273.15,
    }

    ci_none = column_integral(
        ds["q"], hybrid_coefficients=hc, surface_pressure=ds["sp"]
    )
    ci_def = column_integral(
        ds["q"], hybrid_coefficients=hc, surface_pressure=ds["sp"], constants=default
    )
    ci_emp = column_integral(
        ds["q"], hybrid_coefficients=hc, surface_pressure=ds["sp"], constants={}
    )
    np.testing.assert_array_equal(ci_none.values, ci_def.values)
    np.testing.assert_array_equal(ci_none.values, ci_emp.values)
    assert "constants(" not in ci_none.attrs["history"]
    assert "constants(" not in ci_def.attrs["history"]

    ci_cust = column_integral(
        ds["q"], hybrid_coefficients=hc, surface_pressure=ds["sp"], constants=custom
    )
    scale = 9.80665 / custom_g
    np.testing.assert_allclose(
        ci_cust.values,
        ci_none.values * scale,
        rtol=1e-6 if dtype == np.float32 else 1e-13,
    )
    assert "constants(" in ci_cust.attrs["history"]
    assert "g=9.81" in ci_cust.attrs["history"]

    ci_noattrs = column_integral(
        ds["q"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        constants=custom,
        keep_attrs=False,
    )
    assert "history" not in ci_noattrs.attrs

    # .fp accessor forwarding on DataArray & Dataset
    tcwv_none = ds["q"].fp.diagnose_tcwv(
        hybrid_coefficients=hc, surface_pressure=ds["sp"]
    )
    tcwv_def = ds["q"].fp.diagnose_tcwv(
        hybrid_coefficients=hc, surface_pressure=ds["sp"], constants=default
    )
    tcwv_cust = ds["q"].fp.diagnose_tcwv(
        hybrid_coefficients=hc, surface_pressure=ds["sp"], constants=custom
    )
    np.testing.assert_array_equal(tcwv_none.values, tcwv_def.values)
    np.testing.assert_allclose(
        tcwv_cust.values,
        tcwv_none.values * scale,
        rtol=1e-6 if dtype == np.float32 else 1e-13,
    )
    assert "constants(" in tcwv_cust.attrs["history"]

    ivt_none = ds.fp.diagnose_ivt(hybrid_coefficients=hc, surface_pressure=ds["sp"])
    ivt_def = diagnose_ivt(
        ds["q"],
        ds["u"],
        ds["v"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        constants=default,
    )
    ivt_cust = ds.fp.diagnose_ivt(
        hybrid_coefficients=hc, surface_pressure=ds["sp"], constants=custom
    )
    np.testing.assert_array_equal(ivt_none["ivt"].values, ivt_def["ivt"].values)
    np.testing.assert_allclose(
        ivt_cust["ivt"].values,
        ivt_none["ivt"].values * scale,
        rtol=1e-6 if dtype == np.float32 else 1e-13,
    )
    assert "constants(" in ivt_cust.attrs["history"]

    en_none = diagnose_column_energy(
        ds["t"],
        specific_humidity=ds["q"],
        u=ds["u"],
        v=ds["v"],
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
    )
    en_def = ds.fp.diagnose_column_energy(
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        constants=default,
    )
    en_cust = diagnose_column_energy(
        ds["t"],
        specific_humidity=ds["q"],
        u=ds["u"],
        v=ds["v"],
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        constants=custom,
    )
    for var in en_none.data_vars:
        np.testing.assert_array_equal(en_none[var].values, en_def[var].values)
    assert not np.allclose(
        en_none["dse"].values, en_cust["dse"].values, rtol=1e-5, atol=0.0
    )
    assert not np.allclose(
        en_none["mse"].values, en_cust["mse"].values, rtol=1e-5, atol=0.0
    )
    assert "constants(" in en_cust.attrs["history"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hydrostatic_diagnostics_and_thermo_constants(dtype) -> None:
    from fullpos.vertical import (
        ThermodynamicConstants,
        cap_saturation_humidity,
        ctvtot,
        diagnose_cape_cin,
        diagnose_geopotential,
        diagnose_msl,
        diagnose_potential_vorticity,
        diagnose_relative_humidity,
        diagnose_srh,
        diagnose_tropopause,
        diagnose_vertical_velocity,
        diagnose_wet_bulb_potential_temperature,
        gpept,
        gpiet,
    )

    ds = _make_hybrid_dataset(dtype=dtype)
    ak, bk = _ifs_ab()
    hc = (ak, bk)
    default = ThermodynamicConstants()
    custom = ThermodynamicConstants(
        rd=287.0,
        rv=461.5,
        g=9.81,
        cp_dry=1005.0,
        cp_vapor=1850.0,
        c_liquid=4186.0,
        lv=2.501e6,
        t_ref=273.15,
    )

    # Geopotential (height & phi)
    gh0 = diagnose_geopotential(
        ds["t"],
        levels=[85000.0, 50000.0],
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
        height=True,
    )
    ghd = diagnose_geopotential(
        ds["t"],
        levels=[85000.0, 50000.0],
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
        height=True,
        constants=default,
    )
    ghc = diagnose_geopotential(
        ds["t"],
        levels=[85000.0, 50000.0],
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
        height=True,
        constants=custom,
    )
    np.testing.assert_array_equal(gh0.values, ghd.values)
    assert not np.allclose(gh0.values, ghc.values, rtol=1e-5, atol=0.0)
    assert "constants(" in ghc.attrs["history"]

    # MSL
    msl0 = diagnose_msl(
        ds["sp"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        hybrid_coefficients=hc,
    )
    msld = diagnose_msl(
        ds["sp"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        hybrid_coefficients=hc,
        constants=default,
    )
    mslc = diagnose_msl(
        ds["sp"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(msl0.values, msld.values)
    assert not np.allclose(msl0.values, mslc.values, rtol=1e-6, atol=0.0)
    assert "constants(" in mslc.attrs["history"]

    # RH
    rh0 = diagnose_relative_humidity(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc
    )
    rhd = diagnose_relative_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    rhc = diagnose_relative_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(rh0.values, rhd.values)
    assert not np.allclose(rh0.values, rhc.values, rtol=1e-6, atol=0.0)
    assert "constants(" in rhc.attrs["history"]

    # PV with precomputed gradients
    zeros = xr.zeros_like(ds["t"])
    sz = xr.zeros_like(ds["sp"])
    pv0 = diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=ds["sp"],
        coriolis=ds["coriolis"],
        relative_vorticity=zeros,
        temperature_meridional_gradient=zeros,
        temperature_zonal_gradient=zeros,
        surface_pressure_meridional_gradient=sz,
        surface_pressure_zonal_gradient=sz,
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
    )
    pvd = diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=ds["sp"],
        coriolis=ds["coriolis"],
        relative_vorticity=zeros,
        temperature_meridional_gradient=zeros,
        temperature_zonal_gradient=zeros,
        surface_pressure_meridional_gradient=sz,
        surface_pressure_zonal_gradient=sz,
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
        constants=default,
    )
    pvc = diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=ds["sp"],
        coriolis=ds["coriolis"],
        relative_vorticity=zeros,
        temperature_meridional_gradient=zeros,
        temperature_zonal_gradient=zeros,
        surface_pressure_meridional_gradient=sz,
        surface_pressure_zonal_gradient=sz,
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(
        pv0.potential_vorticity.values, pvd.potential_vorticity.values
    )
    np.testing.assert_array_equal(
        pv0.potential_temperature.values, pvd.potential_temperature.values
    )
    assert not np.allclose(
        pv0.potential_vorticity.values,
        pvc.potential_vorticity.values,
        rtol=1e-6,
        atol=0.0,
    )
    assert not np.allclose(
        pv0.potential_temperature.values,
        pvc.potential_temperature.values,
        rtol=1e-6,
        atol=0.0,
    )

    # Thermodynamic point/column diagnostics
    ctv0 = ctvtot(ds["t"], ds["q"])
    ctvd = ctvtot(ds["t"], ds["q"], constants=default)
    ctvc = ctvtot(ds["t"], ds["q"], constants=custom)
    np.testing.assert_array_equal(ctv0.values, ctvd.values)
    assert not np.allclose(ctv0.values, ctvc.values, rtol=1e-7, atol=0.0)

    w0 = diagnose_vertical_velocity(
        ds["w"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        output="w",
    )
    wd = diagnose_vertical_velocity(
        ds["w"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        output="w",
        constants=default,
    )
    wc = diagnose_vertical_velocity(
        ds["w"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        output="w",
        constants=custom,
    )
    np.testing.assert_array_equal(w0.values, wd.values)
    assert not np.allclose(w0.values, wc.values, rtol=1e-6, atol=0.0)

    gp0 = gpept(ds["t"], surface_pressure=ds["sp"], hybrid_coefficients=hc)
    gpd = gpept(
        ds["t"], surface_pressure=ds["sp"], hybrid_coefficients=hc, constants=default
    )
    gpc = gpept(
        ds["t"], surface_pressure=ds["sp"], hybrid_coefficients=hc, constants=custom
    )
    np.testing.assert_array_equal(gp0.values, gpd.values)
    assert not np.allclose(gp0.values, gpc.values, rtol=1e-6, atol=0.0)

    gi0 = gpiet(ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc)
    gid = gpiet(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    gic = gpiet(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(gi0.values, gid.values)
    assert not np.allclose(gi0.values, gic.values, rtol=1e-6, atol=0.0)

    thw0 = diagnose_wet_bulb_potential_temperature(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc
    )
    thwd = diagnose_wet_bulb_potential_temperature(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    thwc = diagnose_wet_bulb_potential_temperature(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(thw0.values, thwd.values)
    assert not np.allclose(thw0.values, thwc.values, rtol=1e-6, atol=0.0)

    cap0 = cap_saturation_humidity(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc
    )
    capd = cap_saturation_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    capc = cap_saturation_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(cap0.values, capd.values)
    assert "constants(" in capc.attrs["history"]

    cape0 = diagnose_cape_cin(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc
    )
    caped = diagnose_cape_cin(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    capec = diagnose_cape_cin(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(cape0["cape"].values, caped["cape"].values)
    assert "constants(" in capec.attrs["history"]

    srh0 = diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
    )
    srhd = diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    srh_custom = custom.replace(g=15.0)
    srhc = diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=srh_custom,
    )
    np.testing.assert_array_equal(srh0["srh"].values, srhd["srh"].values)
    np.testing.assert_array_equal(srh0["storm_u"].values, srhd["storm_u"].values)
    np.testing.assert_array_equal(srh0["storm_v"].values, srhd["storm_v"].values)
    assert not np.allclose(srh0["srh"].values, srhc["srh"].values, rtol=1e-6, atol=0.0)
    assert not np.allclose(
        srh0["storm_u"].values, srhc["storm_u"].values, rtol=1e-6, atol=0.0
    )
    assert "constants(" in srhc.attrs["history"]

    trop0 = diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        specific_humidity=ds["q"],
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
    )
    tropd = diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        specific_humidity=ds["q"],
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
        constants=default,
    )
    tropc = diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        specific_humidity=ds["q"],
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(trop0["pressure"].values, tropd["pressure"].values)
    assert not np.allclose(
        trop0["height"].values, tropc["height"].values, rtol=1e-6, atol=0.0
    )
    assert "constants(" in tropc.attrs["history"]


def test_weather_diagnostics_constants_parity_and_response() -> None:
    from fullpos.vertical import (
        ThermodynamicConstants,
        diagnose_cloud_base,
        diagnose_freezing_level,
        diagnose_precipitation_type,
        diagnose_wind_gust,
    )

    ds = _make_hybrid_dataset()
    ak, bk = _ifs_ab()
    hc = (ak, bk)
    default = ThermodynamicConstants()
    custom = {
        "g": 9.81,
        "rd": 287.0,
        "rv": 461.5,
        "cp_dry": 1005.0,
        "lv": 2.501e6,
        "t_ref": 273.15,
    }

    z_sfc_m = (ds["z_sfc"] / 9.80665).assign_attrs(units="m")
    fl0 = diagnose_freezing_level(
        ds["t"], surface_pressure=ds["sp"], hybrid_coefficients=hc, z_sfc=z_sfc_m
    )
    fld = diagnose_freezing_level(
        ds["t"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        z_sfc=z_sfc_m,
        constants=default,
    )
    flc = diagnose_freezing_level(
        ds["t"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        z_sfc=z_sfc_m,
        constants=custom,
    )
    np.testing.assert_array_equal(fl0["height"].values, fld["height"].values)
    np.testing.assert_array_equal(
        fl0["height_above_orography"].values, fld["height_above_orography"].values
    )
    np.testing.assert_array_equal(fl0["pressure"].values, fld["pressure"].values)
    assert not np.allclose(
        fl0["height"].values, flc["height"].values, rtol=1e-6, atol=0.0
    )
    assert not np.allclose(
        fl0["height_above_orography"].values,
        flc["height_above_orography"].values,
        rtol=1e-6,
        atol=0.0,
    )
    np.testing.assert_array_equal(fl0["pressure"].values, flc["pressure"].values)
    assert "constants(" in flc.attrs["history"]

    t2m = ds["t"].isel(hybrid=-1)
    wg0 = diagnose_wind_gust(
        ds["u"].isel(hybrid=-1), ds["v"].isel(hybrid=-1), t2m=t2m, t_skin=t2m + 2.0
    )
    wgd = diagnose_wind_gust(
        ds["u"].isel(hybrid=-1),
        ds["v"].isel(hybrid=-1),
        t2m=t2m,
        t_skin=t2m + 2.0,
        constants=default,
    )
    wgc = diagnose_wind_gust(
        ds["u"].isel(hybrid=-1),
        ds["v"].isel(hybrid=-1),
        t2m=t2m,
        t_skin=t2m + 2.0,
        constants=custom,
    )
    np.testing.assert_array_equal(wg0.values, wgd.values)
    assert not np.allclose(wg0.values, wgc.values, rtol=1e-6, atol=0.0)

    pt0 = diagnose_precipitation_type(
        ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
    )
    ptd = diagnose_precipitation_type(
        ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=default,
    )
    ptc = diagnose_precipitation_type(
        ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        constants=custom,
    )
    np.testing.assert_array_equal(pt0.values, ptd.values)
    assert "constants(" in ptc.attrs["history"]

    cb0 = diagnose_cloud_base(
        ds["cc"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        lcl_fallback=True,
    )
    cbd = diagnose_cloud_base(
        ds["cc"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        lcl_fallback=True,
        constants=default,
    )
    cbc = diagnose_cloud_base(
        ds["cc"],
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
        lcl_fallback=True,
        constants=custom,
    )
    np.testing.assert_array_equal(cb0["cloud_base"].values, cbd["cloud_base"].values)
    np.testing.assert_array_equal(
        cb0["cloud_base_above_orography"].values,
        cbd["cloud_base_above_orography"].values,
    )
    np.testing.assert_array_equal(cb0["ceiling"].values, cbd["ceiling"].values)
    np.testing.assert_array_equal(
        cb0["ceiling_above_orography"].values, cbd["ceiling_above_orography"].values
    )
    np.testing.assert_array_equal(
        cb0["cloud_base_pressure"].values, cbd["cloud_base_pressure"].values
    )
    np.testing.assert_array_equal(
        cb0["ceiling_pressure"].values, cbd["ceiling_pressure"].values
    )
    assert not np.allclose(
        cb0["cloud_base"].values, cbc["cloud_base"].values, rtol=1e-6, atol=0.0
    )
    assert not np.allclose(
        cb0["cloud_base_above_orography"].values,
        cbc["cloud_base_above_orography"].values,
        rtol=1e-6,
        atol=0.0,
    )
    assert not np.allclose(
        cb0["ceiling"].values, cbc["ceiling"].values, rtol=1e-6, atol=0.0
    )
    assert not np.allclose(
        cb0["ceiling_above_orography"].values,
        cbc["ceiling_above_orography"].values,
        rtol=1e-6,
        atol=0.0,
    )


def test_vertical_interpolate_apache_and_remap_927_constants() -> None:
    import fullpos.xarray_accessor  # noqa: F401
    from fullpos import ThermodynamicConstants, vertical_interpolate
    from fullpos.vertical import apache_pressure_interpolate, remap_model_levels_3d

    ds = _make_hybrid_dataset()
    ak, bk = _ifs_ab()
    hc = (ak, bk)
    default = ThermodynamicConstants()
    custom = {
        "rd": 287.0,
        "rv": 461.5,
        "g": 9.81,
        "cp_dry": 1005.0,
        "lv": 2.501e6,
        "t_ref": 273.15,
    }

    target_cases = [
        ("pressure", [105000.0, 50000.0], {"orography_geopotential": ds["z_sfc"]}),
        (
            "potential_temperature",
            [310.0, 340.0],
            {"orography_geopotential": ds["z_sfc"]},
        ),
        ("temperature", [260.0, 275.0], {"orography_geopotential": ds["z_sfc"]}),
        (
            "height_above_orography",
            [500.0, 3000.0],
            {"orography_geopotential": ds["z_sfc"]},
        ),
        ("height_above_sea", [1000.0, 4000.0], {"orography_geopotential": ds["z_sfc"]}),
        ("flight_level", [100.0, 250.0], {"orography_geopotential": ds["z_sfc"]}),
        (
            "potential_vorticity",
            [1.5e-6, 2.5e-6],
            {
                "potential_vorticity": ds["pv"],
                "coriolis": ds["coriolis"],
                "orography_geopotential": ds["z_sfc"],
            },
        ),
    ]

    for target, levels, extra in target_cases:
        out0 = vertical_interpolate(
            ds,
            target=target,
            levels=levels,
            variables=["t", "q", "u", "v", "z", "r"],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            **extra,
        )
        outd = vertical_interpolate(
            ds,
            target=target,
            levels=levels,
            variables=["t", "q", "u", "v", "z", "r"],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            constants=default,
            **extra,
        )
        outc = ds.fp.vertical_interpolate(
            target=target,
            levels=levels,
            variables=["t", "q", "u", "v", "z", "r"],
            hybrid_coefficients=hc,
            surface_pressure=ds["sp"],
            constants=custom,
            **extra,
        )
        for vname in ("t", "q", "z", "r"):
            np.testing.assert_array_equal(out0[vname].values, outd[vname].values)
        assert not np.allclose(out0["z"].values, outc["z"].values, rtol=1e-6, atol=0.0)
        assert not np.allclose(out0["r"].values, outc["r"].values, rtol=1e-6, atol=0.0)
        assert "constants(" not in out0.attrs["history"]
        assert "constants(" in outc.attrs["history"]

    # eta target (does not expose derived z/r; validates constants and records history)
    eta0 = vertical_interpolate(
        ds,
        target="eta",
        levels=[2, 5],
        variables=["t", "q", "u", "v"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
    )
    etad = vertical_interpolate(
        ds,
        target="eta",
        levels=[2, 5],
        variables=["t", "q", "u", "v"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        constants=default,
    )
    etac = ds.fp.vertical_interpolate(
        target="eta",
        levels=[2, 5],
        variables=["t", "q", "u", "v"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        constants=custom,
    )
    for vname in ("t", "q"):
        np.testing.assert_array_equal(eta0[vname].values, etad[vname].values)
    assert "constants(" not in eta0.attrs["history"]
    assert "constants(" in etac.attrs["history"]

    # model_level target
    ak_t, bk_t = _ifs_ab(4)
    ml0 = vertical_interpolate(
        ds,
        target="model_level",
        target_hybrid_coefficients=(ak_t, bk_t),
        variables=["t", "z"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
    )
    mld = vertical_interpolate(
        ds,
        target="model_level",
        target_hybrid_coefficients=(ak_t, bk_t),
        variables=["t", "z"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        constants=default,
    )
    mlc = vertical_interpolate(
        ds,
        target="model_level",
        target_hybrid_coefficients=(ak_t, bk_t),
        variables=["t", "z"],
        hybrid_coefficients=hc,
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        constants=custom,
    )
    np.testing.assert_array_equal(ml0["z"].values, mld["z"].values)
    assert not np.allclose(ml0["z"].values, mlc["z"].values, rtol=1e-6, atol=0.0)
    assert "constants(" in mlc.attrs["history"]

    # apache_pressure_interpolate (native arrays: (ncol, nlev))
    t_col = np.ascontiguousarray(ds["t"].values.reshape(6, -1).T)
    u_col = np.ascontiguousarray(ds["u"].values.reshape(6, -1).T)
    v_col = np.ascontiguousarray(ds["v"].values.reshape(6, -1).T)
    q_col = np.ascontiguousarray(ds["q"].values.reshape(6, -1).T)
    ps_col = np.ascontiguousarray(ds["sp"].values.reshape(-1))
    targets = np.broadcast_to(
        np.array([30000.0, 50000.0, 80000.0]), (ps_col.size, 3)
    ).copy()
    ap0 = apache_pressure_interpolate(
        t_col, u_col, v_col, q_col, ak, bk, ps_col, targets
    )
    apd = apache_pressure_interpolate(
        t_col, u_col, v_col, q_col, ak, bk, ps_col, targets, constants=default
    )
    apc = apache_pressure_interpolate(
        t_col, u_col, v_col, q_col, ak, bk, ps_col, targets, constants=custom
    )
    np.testing.assert_array_equal(ap0[0], apd[0])
    assert not np.allclose(ap0[0], apc[0], rtol=1e-7, atol=0.0)

    # remap_model_levels_3d (vertical-only + target_orography to exercise FPPS + APACHE 927)
    rm0 = remap_model_levels_3d(
        ds[["t", "u", "v", "q", "sp", "z_sfc"]],
        hybrid_coefficients=hc,
        target_hybrid_coefficients=(ak_t, bk_t),
        source_orography=ds["z_sfc"],
        target_orography=ds["z_sfc"] + 500.0 * 9.80665,
        variables=["t", "u", "v", "q", "sp"],
    )
    rmd = ds[["t", "u", "v", "q", "sp", "z_sfc"]].fp.remap_model_levels_3d(
        hybrid_coefficients=hc,
        target_hybrid_coefficients=(ak_t, bk_t),
        source_orography=ds["z_sfc"],
        target_orography=ds["z_sfc"] + 500.0 * 9.80665,
        variables=["t", "u", "v", "q", "sp"],
        constants=default,
    )
    rmc = remap_model_levels_3d(
        ds[["t", "u", "v", "q", "sp", "z_sfc"]],
        hybrid_coefficients=hc,
        target_hybrid_coefficients=(ak_t, bk_t),
        source_orography=ds["z_sfc"],
        target_orography=ds["z_sfc"] + 500.0 * 9.80665,
        variables=["t", "u", "v", "q", "sp"],
        constants=custom,
    )
    np.testing.assert_array_equal(rm0["t"].values, rmd["t"].values)
    assert not np.allclose(rm0["sp"].values, rmc["sp"].values, rtol=1e-6, atol=0.0)
    assert "constants(" in rmc.attrs["history"]


def test_diagnose_seapre_constants_uniformity_and_validation() -> None:
    import fullpos._fullpos_rs as rs
    from fullpos import ThermodynamicConstants, diagnose_seapre

    ak, bk = _ifs_ab()
    pstpre = np.array(
        [10000.0, 30000.0, 50000.0, 75000.0, 90000.0, 100000.0], dtype=np.float64
    )
    targets = np.array([5000.0, 25000.0, 60000.0, 101000.0], dtype=np.float64)
    default = ThermodynamicConstants()
    custom = {"rd": 287.0, "g": 9.81}

    idx0 = diagnose_seapre(targets, standard_pressures=pstpre)
    idxd = diagnose_seapre(targets, standard_pressures=pstpre, constants=default)
    idxc = diagnose_seapre(targets, standard_pressures=pstpre, constants=custom)
    np.testing.assert_array_equal(idx0, idxd)
    np.testing.assert_array_equal(idx0, idxc)

    hyb0 = diagnose_seapre(targets, hybrid_coefficients=(ak, bk))
    hybc = diagnose_seapre(targets, hybrid_coefficients=(ak, bk), constants=custom)
    np.testing.assert_array_equal(hyb0, hybc)

    rs0 = rs.seapre_level_search(targets, pstpre, None, None, None)
    rsc = rs.seapre_level_search(targets, pstpre, None, None, None, custom)
    np.testing.assert_array_equal(rs0, rsc)

    with pytest.raises(ValueError):
        diagnose_seapre(targets, standard_pressures=pstpre, constants={"g": 0.0})
    with pytest.raises(TypeError):
        diagnose_seapre(targets, standard_pressures=pstpre, constants="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rs.seapre_level_search(targets, pstpre, None, None, None, {"rd": -1.0})


def test_standard_surface_pressure_python_override_and_streaming_parity() -> None:
    import fullpos._fullpos_rs as rs
    from fullpos import (
        StreamingVerticalInterpAccumulator,
        ThermodynamicConstants,
        apache_pressure_interpolate,
    )

    tc_same = ThermodynamicConstants(standard_surface_pressure=101_325.0)
    tc_100k = ThermodynamicConstants(standard_surface_pressure=100_000.0)
    assert tc_same.is_default
    assert not tc_100k.is_default
    assert tc_100k.overrides() == {"standard_surface_pressure": 100_000.0}
    assert tc_100k.to_dict()["standard_surface_pressure"] == 100_000.0
    assert repr(tc_100k) == "ThermodynamicConstants(standard_surface_pressure=100000.0)"
    assert (
        ThermodynamicConstants.from_mapping({"standard_surface_pressure": 100_000.0})
        == tc_100k
    )
    assert pickle.loads(pickle.dumps(tc_100k)) == tc_100k

    # Replacing an unrelated constant preserves custom standard_surface_pressure.
    tc_replaced = tc_100k.replace(g=9.81)
    assert tc_replaced.standard_surface_pressure == 100_000.0
    assert tc_replaced.g == 9.81
    assert (
        tc_replaced.replace(
            standard_surface_pressure=95_000.0
        ).standard_surface_pressure
        == 95_000.0
    )

    nlev = 6
    ak, bk = _ifs_ab(nlev)
    ps = np.array([101_200.0, 96_500.0], dtype=np.float64)
    orog = np.array([0.0, 4_500.0], dtype=np.float64)
    t_prof = np.array(
        [
            [218.0, 232.0, 250.0, 268.0, 280.0, 291.0],
            [216.0, 230.0, 248.0, 265.0, 277.0, 287.0],
        ],
        dtype=np.float64,
    )
    q_prof = np.full((2, nlev), 2e-3, dtype=np.float64)
    u_prof = np.linspace(20.0, 4.0, nlev)[None, :].repeat(2, axis=0)
    v_prof = np.linspace(-3.0, 3.0, nlev)[None, :].repeat(2, axis=0)
    levels = np.array([30_000.0, 70_000.0], dtype=np.float64)
    targets = np.broadcast_to(levels, (ps.size, levels.size)).copy()

    # 1. pressure_ppt
    ppt0 = rs.pressure_ppt(t_prof, ak, bk, ps, levels)
    ppt_same = rs.pressure_ppt(t_prof, ak, bk, ps, levels, constants=tc_same)
    ppt_100k = rs.pressure_ppt(t_prof, ak, bk, ps, levels, constants=tc_100k)
    np.testing.assert_array_equal(ppt0, ppt_same)
    assert np.max(np.abs(ppt0 - ppt_100k)) > 1e-3

    # 2. pressure_ppgeop
    pg0 = rs.pressure_ppgeop(t_prof, ak, bk, ps, orog, levels, specific_humidity=q_prof)
    pg_same = rs.pressure_ppgeop(
        t_prof, ak, bk, ps, orog, levels, specific_humidity=q_prof, constants=tc_same
    )
    pg_100k = rs.pressure_ppgeop(
        t_prof, ak, bk, ps, orog, levels, specific_humidity=q_prof, constants=tc_100k
    )
    np.testing.assert_array_equal(pg0, pg_same)
    assert np.max(np.abs(pg0 - pg_100k)) > 0.1

    # 3. apache_pressure_interpolate
    ap0 = apache_pressure_interpolate(
        t_prof, u_prof, v_prof, q_prof, ak, bk, ps, targets
    )
    ap_same = apache_pressure_interpolate(
        t_prof, u_prof, v_prof, q_prof, ak, bk, ps, targets, constants=tc_same
    )
    ap_100k = apache_pressure_interpolate(
        t_prof, u_prof, v_prof, q_prof, ak, bk, ps, targets, constants=tc_100k
    )
    np.testing.assert_array_equal(ap0[0], ap_same[0])
    assert np.max(np.abs(ap0[0] - ap_100k[0])) > 1e-3

    # 4. temperature_pressures (nlextrap crossing between 101325 Pa and 100000 Pa)
    ak_tp = np.array(
        [0.0, 25_000.0, 60_000.0, 97_400.0, 99_000.0, 0.0], dtype=np.float64
    )
    bk_tp = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ps_tp = np.array([101_000.0, 100_500.0], dtype=np.float64)
    t_tp = np.array(
        [
            [225.0, 260.0, 282.0, 287.5, 288.0],
            [224.0, 258.0, 281.0, 287.6, 288.1],
        ],
        dtype=np.float64,
    )
    t_isotherm = np.array([288.3], dtype=np.float64)
    tp0 = rs.temperature_pressures(t_tp, ak_tp, bk_tp, ps_tp, t_isotherm)
    tp_same = rs.temperature_pressures(
        t_tp, ak_tp, bk_tp, ps_tp, t_isotherm, constants=tc_same
    )
    tp_100k = rs.temperature_pressures(
        t_tp, ak_tp, bk_tp, ps_tp, t_isotherm, constants=tc_100k
    )
    np.testing.assert_array_equal(tp0, tp_same)
    assert np.max(np.abs(tp0 - tp_100k)) > 10.0

    # 5. StreamingVerticalInterpAccumulator (ppt & ppgeop) matches monolithic under custom P0
    for mode, mono_ref in (("ppt", ppt_100k), ("ppgeop", pg_100k)):
        acc = StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            levels,
            orog=orog if mode == "ppgeop" else None,
            constants=tc_100k,
        )
        for k_start, k_stop in ((4, 6), (2, 4), (0, 2)):
            acc.update(
                k_start,
                k_stop,
                t_prof[:, k_start:k_stop],
                q_prof[:, k_start:k_stop] if mode == "ppgeop" else None,
            )
        stream_out = acc.finalize()
        np.testing.assert_allclose(stream_out, mono_ref, rtol=1e-12, atol=1e-10)


def test_tetens_and_triple_point_constants_sensitivity() -> None:
    from fullpos import ThermodynamicConstants, diagnose_relative_humidity

    tc_def = ThermodynamicConstants()
    tc_tet = ThermodynamicConstants(
        es_triple_point=612.0,
        r3les=17.6,
        r4les=30.0,
        r3ies=22.5,
        r4ies=-1.0,
        rtice_offset=18.0,
    )
    assert not tc_tet.is_default
    assert tc_tet.overrides() == {
        "es_triple_point": 612.0,
        "r3les": 17.6,
        "r4les": 30.0,
        "r3ies": 22.5,
        "r4ies": -1.0,
        "rtice_offset": 18.0,
    }
    assert ThermodynamicConstants.from_mapping(tc_tet.to_dict()) == tc_tet
    assert pickle.loads(pickle.dumps(tc_tet)) == tc_tet
    assert tc_tet.replace(es_triple_point=611.21).es_triple_point == 611.21
    assert "es_triple_point=612.0" in repr(tc_tet)

    t_da = xr.DataArray(
        np.array([[225.0], [260.0], [290.0]], dtype=np.float64),
        dims=("level", "col"),
        coords={"level": np.array([25_000.0, 60_000.0, 95_000.0])},
    )
    q_da = xr.DataArray(
        np.array([[2.0e-5], [5.0e-4], [5.0e-3]], dtype=np.float64),
        dims=("level", "col"),
        coords={"level": t_da.coords["level"]},
    )

    rh_none = diagnose_relative_humidity(
        t_da, q_da, pressure=t_da.coords["level"], clip=False
    )
    rh_def = diagnose_relative_humidity(
        t_da, q_da, pressure=t_da.coords["level"], clip=False, constants=tc_def
    )
    np.testing.assert_array_equal(rh_none.values, rh_def.values)

    for ov in (
        {"es_triple_point": 620.0},
        {"r3les": 18.0},
        {"r4les": 30.0},
        {"r3ies": 23.0},
        {"r4ies": -2.0},
        {"rtice_offset": 15.0},
    ):
        rh_alt = diagnose_relative_humidity(
            t_da, q_da, pressure=t_da.coords["level"], clip=False, constants=ov
        )
        assert not np.allclose(rh_alt.values, rh_none.values, rtol=1e-7, atol=0.0)
        assert "constants(" in rh_alt.attrs["history"]

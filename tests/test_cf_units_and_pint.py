"""Tests for the shared CF unit engine (``fullpos._units``) and optional Pint support."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos._units import (
    QUANTITY_SPECS,
    convert_to_si,
    merge_pint_context,
    resolve_unit_conversion,
)
from fullpos._vertical._common import resolve_pressure_scale_to_pa

# ---------------------------------------------------------------------------
# 1. Core _units engine: conversions, affine temperature, zero-copy, errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("unit_str", "quantity", "raw", "expected"),
    [
        # Pressure
        ("Pa", "pressure", 101325.0, 101325.0),
        ("hPa", "pressure", 850.0, 85000.0),
        ("mb", "pressure", 500.0, 50000.0),
        ("mbar", "pressure", 1000.0, 100000.0),
        ("kPa", "pressure", 101.325, 101325.0),
        ("bar", "pressure", 1.0, 100000.0),
        # Temperature (affine)
        ("K", "temperature", 288.15, 288.15),
        ("degC", "temperature", 0.0, 273.15),
        ("C", "temperature", 20.0, 293.15),
        ("°C", "temperature", -10.0, 263.15),
        ("celsius", "temperature", 15.0, 288.15),
        ("degF", "temperature", 32.0, 273.15),
        ("degF", "temperature", 212.0, 373.15),
        # Temperature difference (scale only, no offset)
        ("degC", "temperature_difference", 5.0, 5.0),
        ("K", "temperature_difference", 5.0, 5.0),
        ("degF", "temperature_difference", 9.0, 5.0),
        # Specific humidity / mixing ratio
        ("kg kg-1", "specific_humidity", 0.012, 0.012),
        ("g kg-1", "specific_humidity", 12.0, 0.012),
        ("g/kg", "specific_humidity", 8.5, 0.0085),
        ("%", "specific_humidity", 1.5, 0.015),
        ("g kg-1", "mixing_ratio", 5.0, 0.005),
        # Height / length
        ("m", "height", 1500.0, 1500.0),
        ("km", "height", 1.5, 1500.0),
        ("cm", "height", 250.0, 2.5),
        ("ft", "height", 1000.0, 304.8),
        # Wind speed
        ("m s-1", "wind_speed", 10.0, 10.0),
        ("kt", "wind_speed", 10.0, 10.0 * 1852.0 / 3600.0),
        ("knots", "wind_speed", 20.0, 20.0 * 1852.0 / 3600.0),
        ("km h-1", "wind_speed", 36.0, 10.0),
        ("km/h", "wind_speed", 72.0, 20.0),
        # Geopotential & specific energy
        ("m2 s-2", "geopotential", 9806.65, 9806.65),
        ("J kg-1", "geopotential", 5000.0, 5000.0),
        ("kJ kg-1", "specific_energy", 2.5, 2500.0),
        # Angle
        ("rad", "angle", 0.5, 0.5),
        ("degrees", "angle", 180.0, np.pi),
        ("deg", "angle", 90.0, 0.5 * np.pi),
        # Time & frequency
        ("min", "time", 2.0, 120.0),
        ("h", "time", 1.0, 3600.0),
        ("s-1", "frequency", 1e-4, 1e-4),
        # Dimensionless
        ("1", "dimensionless", 0.75, 0.75),
        ("%", "dimensionless", 75.0, 0.75),
        # Density
        ("kg m-3", "density", 1.225, 1.225),
        ("g m-3", "density", 1225.0, 1.225),
    ],
)
def test_resolve_unit_conversion_canonical_table(
    unit_str: str,
    quantity: str,
    raw: float,
    expected: float,
) -> None:
    scale, offset = resolve_unit_conversion(unit_str, quantity, name="field")
    assert np.isclose(raw * scale + offset, expected, rtol=1e-12, atol=1e-12)


def test_convert_to_si_zero_copy_for_unitless_and_si_inputs() -> None:
    arr = np.array([280.0, 290.0], dtype=np.float64)
    out_arr, ctx_arr = convert_to_si(arr, "temperature", name="t")
    assert out_arr is arr
    assert ctx_arr is None

    da_unitless = xr.DataArray(arr, dims=("x",))
    out_u, ctx_u = convert_to_si(da_unitless, "temperature", name="t")
    assert out_u is da_unitless
    assert ctx_u is None

    da_si = xr.DataArray(arr, dims=("x",), attrs={"units": "K"})
    out_si, ctx_si = convert_to_si(da_si, "temperature", name="t")
    assert out_si is da_si
    assert ctx_si is None

    da_empty = xr.DataArray(arr, dims=("x",), attrs={"units": "   "})
    out_e, ctx_e = convert_to_si(da_empty, "temperature", name="t")
    assert out_e is da_empty
    assert ctx_e is None


@pytest.mark.parametrize(
    ("bad_unit", "quantity"),
    [
        ("invalid_unit", "pressure"),
        ("foo", "temperature"),
        ("K", "pressure"),
        ("m s-1", "temperature"),
        ("Pa", "specific_humidity"),
        ("kg m-3", "height"),
        ("hPa", "wind_speed"),
    ],
)
def test_strict_unit_validation_raises_actionable_value_error(
    bad_unit: str,
    quantity: str,
) -> None:
    da = xr.DataArray(np.array([1.0, 2.0]), dims=("x",), attrs={"units": bad_unit})
    with pytest.raises(ValueError) as exc_info:
        convert_to_si(da, quantity, name="my_field")
    msg = str(exc_info.value)
    assert "my_field" in msg
    assert bad_unit in msg
    assert QUANTITY_SPECS[quantity].si_unit in msg


@pytest.mark.parametrize("bad_unit", ["invalid_unit", "K", "m s-1", "kg kg-1", "degC"])
def test_resolve_pressure_scale_to_pa_rejects_invalid_and_incompatible_units(
    bad_unit: str,
) -> None:
    p_da = xr.DataArray(
        np.array([1000.0]),
        dims=("level",),
        name="surface_pressure",
        attrs={"units": bad_unit},
    )
    with pytest.raises(ValueError) as exc_info:
        resolve_pressure_scale_to_pa(p_da)
    msg = str(exc_info.value)
    assert "surface_pressure" in msg
    assert bad_unit in msg


def test_merge_pint_context_variadic() -> None:
    assert merge_pint_context() is None
    assert merge_pint_context(None, None, None) is None


# ---------------------------------------------------------------------------
# 2. End-to-end CF unit parity across fullpos.vertical
# ---------------------------------------------------------------------------


def _make_hybrid_column_dataset() -> tuple[xr.Dataset, tuple[np.ndarray, np.ndarray]]:
    nlev, ny, nx = 6, 2, 3
    ak = np.array(
        [0.0, 5000.0, 12000.0, 18000.0, 15000.0, 6000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.05, 0.18, 0.42, 0.68, 0.88, 1.0], dtype=np.float64)
    sp = np.full((ny, nx), 101325.0, dtype=np.float64)
    t = np.linspace(220.0, 295.0, nlev, dtype=np.float64)[:, None, None] * np.ones(
        (1, ny, nx)
    )
    q = np.linspace(1e-4, 0.012, nlev, dtype=np.float64)[:, None, None] * np.ones(
        (1, ny, nx)
    )
    u = np.linspace(25.0, 5.0, nlev, dtype=np.float64)[:, None, None] * np.ones(
        (1, ny, nx)
    )
    v = np.linspace(-8.0, 3.0, nlev, dtype=np.float64)[:, None, None] * np.ones(
        (1, ny, nx)
    )
    z_sfc = np.full((ny, nx), 980.665, dtype=np.float64)
    coords = {
        "hybrid": np.arange(1, nlev + 1),
        "y": np.arange(ny),
        "x": np.arange(nx),
    }
    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t, dims=("hybrid", "y", "x"), coords=coords, attrs={"units": "K"}
            ),
            "q": xr.DataArray(
                q, dims=("hybrid", "y", "x"), coords=coords, attrs={"units": "kg kg-1"}
            ),
            "u": xr.DataArray(
                u, dims=("hybrid", "y", "x"), coords=coords, attrs={"units": "m s-1"}
            ),
            "v": xr.DataArray(
                v, dims=("hybrid", "y", "x"), coords=coords, attrs={"units": "m s-1"}
            ),
            "sp": xr.DataArray(
                sp,
                dims=("y", "x"),
                coords={"y": coords["y"], "x": coords["x"]},
                attrs={"units": "Pa"},
            ),
            "z_sfc": xr.DataArray(
                z_sfc,
                dims=("y", "x"),
                coords={"y": coords["y"], "x": coords["x"]},
                attrs={"units": "m2 s-2"},
            ),
        }
    )
    return ds, (ak, bk)


def test_vertical_diagnostics_cf_unit_parity() -> None:
    from fullpos.vertical import (
        diagnose_freezing_level,
        diagnose_geopotential,
        diagnose_msl,
        diagnose_relative_humidity,
        diagnose_tcwv,
        diagnose_wet_bulb_potential_temperature,
        diagnose_wind_gust,
    )

    ds, hc = _make_hybrid_column_dataset()

    t_c = ds["t"] - 273.15
    t_c.attrs = {"units": "degC"}
    q_g = ds["q"] * 1000.0
    q_g.attrs = {"units": "g kg-1"}
    sp_hpa = ds["sp"] / 100.0
    sp_hpa.attrs = {"units": "hPa"}
    kt_factor = 3600.0 / 1852.0
    u_kt = ds["u"] * kt_factor
    u_kt.attrs = {"units": "kt"}
    v_kt = ds["v"] * kt_factor
    v_kt.attrs = {"units": "kt"}

    # diagnose_relative_humidity
    rh_si = diagnose_relative_humidity(
        ds["t"], ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc
    )
    rh_cf = diagnose_relative_humidity(
        t_c, q_g, surface_pressure=sp_hpa, hybrid_coefficients=hc
    )
    np.testing.assert_allclose(rh_cf.values, rh_si.values, rtol=1e-12, atol=1e-12)

    # diagnose_geopotential
    gh_si = diagnose_geopotential(
        ds["t"],
        levels=[85000.0, 50000.0],
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        specific_humidity=ds["q"],
        hybrid_coefficients=hc,
        height=True,
    )
    gh_cf = diagnose_geopotential(
        t_c,
        levels=[85000.0, 50000.0],
        surface_pressure=sp_hpa,
        orography_geopotential=ds["z_sfc"],
        specific_humidity=q_g,
        hybrid_coefficients=hc,
        height=True,
    )
    np.testing.assert_allclose(gh_cf.values, gh_si.values, rtol=1e-12, atol=1e-9)

    # diagnose_msl
    msl_si = diagnose_msl(
        ds["sp"],
        orography_geopotential=ds["z_sfc"],
        temperature=ds["t"],
        hybrid_coefficients=hc,
    )
    msl_cf = diagnose_msl(
        sp_hpa,
        orography_geopotential=ds["z_sfc"],
        temperature=t_c,
        hybrid_coefficients=hc,
    )
    np.testing.assert_allclose(msl_cf.values, msl_si.values, rtol=1e-12, atol=1e-9)

    # diagnose_tcwv
    tcwv_si = diagnose_tcwv(ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc)
    tcwv_cf = diagnose_tcwv(q_g, surface_pressure=sp_hpa, hybrid_coefficients=hc)
    np.testing.assert_allclose(tcwv_cf.values, tcwv_si.values, rtol=1e-12, atol=1e-12)

    # diagnose_freezing_level
    fl_si = diagnose_freezing_level(
        ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
    )
    fl_cf = diagnose_freezing_level(
        t_c,
        specific_humidity=q_g,
        surface_pressure=sp_hpa,
        orography_geopotential=ds["z_sfc"],
        hybrid_coefficients=hc,
    )
    np.testing.assert_allclose(
        fl_cf["height"].values, fl_si["height"].values, rtol=1e-12, atol=1e-9
    )

    # diagnose_wind_gust
    t2m_si = ds["t"].isel(hybrid=-1)
    t2m_c = t_c.isel(hybrid=-1)
    t_skin_si = (t2m_si + 2.0).assign_attrs(units="K")
    t_skin_c = (t2m_c + 2.0).assign_attrs(units="degC")
    wg_si = diagnose_wind_gust(
        ds["u"].isel(hybrid=-1), ds["v"].isel(hybrid=-1), t2m=t2m_si, t_skin=t_skin_si
    )
    wg_cf = diagnose_wind_gust(
        u_kt.isel(hybrid=-1), v_kt.isel(hybrid=-1), t2m=t2m_c, t_skin=t_skin_c
    )
    np.testing.assert_allclose(wg_cf.values, wg_si.values, rtol=1e-12, atol=1e-12)

    # diagnose_wet_bulb_potential_temperature
    thw_si = diagnose_wet_bulb_potential_temperature(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=hc,
    )
    thw_cf = diagnose_wet_bulb_potential_temperature(
        t_c,
        q_g,
        surface_pressure=sp_hpa,
        hybrid_coefficients=hc,
    )
    np.testing.assert_allclose(thw_cf.values, thw_si.values, rtol=1e-12, atol=1e-9)

    # Invalid unit raises ValueError in vertical diagnostic
    bad_t = ds["t"].copy()
    bad_t.attrs = {"units": "m s-1"}
    with pytest.raises(ValueError, match="temperature"):
        diagnose_relative_humidity(
            bad_t, ds["q"], surface_pressure=ds["sp"], hybrid_coefficients=hc
        )


# ---------------------------------------------------------------------------
# 3. End-to-end CF unit parity across all 14 fullpos.physics modules
# ---------------------------------------------------------------------------


def test_all_14_physics_modules_cf_unit_parity() -> None:
    import fullpos.physics as fpp

    ny, nx, nlev = 2, 3, 5
    kt_factor = 3600.0 / 1852.0

    # 1. moist_thermo: diagnose_satur
    p_pa = xr.DataArray(
        np.full((ny, nx), 85000.0), dims=("y", "x"), attrs={"units": "Pa"}
    )
    t_k = xr.DataArray(np.full((ny, nx), 283.15), dims=("y", "x"), attrs={"units": "K"})
    p_hpa = xr.DataArray(
        np.full((ny, nx), 850.0), dims=("y", "x"), attrs={"units": "hPa"}
    )
    t_c = xr.DataArray(
        np.full((ny, nx), 10.0), dims=("y", "x"), attrs={"units": "degC"}
    )
    np.testing.assert_allclose(
        fpp.diagnose_satur(p_hpa, t_c).values,
        fpp.diagnose_satur(p_pa, t_k).values,
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. surface_layer: diagnose_monin_obukhov_from_fluxes
    sshf = xr.DataArray(
        np.full((ny, nx), -50.0), dims=("y", "x"), attrs={"units": "W m-2"}
    )
    slhf = xr.DataArray(
        np.full((ny, nx), -100.0), dims=("y", "x"), attrs={"units": "W m-2"}
    )
    ewss = xr.DataArray(
        np.full((ny, nx), 0.15), dims=("y", "x"), attrs={"units": "N m-2"}
    )
    nsss = xr.DataArray(
        np.full((ny, nx), 0.05), dims=("y", "x"), attrs={"units": "N m-2"}
    )
    q_si = xr.DataArray(
        np.full((ny, nx), 0.008), dims=("y", "x"), attrs={"units": "kg kg-1"}
    )
    q_g = xr.DataArray(
        np.full((ny, nx), 8.0), dims=("y", "x"), attrs={"units": "g kg-1"}
    )
    z_m = xr.DataArray(np.full((ny, nx), 10.0), dims=("y", "x"), attrs={"units": "m"})
    z_km = xr.DataArray(np.full((ny, nx), 0.01), dims=("y", "x"), attrs={"units": "km"})
    mo_si = fpp.diagnose_monin_obukhov_from_fluxes(
        sshf, slhf, ewss, nsss, t_k, q_si, p_pa, z_m
    )
    mo_cf = fpp.diagnose_monin_obukhov_from_fluxes(
        sshf, slhf, ewss, nsss, t_c, q_g, p_hpa, z_km
    )
    np.testing.assert_allclose(
        mo_cf["u_star"].values, mo_si["u_star"].values, rtol=1e-12, atol=1e-12
    )

    # Shared 3D column fields
    p_h_arr = np.linspace(20000.0, 100000.0, nlev + 1)[:, None, None] * np.ones(
        (1, ny, nx)
    )
    p_f_arr = 0.5 * (p_h_arr[:-1] + p_h_arr[1:])
    t_3d_arr = np.linspace(230.0, 290.0, nlev)[:, None, None] * np.ones((1, ny, nx))
    q_3d_arr = np.linspace(0.0005, 0.010, nlev)[:, None, None] * np.ones((1, ny, nx))
    u_3d_arr = np.linspace(20.0, 5.0, nlev)[:, None, None] * np.ones((1, ny, nx))
    v_3d_arr = np.linspace(-5.0, 2.0, nlev)[:, None, None] * np.ones((1, ny, nx))
    geom_h_arr = np.linspace(110000.0, 0.0, nlev + 1)[:, None, None] * np.ones(
        (1, ny, nx)
    )
    geom_f_arr = 0.5 * (geom_h_arr[:-1] + geom_h_arr[1:])

    p_h_da = xr.DataArray(p_h_arr, dims=("level_half", "y", "x"), attrs={"units": "Pa"})
    p_h_hpa = xr.DataArray(
        p_h_arr / 100.0, dims=("level_half", "y", "x"), attrs={"units": "hPa"}
    )
    p_f_da = xr.DataArray(p_f_arr, dims=("level", "y", "x"), attrs={"units": "Pa"})
    p_f_hpa = xr.DataArray(
        p_f_arr / 100.0, dims=("level", "y", "x"), attrs={"units": "hPa"}
    )
    t_3d_da = xr.DataArray(t_3d_arr, dims=("level", "y", "x"), attrs={"units": "K"})
    t_3d_c = xr.DataArray(
        t_3d_arr - 273.15, dims=("level", "y", "x"), attrs={"units": "degC"}
    )
    q_3d_da = xr.DataArray(
        q_3d_arr, dims=("level", "y", "x"), attrs={"units": "kg kg-1"}
    )
    q_3d_g = xr.DataArray(
        q_3d_arr * 1000.0, dims=("level", "y", "x"), attrs={"units": "g kg-1"}
    )
    u_3d_da = xr.DataArray(u_3d_arr, dims=("level", "y", "x"), attrs={"units": "m s-1"})
    u_3d_kt = xr.DataArray(
        u_3d_arr * kt_factor, dims=("level", "y", "x"), attrs={"units": "kt"}
    )
    v_3d_da = xr.DataArray(v_3d_arr, dims=("level", "y", "x"), attrs={"units": "m s-1"})
    v_3d_kt = xr.DataArray(
        v_3d_arr * kt_factor, dims=("level", "y", "x"), attrs={"units": "kt"}
    )
    geom_f_da = xr.DataArray(
        geom_f_arr, dims=("level", "y", "x"), attrs={"units": "m2 s-2"}
    )
    geom_h_da = xr.DataArray(
        geom_h_arr, dims=("level_half", "y", "x"), attrs={"units": "m2 s-2"}
    )

    # 3. eddy_diffusivity: diagnose_eddy_diffusivity
    cptgz = xr.DataArray(
        1004.7 * t_3d_arr + geom_f_arr,
        dims=("level", "y", "x"),
        attrs={"units": "J kg-1"},
    )
    z0m = xr.DataArray(np.full((ny, nx), 0.1), dims=("y", "x"), attrs={"units": "m"})
    z0m_cm = xr.DataArray(
        np.full((ny, nx), 10.0), dims=("y", "x"), attrs={"units": "cm"}
    )
    flx = xr.DataArray(np.full((ny, nx), 1.0), dims=("y", "x"))
    ed_si = fpp.diagnose_eddy_diffusivity(
        u_3d_da,
        v_3d_da,
        t_3d_da,
        q_3d_da,
        p_f_da,
        geom_f_da,
        cptgz,
        p_h_da,
        geom_h_da,
        z0m,
        flx,
        flx,
        flx,
        flx,
    )
    ed_cf = fpp.diagnose_eddy_diffusivity(
        u_3d_kt,
        v_3d_kt,
        t_3d_c,
        q_3d_g,
        p_f_hpa,
        geom_f_da,
        cptgz,
        p_h_hpa,
        geom_h_da,
        z0m_cm,
        flx,
        flx,
        flx,
        flx,
    )
    np.testing.assert_allclose(
        ed_cf["km"].values, ed_si["km"].values, rtol=1e-11, atol=1e-12
    )

    # 4. turbulence_edr: diagnose_upper_level_edr
    tend_u = xr.DataArray(
        np.full((nlev, ny, nx), -1e-4),
        dims=("level", "y", "x"),
        attrs={"units": "m s-2"},
    )
    tend_v = xr.DataArray(
        np.full((nlev, ny, nx), 5e-5),
        dims=("level", "y", "x"),
        attrs={"units": "m s-2"},
    )
    disscu = xr.DataArray(np.full((nlev, ny, nx), 1e-4), dims=("level", "y", "x"))
    edr_si = fpp.diagnose_upper_level_edr(
        u_3d_da,
        v_3d_da,
        tend_u,
        tend_v,
        tend_u,
        tend_v,
        disscu,
    )
    edr_cf = fpp.diagnose_upper_level_edr(
        u_3d_kt,
        v_3d_kt,
        tend_u,
        tend_v,
        tend_u,
        tend_v,
        disscu,
    )
    np.testing.assert_allclose(
        edr_cf["edr_cat"].values, edr_si["edr_cat"].values, rtol=1e-11, atol=1e-12
    )

    # 5. gravity_wave: diagnose_sso_setup
    phstd = xr.DataArray(
        np.full((ny, nx), 150.0), dims=("y", "x"), attrs={"units": "m"}
    )
    phstd_km = xr.DataArray(
        np.full((ny, nx), 0.15), dims=("y", "x"), attrs={"units": "km"}
    )
    pgamma = xr.DataArray(np.full((ny, nx), 0.5), dims=("y", "x"), attrs={"units": "1"})
    ptheta = xr.DataArray(
        np.full((ny, nx), 0.3), dims=("y", "x"), attrs={"units": "rad"}
    )
    psig = xr.DataArray(np.full((ny, nx), 0.02), dims=("y", "x"), attrs={"units": "1"})
    sso_si = fpp.diagnose_sso_setup(
        t_3d_da,
        u_3d_da,
        v_3d_da,
        p_f_da,
        p_h_da,
        geom_f_da,
        phstd,
        pgamma,
        ptheta,
        psig,
    )
    sso_cf = fpp.diagnose_sso_setup(
        t_3d_c,
        u_3d_kt,
        v_3d_kt,
        p_f_hpa,
        p_h_hpa,
        geom_f_da,
        phstd_km,
        pgamma,
        ptheta,
        psig,
    )
    np.testing.assert_allclose(
        sso_cf["ulow"].values, sso_si["ulow"].values, rtol=1e-11, atol=1e-12
    )

    # 6. aerosol: diagnose_aerosol_lidar_532nm
    dp_da = xr.DataArray(
        np.diff(p_h_arr, axis=0), dims=("level", "y", "x"), attrs={"units": "Pa"}
    )
    dp_hpa = xr.DataArray(
        np.diff(p_h_arr, axis=0) / 100.0,
        dims=("level", "y", "x"),
        attrs={"units": "hPa"},
    )
    dz_da = xr.DataArray(
        np.full((nlev, ny, nx), 1000.0), dims=("level", "y", "x"), attrs={"units": "m"}
    )
    dz_km = xr.DataArray(
        np.full((nlev, ny, nx), 1.0), dims=("level", "y", "x"), attrs={"units": "km"}
    )
    rh_3d = xr.DataArray(np.full((nlev, ny, nx), 0.6), dims=("level", "y", "x"))
    ss1 = xr.DataArray(
        np.full((nlev, ny, nx), 1e-8),
        dims=("level", "y", "x"),
        attrs={"units": "kg kg-1"},
    )
    ss1_g = xr.DataArray(
        np.full((nlev, ny, nx), 1e-5),
        dims=("level", "y", "x"),
        attrs={"units": "g kg-1"},
    )
    lid_si = fpp.diagnose_aerosol_lidar_532nm(
        p_f_da, dp_da, dz_da, t_3d_da, rh_3d, species=[ss1] * 11
    )
    lid_cf = fpp.diagnose_aerosol_lidar_532nm(
        p_f_hpa, dp_hpa, dz_km, t_3d_c, rh_3d, species=[ss1_g] * 11
    )
    np.testing.assert_allclose(
        lid_cf["backscatter_aer"].values,
        lid_si["backscatter_aer"].values,
        rtol=1e-11,
        atol=1e-15,
    )

    # 7. aerosol_deposition: diagnose_aerosol_dry_deposition_velocity
    season = xr.DataArray(np.ones((ny, nx), dtype=np.int32), dims=("y", "x"))
    veg = xr.DataArray(np.full((ny, nx), 5, dtype=np.int32), dims=("y", "x"))
    rho_p = xr.DataArray(
        np.full((ny, nx), 1500.0), dims=("y", "x"), attrs={"units": "kg m-3"}
    )
    diam_m = xr.DataArray(
        np.full((ny, nx), 1e-6), dims=("y", "x"), attrs={"units": "m"}
    )
    diam_mm = xr.DataArray(
        np.full((ny, nx), 1e-3), dims=("y", "x"), attrs={"units": "mm"}
    )
    sigma = xr.DataArray(np.full((ny, nx), 2.0), dims=("y", "x"), attrs={"units": "1"})
    ustar = xr.DataArray(
        np.full((ny, nx), 0.3), dims=("y", "x"), attrs={"units": "m s-1"}
    )
    ustar_kt = xr.DataArray(
        np.full((ny, nx), 0.3 * kt_factor), dims=("y", "x"), attrs={"units": "kt"}
    )
    rho_air = xr.DataArray(
        np.full((ny, nx), 1.2), dims=("y", "x"), attrs={"units": "kg m-3"}
    )
    dd_si = fpp.diagnose_aerosol_dry_deposition_velocity(
        season, veg, rho_p, diam_m, sigma, z0m, ustar, t_k, rho_air
    )
    dd_cf = fpp.diagnose_aerosol_dry_deposition_velocity(
        season, veg, rho_p, diam_mm, sigma, z0m_cm, ustar_kt, t_c, rho_air
    )
    xr.testing.assert_allclose(dd_cf, dd_si, rtol=1e-11, atol=1e-15)

    # 8. clouds_fog: diagnose_cloud_cover
    cc_da = xr.DataArray(
        np.full((nlev, ny, nx), 0.4), dims=("level", "y", "x"), attrs={"units": "1"}
    )
    cc_pct = xr.DataArray(
        np.full((nlev, ny, nx), 40.0), dims=("level", "y", "x"), attrs={"units": "%"}
    )
    cc_si = fpp.diagnose_cloud_cover(p_h_da, cc_da)
    cc_cf = fpp.diagnose_cloud_cover(p_h_hpa, cc_pct)
    np.testing.assert_allclose(
        cc_cf["tcc"].values, cc_si["tcc"].values, rtol=1e-12, atol=1e-12
    )

    # 9. pbl: diagnose_eis
    t_up_k = xr.DataArray(
        np.full((ny, nx), 275.0), dims=("y", "x"), attrs={"units": "K"}
    )
    t_up_c = xr.DataArray(
        np.full((ny, nx), 275.0 - 273.15), dims=("y", "x"), attrs={"units": "degC"}
    )
    p_up_pa = xr.DataArray(
        np.full((ny, nx), 70000.0), dims=("y", "x"), attrs={"units": "Pa"}
    )
    p_up_hpa = xr.DataArray(
        np.full((ny, nx), 700.0), dims=("y", "x"), attrs={"units": "hPa"}
    )
    geom_up = xr.DataArray(
        np.full((ny, nx), 30000.0), dims=("y", "x"), attrs={"units": "m2 s-2"}
    )
    eis_si = fpp.diagnose_eis(t_k, q_si, p_pa, t_up_k, p_up_pa, geom_up)
    eis_cf = fpp.diagnose_eis(t_c, q_g, p_hpa, t_up_c, p_up_hpa, geom_up)
    np.testing.assert_allclose(
        eis_cf["eis"].values, eis_si["eis"].values, rtol=1e-11, atol=1e-11
    )

    # 10. convection: diagnose_convective_env_init
    q_sen = fpp.diagnose_satur(p_f_da, t_3d_da, flag="convection")
    q_sen_g = xr.DataArray(
        q_sen.values * 1000.0, dims=q_sen.dims, attrs={"units": "g kg-1"}
    )
    conv_si = fpp.diagnose_convective_env_init(
        t_3d_da, q_3d_da, q_sen, geom_f_da, geom_h_da, p_h_da
    )
    conv_cf = fpp.diagnose_convective_env_init(
        t_3d_c, q_3d_g, q_sen_g, geom_f_da, geom_h_da, p_h_hpa
    )
    np.testing.assert_allclose(
        conv_cf["t_enh"].values, conv_si["t_enh"].values, rtol=1e-11, atol=1e-11
    )

    # 11. radiation_microphysics: diagnose_liquid_effective_radius
    q_liq = xr.DataArray(
        np.full((nlev, ny, nx), 2e-4),
        dims=("level", "y", "x"),
        attrs={"units": "kg kg-1"},
    )
    q_liq_g = xr.DataArray(
        np.full((nlev, ny, nx), 0.2),
        dims=("level", "y", "x"),
        attrs={"units": "g kg-1"},
    )
    q_rain = xr.DataArray(
        np.full((nlev, ny, nx), 1e-5),
        dims=("level", "y", "x"),
        attrs={"units": "kg kg-1"},
    )
    land_f = xr.DataArray(np.full((ny, nx), 0.5), dims=("y", "x"), attrs={"units": "1"})
    re_si = fpp.diagnose_liquid_effective_radius(
        p_f_da, t_3d_da, cc_da, q_liq, q_rain, land_f
    )
    re_cf = fpp.diagnose_liquid_effective_radius(
        p_f_hpa, t_3d_c, cc_pct, q_liq_g, q_rain, land_f
    )
    np.testing.assert_allclose(re_cf.values, re_si.values, rtol=1e-11, atol=1e-12)

    # 12. supersat: diagnose_blending_wind
    blend_m = xr.DataArray(
        np.full((ny, nx), 40.0), dims=("y", "x"), attrs={"units": "m"}
    )
    blend_km = xr.DataArray(
        np.full((ny, nx), 0.04), dims=("y", "x"), attrs={"units": "km"}
    )
    bw_si = fpp.diagnose_blending_wind(u_3d_da, v_3d_da, geom_f_da, blend_m)
    bw_cf = fpp.diagnose_blending_wind(u_3d_kt, v_3d_kt, geom_f_da, blend_km)
    np.testing.assert_allclose(bw_cf.values, bw_si.values, rtol=1e-11, atol=1e-12)

    # 13. cloud_optics_mcica: diagnose_ac_cloud_model
    pqi = xr.DataArray(
        np.full((nlev, ny, nx), 5e-5),
        dims=("level", "y", "x"),
        attrs={"units": "kg kg-1"},
    )
    pqi_g = xr.DataArray(
        np.full((nlev, ny, nx), 0.05),
        dims=("level", "y", "x"),
        attrs={"units": "g kg-1"},
    )
    pr = xr.DataArray(np.full((nlev, ny, nx), 287.05), dims=("level", "y", "x"))
    ac_si = fpp.diagnose_ac_cloud_model(dp_da, cc_da, pqi, q_liq, pr, p_f_da, t_3d_da)
    ac_cf = fpp.diagnose_ac_cloud_model(
        dp_hpa, cc_pct, pqi_g, q_liq_g, pr, p_f_hpa, t_3d_c
    )
    np.testing.assert_allclose(
        ac_cf["eoasi"].values, ac_si["eoasi"].values, rtol=1e-11, atol=1e-12
    )

    # 14. land_surface: diagnose_skin_conductivity
    ntiles = 9
    tskm_k = xr.DataArray(
        np.full((ny, nx, ntiles), 280.0), dims=("y", "x", "tile"), attrs={"units": "K"}
    )
    tskm_c = xr.DataArray(
        np.full((ny, nx, ntiles), 280.0 - 273.15),
        dims=("y", "x", "tile"),
        attrs={"units": "degC"},
    )
    tsrf_k = xr.DataArray(
        np.full((ny, nx), 278.0), dims=("y", "x"), attrs={"units": "K"}
    )
    tsrf_c = xr.DataArray(
        np.full((ny, nx), 278.0 - 273.15), dims=("y", "x"), attrs={"units": "degC"}
    )
    snm = xr.DataArray(np.full((ny, nx), 5.0), dims=("y", "x"))
    rsn = xr.DataArray(
        np.full((ny, nx), 200.0), dims=("y", "x"), attrs={"units": "kg m-3"}
    )
    ldsice = xr.DataArray(np.zeros((ny, nx), dtype=bool), dims=("y", "x"))
    ktvl = xr.DataArray(np.full((ny, nx), 1, dtype=np.int32), dims=("y", "x"))
    ktvh = xr.DataArray(np.full((ny, nx), 3, dtype=np.int32), dims=("y", "x"))
    sc_si = fpp.diagnose_skin_conductivity(
        tskm_k, tsrf_k, snm, rsn, ldsice, ktvl, ktvh, leskti8=False
    )
    sc_cf = fpp.diagnose_skin_conductivity(
        tskm_c, tsrf_c, snm, rsn, ldsice, ktvl, ktvh, leskti8=False
    )
    np.testing.assert_allclose(sc_cf.values, sc_si.values, rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Dask-backed DataArray laziness with CF unit conversion
# ---------------------------------------------------------------------------


def test_dask_dataarray_cf_conversion_remains_lazy() -> None:
    dask_array = pytest.importorskip("dask.array")
    import fullpos.physics as fpp
    from fullpos._xarray_compat import is_dask_xarray

    p_np = np.full((4, 4), 85000.0, dtype=np.float64)
    t_np = np.full((4, 4), 283.15, dtype=np.float64)
    ref = fpp.diagnose_satur(p_np, t_np)

    p_dask = xr.DataArray(
        dask_array.from_array(p_np / 100.0, chunks=(2, 2)),
        dims=("y", "x"),
        attrs={"units": "hPa"},
    )
    t_dask = xr.DataArray(
        dask_array.from_array(t_np - 273.15, chunks=(2, 2)),
        dims=("y", "x"),
        attrs={"units": "degC"},
    )

    out_lazy = fpp.diagnose_satur(p_dask, t_dask)
    assert is_dask_xarray(out_lazy), "CF conversion on Dask DataArray must stay lazy"
    np.testing.assert_allclose(out_lazy.compute().values, ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Optional Pint & Pint-xarray integration
# ---------------------------------------------------------------------------


def test_pint_quantity_conversion_registry_preservation_and_mismatch() -> None:
    pint = pytest.importorskip("pint")
    import fullpos.physics as fpp

    # Use a custom UnitRegistry to prove registry preservation
    ureg = pint.UnitRegistry()
    p_pa = np.array([[85000.0, 70000.0], [50000.0, 100000.0]], dtype=np.float64)
    t_k = np.array([[283.15, 270.15], [250.15, 293.15]], dtype=np.float64)
    ref = fpp.diagnose_satur(p_pa, t_k)

    p_q = ureg.Quantity(p_pa / 100.0, "hPa")
    t_q = ureg.Quantity(t_k - 273.15, "degC")
    out_q = fpp.diagnose_satur(p_q, t_q)

    assert isinstance(out_q, ureg.Quantity)
    assert out_q._REGISTRY is ureg
    np.testing.assert_allclose(
        out_q.to("kg / kg").magnitude, ref, rtol=1e-12, atol=1e-12
    )

    # Incompatible Pint dimensions raise ValueError
    with pytest.raises(ValueError, match="pressure"):
        fpp.diagnose_satur(ureg.Quantity(t_k, "K"), t_q)
    with pytest.raises(ValueError, match="temperature"):
        fpp.diagnose_satur(p_q, ureg.Quantity(np.ones_like(t_k), "m / s"))

    # Pint UDUNITS fallback for exotic CF string when pint is loaded
    scale, offset = resolve_unit_conversion("mmHg", "pressure", name="p", registry=ureg)
    assert np.isclose(scale, 133.322387415, rtol=1e-5)
    assert offset == 0.0


def test_pint_xarray_dataarray_roundtrip() -> None:
    pint = pytest.importorskip("pint")
    pytest.importorskip("pint_xarray")
    import fullpos.physics as fpp

    ureg = pint.UnitRegistry()
    p_pa = np.full((2, 3), 85000.0, dtype=np.float64)
    t_k = np.full((2, 3), 288.15, dtype=np.float64)
    ref = fpp.diagnose_satur(p_pa, t_k)

    p_da = xr.DataArray(ureg.Quantity(p_pa / 100.0, "hPa"), dims=("y", "x"))
    t_da = xr.DataArray(ureg.Quantity(t_k - 273.15, "degC"), dims=("y", "x"))
    out_da = fpp.diagnose_satur(p_da, t_da)

    assert isinstance(out_da, xr.DataArray)
    assert isinstance(out_da.data, ureg.Quantity)
    assert out_da.data._REGISTRY is ureg
    assert "units" not in out_da.attrs
    np.testing.assert_allclose(
        out_da.data.to("kg / kg").magnitude, ref, rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# 5b. Height case sensitivity, unit normalization, Pint invariants,
#     column-batch cache keys, vertical Pint propagation, and CF exponents
# ---------------------------------------------------------------------------


def test_height_case_sensitivity_megameter_vs_millimeter() -> None:
    scale_mm, off_mm = resolve_unit_conversion("mm", "height", name="z")
    scale_megam, off_megam = resolve_unit_conversion("Mm", "height", name="z")
    assert scale_mm == pytest.approx(1e-3)
    assert off_mm == 0.0
    assert scale_megam == pytest.approx(1e6)
    assert off_megam == 0.0

    # Without pint loaded, case-ambiguous uppercase SI symbols must not silently alias lowercase
    code = """
import sys
from fullpos._units import resolve_unit_conversion
assert "pint" not in sys.modules
assert resolve_unit_conversion("mm", "height", name="z") == (1e-3, 0.0)
assert resolve_unit_conversion("Mm", "height", name="z") == (1e6, 0.0)
for bad in ("MM", "KM", "CM"):
    try:
        resolve_unit_conversion(bad, "height", name="z")
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for {bad!r}")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_spaced_slash_udunits_dot_and_space_temperature_normalization() -> None:
    assert resolve_unit_conversion("g / kg", "specific_humidity", name="q") == (
        pytest.approx(1e-3),
        0.0,
    )
    assert resolve_unit_conversion("kg / kg", "specific_humidity", name="q") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("kg.kg-1", "specific_humidity", name="q") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("m / s", "wind_speed", name="u") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("m.s-1", "wind_speed", name="u") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("m·s-1", "wind_speed", name="u") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("m2 / s2", "geopotential", name="z") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("m2.s-2", "geopotential", name="z") == (
        pytest.approx(1.0),
        0.0,
    )
    assert resolve_unit_conversion("degrees c", "temperature", name="t") == (
        pytest.approx(1.0),
        pytest.approx(273.15),
    )
    assert resolve_unit_conversion("degree c", "temperature", name="t") == (
        pytest.approx(1.0),
        pytest.approx(273.15),
    )
    s_f, o_f = resolve_unit_conversion("degrees f", "temperature", name="t")
    assert 32.0 * s_f + o_f == pytest.approx(273.15)
    s_f2, o_f2 = resolve_unit_conversion("degree f", "temperature", name="t")
    assert 32.0 * s_f2 + o_f2 == pytest.approx(273.15)


def test_pint_dataarray_outputs_preserve_no_units_attr_invariant() -> None:
    pint = pytest.importorskip("pint")
    import fullpos.physics as fpp

    ureg = pint.UnitRegistry()
    ny, nx = 2, 3

    p_da = xr.DataArray(ureg.Quantity(np.full((ny, nx), 850.0), "hPa"), dims=("y", "x"))
    t_da = xr.DataArray(ureg.Quantity(np.full((ny, nx), 15.0), "degC"), dims=("y", "x"))
    q_da = xr.DataArray(
        ureg.Quantity(np.full((ny, nx), 12.0), "g / kg"), dims=("y", "x")
    )

    # moist_thermo: diagnose_cuadjtq & diagnose_lcl
    t_adj, q_adj = fpp.diagnose_cuadjtq(p_da, t_da, q_da)
    for da in (t_adj, q_adj):
        assert isinstance(da.data, ureg.Quantity)
        assert "units" not in da.attrs

    p_lcl, t_lcl = fpp.diagnose_lcl(p_da, t_da, q_da)
    for da in (p_lcl, t_lcl):
        assert isinstance(da.data, ureg.Quantity)
        assert "units" not in da.attrs

    # surface_layer: diagnose_sea_roughness
    u_da = xr.DataArray(
        ureg.Quantity(np.full((ny, nx), 10.0), "m / s"), dims=("y", "x")
    )
    u_star_da = xr.DataArray(
        ureg.Quantity(np.full((ny, nx), 0.3), "m / s"), dims=("y", "x")
    )
    sr = fpp.diagnose_sea_roughness(u_star_da)
    for da in sr:
        assert isinstance(da.data, ureg.Quantity)
        assert "units" not in da.attrs

    # aerosol: diagnose_sea_salt_emission (_run_3bin_surface_emission)
    ss = fpp.diagnose_sea_salt_emission(
        u_da,
        xr.DataArray(np.zeros((ny, nx)), dims=("y", "x")),
        xr.DataArray(np.zeros((ny, nx)), dims=("y", "x")),
        xr.DataArray(np.zeros((ny, nx)), dims=("y", "x")),
        t_da,
        xr.DataArray(np.full((ny, nx), 0.8), dims=("y", "x")),
    )
    assert isinstance(ss.data, ureg.Quantity)
    assert "units" not in ss.attrs

    # pbl: diagnose_eis (_apply_dict_attrs)
    eis = fpp.diagnose_eis(
        t_da,
        q_da,
        xr.DataArray(ureg.Quantity(np.full((ny, nx), 1013.0), "hPa"), dims=("y", "x")),
        xr.DataArray(ureg.Quantity(np.full((ny, nx), 2.0), "degC"), dims=("y", "x")),
        xr.DataArray(ureg.Quantity(np.full((ny, nx), 700.0), "hPa"), dims=("y", "x")),
        xr.DataArray(
            ureg.Quantity(np.full((ny, nx), 30000.0), "m**2 / s**2"), dims=("y", "x")
        ),
    )
    for name, da in eis.items():
        if da.dtype.kind == "f":
            assert isinstance(da.data, ureg.Quantity), f"{name} should be Pint-backed"
            assert "units" not in da.attrs, f"{name} must not re-attach attrs['units']"


def test_column_batch_cache_key_prevents_aliasing_across_unit_specs() -> None:
    from fullpos._physics._column_batch import run_multi_field_column_op

    shared_p = xr.DataArray(
        np.full((3, 2), 850.0, dtype=np.float64),
        dims=("level", "x"),
        attrs={"units": "hPa"},
    )
    with pytest.raises(ValueError, match="temperature"):
        run_multi_field_column_op(
            shared_p,
            full_items=[("p", shared_p, "float"), ("t", shared_p, "float")],
            half_items=(),
            sfc_items=(),
            kernel=lambda full, _h, _s: {"out": full["p"]},
            output_specs=[("out", "full", "float")],
            field_attrs={"out": {"units": "Pa"}},
            vertical_dim="level",
            half_level_dim=None,
            axis=0,
            chunks=None,
            n_fields=2,
            operator="test_cache_alias",
            history_op="test_cache_alias",
            resolved_constants=None,
            num_threads=1,
            keep_attrs=True,
            budget=None,
            input_units={"p": "pressure", "t": "temperature"},
        )


def test_vertical_diagnostics_pint_propagation_and_wrapping() -> None:
    pint = pytest.importorskip("pint")
    import fullpos as fp
    from fullpos._vertical.thermodynamics import ctvtot, gpept

    ureg = pint.UnitRegistry()
    nlev, ny, nx = 4, 2, 2
    ak = np.array([0.0, 5000.0, 15000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.1, 0.5, 1.0], dtype=np.float64)

    t_vals = np.linspace(230.0, 290.0, nlev).reshape(nlev, 1, 1) * np.ones((1, ny, nx))
    q_vals = np.full((nlev, ny, nx), 0.005, dtype=np.float64)
    p_vals = np.array([20000.0, 50000.0, 80000.0, 95000.0], dtype=np.float64)
    ps_vals = np.full((ny, nx), 101325.0, dtype=np.float64)
    orog_vals = np.full((ny, nx), 1000.0, dtype=np.float64)

    # 1. gpept & ctvtot wrap Pint outputs (both DataArray and raw Quantity)
    t_da_pint = xr.DataArray(
        ureg.Quantity(t_vals - 273.15, "degC"), dims=("hybrid", "y", "x")
    )
    q_da_pint = xr.DataArray(
        ureg.Quantity(q_vals * 1000.0, "g / kg"), dims=("hybrid", "y", "x")
    )
    p_1d = xr.DataArray(p_vals / 100.0, dims=("hybrid",), attrs={"units": "hPa"})

    te_da = gpept(t_da_pint, pressure=p_1d)
    assert isinstance(te_da, xr.DataArray) and isinstance(te_da.data, ureg.Quantity)
    assert "units" not in te_da.attrs

    te_q = gpept(
        ureg.Quantity(np.moveaxis(t_vals, 0, -1) - 273.15, "degC"),
        pressure=ureg.Quantity(p_vals / 100.0, "hPa"),
    )
    assert isinstance(te_q, ureg.Quantity)
    assert te_q._REGISTRY is ureg

    tv_da = ctvtot(t_da_pint, q_da_pint)
    assert isinstance(tv_da, xr.DataArray) and isinstance(tv_da.data, ureg.Quantity)
    assert "units" not in tv_da.attrs

    tv_q = ctvtot(
        ureg.Quantity(t_vals - 273.15, "degC"), ureg.Quantity(q_vals * 1000.0, "g / kg")
    )
    assert isinstance(tv_q, ureg.Quantity)

    # 2. diagnose_geopotential, diagnose_msl, diagnose_relative_humidity preserve Pint when only sp or pressure is Pint
    t_da_plain = xr.DataArray(t_vals, dims=("hybrid", "y", "x"), attrs={"units": "K"})
    q_da_plain = xr.DataArray(
        q_vals, dims=("hybrid", "y", "x"), attrs={"units": "kg kg-1"}
    )
    orog_da_plain = xr.DataArray(orog_vals, dims=("y", "x"), attrs={"units": "m2 s-2"})
    ps_da_pint = xr.DataArray(ureg.Quantity(ps_vals / 100.0, "hPa"), dims=("y", "x"))

    z_out = fp.diagnose_geopotential(
        t_da_plain,
        levels=[85000.0, 50000.0],
        surface_pressure=ps_da_pint,
        orography_geopotential=orog_da_plain,
        hybrid_coefficients=(ak, bk),
    )
    assert isinstance(z_out.data, ureg.Quantity)
    assert "units" not in z_out.attrs

    msl_out = fp.diagnose_msl(
        ps_da_pint,
        orography_geopotential=orog_da_plain,
        temperature=t_da_plain,
        hybrid_coefficients=(ak, bk),
    )
    assert isinstance(msl_out.data, ureg.Quantity)
    assert "units" not in msl_out.attrs

    rh_hyb = fp.diagnose_relative_humidity(
        t_da_plain,
        q_da_plain,
        surface_pressure=ps_da_pint,
        hybrid_coefficients=(ak, bk),
    )
    assert isinstance(rh_hyb.data, ureg.Quantity)
    assert "units" not in rh_hyb.attrs

    p_da_pint = xr.DataArray(ureg.Quantity(p_vals / 100.0, "hPa"), dims=("hybrid",))
    rh_pres = fp.diagnose_relative_humidity(t_da_plain, q_da_plain, pressure=p_da_pint)
    assert isinstance(rh_pres.data, ureg.Quantity)
    assert "units" not in rh_pres.attrs


def test_eqsam4clim_weather_height_and_column_integral_unit_conversions() -> None:
    pint = pytest.importorskip("pint")
    import fullpos as fp
    import fullpos.physics as fpp

    ureg = pint.UnitRegistry()

    # 1. diagnose_eqsam4clim_ifs: % RH vs fraction RH
    nlev, ny, nx = 2, 2, 2
    p = xr.DataArray(
        np.full((nlev, ny, nx), 85000.0),
        dims=("level", "y", "x"),
        attrs={"units": "Pa"},
    )
    t = xr.DataArray(
        np.full((nlev, ny, nx), 285.0), dims=("level", "y", "x"), attrs={"units": "K"}
    )
    rh_frac = xr.DataArray(
        np.full((nlev, ny, nx), 0.75), dims=("level", "y", "x"), attrs={"units": "1"}
    )
    rh_pct = xr.DataArray(
        np.full((nlev, ny, nx), 75.0), dims=("level", "y", "x"), attrs={"units": "%"}
    )
    rho = xr.DataArray(
        np.full((nlev, ny, nx), 1.1),
        dims=("level", "y", "x"),
        attrs={"units": "kg m-3"},
    )
    dz = xr.DataArray(
        np.full((nlev, ny, nx), 500.0), dims=("level", "y", "x"), attrs={"units": "m"}
    )
    dp = xr.DataArray(
        np.full((nlev, ny, nx), 5000.0), dims=("level", "y", "x"), attrs={"units": "Pa"}
    )
    z0 = xr.DataArray(np.full((nlev, ny, nx), 1e-9), dims=("level", "y", "x"))
    out_frac = fpp.diagnose_eqsam4clim_ifs(
        p, t, rho, dz, dp, rh_frac, z0, z0, z0, z0, z0, z0, vertical_dim="level"
    )
    out_pct = fpp.diagnose_eqsam4clim_ifs(
        p, t, rho, dz, dp, rh_pct, z0, z0, z0, z0, z0, z0, vertical_dim="level"
    )
    for k in out_frac:
        np.testing.assert_allclose(
            out_pct[k].values, out_frac[k].values, rtol=1e-12, atol=1e-12
        )

    # 2. weather.py: z_sfc in km vs m for diagnose_freezing_level and diagnose_cloud_base
    t_prof = xr.DataArray(
        np.array([260.0, 270.0, 280.0, 290.0])[:, None, None] * np.ones((1, 2, 2)),
        dims=("level", "y", "x"),
        attrs={"units": "K"},
    )
    gh_prof = xr.DataArray(
        np.array([4500.0, 3000.0, 1500.0, 500.0])[:, None, None] * np.ones((1, 2, 2)),
        dims=("level", "y", "x"),
        attrs={"units": "m"},
    )
    zs_m = xr.DataArray(np.full((2, 2), 200.0), dims=("y", "x"), attrs={"units": "m"})
    zs_km = xr.DataArray(np.full((2, 2), 0.2), dims=("y", "x"), attrs={"units": "km"})
    p_prof = xr.DataArray(
        np.array([500.0, 700.0, 850.0, 1000.0]), dims=("level",), attrs={"units": "hPa"}
    )
    fl_m = fp.diagnose_freezing_level(
        t_prof, pressure=p_prof, geopotential_height=gh_prof, z_sfc=zs_m
    )
    fl_km = fp.diagnose_freezing_level(
        t_prof, pressure=p_prof, geopotential_height=gh_prof, z_sfc=zs_km
    )
    np.testing.assert_allclose(
        fl_km["height_above_orography"].values,
        fl_m["height_above_orography"].values,
        rtol=1e-12,
    )

    cc_prof = xr.DataArray(
        np.array([0.1, 0.8, 0.6, 0.0])[:, None, None] * np.ones((1, 2, 2)),
        dims=("level", "y", "x"),
        attrs={"units": "1"},
    )
    cb_m = fp.diagnose_cloud_base(cc_prof, pressure=p_prof, height=gh_prof, z_sfc=zs_m)
    cb_km = fp.diagnose_cloud_base(
        cc_prof, pressure=p_prof, height=gh_prof, z_sfc=zs_km
    )
    np.testing.assert_allclose(
        cb_km["cloud_base_above_orography"].values,
        cb_m["cloud_base_above_orography"].values,
        rtol=1e-12,
    )

    # 3. column_integral.py: non-xarray Pint inputs for diagnose_ivt and diagnose_column_energy
    p_1d = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    q_np = np.full((4, 2, 2), 0.005, dtype=np.float64)
    u_np = np.full((4, 2, 2), 10.0, dtype=np.float64)
    v_np = np.full((4, 2, 2), -5.0, dtype=np.float64)
    t_np = np.full((4, 2, 2), 280.0, dtype=np.float64)

    ivt_ref = fp.diagnose_ivt(q_np, u_np, v_np, pressure=p_1d, axis=0)
    ivt_pint = fp.diagnose_ivt(
        ureg.Quantity(q_np * 1000.0, "g / kg"),
        ureg.Quantity(u_np * 3.6, "km / h"),
        ureg.Quantity(v_np * 3.6, "km / h"),
        pressure=ureg.Quantity(p_1d / 100.0, "hPa"),
        axis=0,
    )
    np.testing.assert_allclose(ivt_pint[2], ivt_ref[2], rtol=1e-12, atol=1e-12)

    en_ref = fp.diagnose_column_energy(
        t_np, q_np, u=u_np, v=v_np, pressure=p_1d, axis=0
    )
    en_pint = fp.diagnose_column_energy(
        ureg.Quantity(t_np - 273.15, "degC"),
        ureg.Quantity(q_np * 1000.0, "g / kg"),
        u=ureg.Quantity(u_np * 3.6, "km / h"),
        v=ureg.Quantity(v_np * 3.6, "km / h"),
        pressure=ureg.Quantity(p_1d / 100.0, "hPa"),
        axis=0,
    )
    np.testing.assert_allclose(en_pint[1], en_ref[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(en_pint[2], en_ref[2], rtol=1e-12, atol=1e-12)


def test_generic_cf_exponents_wrap_pint_output() -> None:
    pint = pytest.importorskip("pint")
    from fullpos._units import PintContext, wrap_pint_output

    ureg = pint.UnitRegistry()
    ctx = PintContext(kind="quantity", registry=ureg)
    arr = np.array([1.5, 2.5], dtype=np.float64)

    for cf_unit, expected_pint in (
        ("km-2 day-1", "km**-2 * day**-1"),
        ("m2 s-3", "m**2 * s**-3"),
        ("m-1", "m**-1"),
    ):
        wrapped = wrap_pint_output(arr, ctx, cf_unit)
        assert isinstance(wrapped, ureg.Quantity), f"failed to wrap CF unit {cf_unit!r}"
        assert wrapped.units == ureg.Unit(expected_pint)
        np.testing.assert_allclose(wrapped.magnitude, arr)


# ---------------------------------------------------------------------------
# 6. Zero eager pint import for NumPy / SI workloads
# ---------------------------------------------------------------------------


def test_no_eager_pint_import_for_numpy_and_si_dataarray() -> None:
    code = """
import sys
import numpy as np
import xarray as xr
import fullpos
import fullpos.physics as fpp

p = np.array([85000.0, 70000.0], dtype=np.float64)
t = np.array([283.15, 270.15], dtype=np.float64)
_ = fpp.diagnose_satur(p, t)

p_da = xr.DataArray(p / 100.0, dims=("x",), attrs={"units": "hPa"})
t_da = xr.DataArray(t - 273.15, dims=("x",), attrs={"units": "degC"})
_ = fpp.diagnose_satur(p_da, t_da)

assert "pint" not in sys.modules, f"pint unexpectedly imported: {sys.modules.get('pint')}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import _fullpos_rs as rs
from fullpos.vertical import (
    diagnose_cape_cin,
    diagnose_seapre,
    diagnose_srh,
    diagnose_tropopause,
    diagnose_vertical_velocity,
    diagnose_wet_bulb_potential_temperature,
)

_RG = 9.80665
_RD = 287.0596736665907
_RV = 461.5249933083879
_RCPD = 3.5 * _RD
_RCPV = 4.0 * _RV
_RCW = 4218.0
_RLVTT = 2.5008e6
_RESTT = 611.14
_RKAPPA = _RD / _RCPD
_RATM = 100000.0
_RTT = 273.16
_RGAMW = (_RCW - _RCPV) / _RV
_RBETW = _RLVTT / _RV + _RGAMW * _RTT
_RALPW = np.log(_RESTT) + _RBETW / _RTT + _RGAMW * np.log(_RTT)
_RETV = _RV / _RD - 1.0


def _strip_history(obj):
    out = obj.copy(deep=False)
    out.attrs = {k: v for k, v in obj.attrs.items() if k != "history"}
    return out


def _assert_identical_ignoring_history(left, right) -> None:
    assert ("history" in left.attrs) == ("history" in right.attrs)
    xr.testing.assert_identical(_strip_history(left), _strip_history(right))


def _ifs_like_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**3
    ak = 100000.0 * (eta - bk)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _full_pressures(ak: np.ndarray, bk: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """Compute GPHPRE full pressures for shape (...,) surface pressure -> (nlev, ...)."""
    p_half = (
        ak[(slice(None),) + (None,) * ps.ndim]
        + bk[(slice(None),) + (None,) * ps.ndim] * ps[None, ...]
    )
    p_half[-1] = ps
    return 0.5 * (p_half[:-1] + p_half[1:])


def _foew_water(t: np.ndarray) -> np.ndarray:
    return np.exp(_RALPW - _RBETW / t - _RGAMW * np.log(t))


def _foqs_water(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    esp = _foew_water(t) / p
    return esp / (1.0 + _RETV * (1.0 - esp))


def _make_icao_hybrid_dataset(nlev: int = 64, ny: int = 3, nx: int = 4):
    ak, bk = _ifs_like_ab(nlev)
    ps_vals = np.linspace(98000.0, 102000.0, ny * nx, dtype=np.float64).reshape(ny, nx)
    orog_vals = np.maximum(0.0, (101325.0 - ps_vals) * 0.8)
    pf = _full_pressures(ak, bk, ps_vals)  # (nlev, ny, nx)

    t_vals = np.empty_like(pf)
    q_vals = np.empty_like(pf)
    z_vals = np.empty_like(pf)
    trop_mask = pf >= 22632.06
    t_vals[trop_mask] = 288.15 * (pf[trop_mask] / 101325.0) ** (_RD * 0.0065 / _RG)
    z_vals[trop_mask] = (288.15 - t_vals[trop_mask]) / 0.0065
    t_vals[~trop_mask] = 216.65
    z_vals[~trop_mask] = 11000.0 + (_RD * 216.65 / _RG) * np.log(
        22632.06 / pf[~trop_mask]
    )

    q_vals[z_vals > 11000.0] = 1.5e-6
    q_vals[z_vals <= 11000.0] = (
        1.0e-5 + 0.012 * ((11000.0 - z_vals[z_vals <= 11000.0]) / 11000.0) ** 3
    )

    coords = {
        "hybrid": np.arange(1, nlev + 1),
        "lat": np.linspace(30.0, 60.0, ny),
        "lon": np.linspace(0.0, 30.0, nx),
    }
    t_da = xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"), coords=coords, name="t")
    q_da = xr.DataArray(q_vals, dims=("hybrid", "lat", "lon"), coords=coords, name="q")
    ps_da = xr.DataArray(
        ps_vals,
        dims=("lat", "lon"),
        coords={"lat": coords["lat"], "lon": coords["lon"]},
        name="sp",
    )
    orog_da = xr.DataArray(
        orog_vals,
        dims=("lat", "lon"),
        coords={"lat": coords["lat"], "lon": coords["lon"]},
        name="z",
    )
    return ak, bk, pf, t_da, q_da, ps_da, orog_da


def _make_convective_sounding(nlev: int = 50):
    ak, bk = _ifs_like_ab(nlev)
    ps_vals = np.array([[101325.0, 100500.0], [101000.0, 99500.0]], dtype=np.float64)
    pf = _full_pressures(ak, bk, ps_vals)  # (nlev, 2, 2)

    t_vals = np.empty_like(pf)
    q_vals = np.empty_like(pf)
    z_approx = 8000.0 * np.log(101325.0 / pf)
    t_vals = np.where(
        pf >= 20000.0, np.maximum(302.0 - 0.0075 * z_approx, 210.0), 210.0
    )
    q_vals = np.where(
        pf >= 85000.0,
        0.0185,
        np.where(pf >= 50000.0, 0.002 + 0.012 * (pf - 50000.0) / 35000.0, 2.0e-4),
    )

    coords = {"hybrid": np.arange(1, nlev + 1), "y": [0, 1], "x": [0, 1]}
    t_da = xr.DataArray(t_vals, dims=("hybrid", "y", "x"), coords=coords, name="t")
    q_da = xr.DataArray(q_vals, dims=("hybrid", "y", "x"), coords=coords, name="q")
    ps_da = xr.DataArray(
        ps_vals, dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]}, name="sp"
    )
    return ak, bk, pf, t_da, q_da, ps_da


# ---------------------------------------------------------------------------
# 1. SEAPRE (`pp_obs/seapre.F90`)
# ---------------------------------------------------------------------------


def test_seapre_standard_level_search_explicit_and_hybrid():
    pstpre = np.array(
        [1000.0, 10000.0, 25000.0, 50000.0, 75000.0, 100000.0], dtype=np.float64
    )
    targets = np.array(
        [500.0, 1000.0, 15000.0, 65000.0, 100000.0, 105000.0], dtype=np.float64
    )
    out = diagnose_seapre(targets, standard_pressures=pstpre)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, np.array([1, 1, 3, 5, 6, 6], dtype=np.int32))

    # Hybrid standard-atmosphere level lookup matches explicit GPHPRE presf at VP00
    ak, bk = _ifs_like_ab(30)
    pf_ref = _full_pressures(ak, bk, np.array(100000.0))
    probe = np.array([20000.0, 50000.0, 65000.0, 95000.0])
    idx_hyb = diagnose_seapre(probe, hybrid_coefficients=(ak, bk))
    idx_exp = diagnose_seapre(probe, standard_pressures=pf_ref)
    np.testing.assert_array_equal(idx_hyb, idx_exp)

    # Validation error when both or neither provided
    with pytest.raises(ValueError):
        diagnose_seapre(probe)
    with pytest.raises(ValueError):
        diagnose_seapre(probe, standard_pressures=pf_ref, hybrid_coefficients=(ak, bk))


# ---------------------------------------------------------------------------
# 2. TROPLEV + WMO (1957) + Dynamical PV Tropopause
# ---------------------------------------------------------------------------


def test_tropopause_wmo_troplev_humidity_pressure_and_pv():
    ak, bk, pf, t_da, q_da, ps_da, orog_da = _make_icao_hybrid_dataset(nlev=64)

    # WMO thermal tropopause on hybrid levels with orography
    wmo = diagnose_tropopause(
        t_da,
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
        method="wmo",
    )
    assert set(wmo.data_vars) == {
        "pressure",
        "temperature",
        "level_index",
        "geopotential",
        "height",
    }
    assert wmo.attrs["tropopause_method"] == "wmo"
    assert wmo.attrs["vertical_native_path"] == "WMO_TROPOPAUSE"
    np.testing.assert_allclose(wmo["pressure"].values, 22632.06, atol=1500.0)
    np.testing.assert_allclose(wmo["temperature"].values, 216.65, atol=2.5)
    np.testing.assert_allclose(wmo["height"].values, 11000.0, atol=700.0)
    np.testing.assert_allclose(
        wmo["geopotential"].values, wmo["height"].values * _RG, rtol=1e-12
    )
    assert wmo["level_index"].dtype == np.int32
    assert np.all((wmo["level_index"].values >= 1) & (wmo["level_index"].values <= 64))

    # Chunked execution matches unchunked bit-for-bit
    wmo_chunked = diagnose_tropopause(
        t_da,
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
        method="wmo",
        chunks={"lat": 2, "lon": 2},
    )
    _assert_identical_ignoring_history(wmo, wmo_chunked)

    # OpenIFS CY49R1 TROPLEV thermal & humidity modes
    tl = diagnose_tropopause(
        t_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        method="troplev",
    )
    assert set(tl.data_vars) == {"pressure", "temperature", "level_index"}
    assert np.all((tl["pressure"].values > 18000.0) & (tl["pressure"].values < 29000.0))

    tl_hum = diagnose_tropopause(
        t_da,
        surface_pressure=ps_da,
        specific_humidity=q_da,
        hybrid_coefficients=(ak, bk),
        method="humidity",
    )
    assert np.all(
        (tl_hum["pressure"].values > 18000.0) & (tl_hum["pressure"].values < 30000.0)
    )

    # Pressure-level DataArray (hPa coordinate conversion!)
    p_hpa = pf[:, 0, 0] / 100.0
    t_pl = xr.DataArray(
        t_da.values,
        dims=("isobaricInhPa", "lat", "lon"),
        coords={
            "isobaricInhPa": p_hpa,
            "lat": t_da.coords["lat"],
            "lon": t_da.coords["lon"],
        },
    )
    wmo_pl = diagnose_tropopause(t_pl, method="wmo")
    np.testing.assert_allclose(
        wmo_pl["pressure"].values[:, 0], wmo["pressure"].values[:, 0], atol=100.0
    )

    # Dynamical PV tropopause via PPLTP (2 PVU)
    pv_vals = np.broadcast_to(
        np.linspace(8.0e-6, 0.2e-6, 64)[:, None, None], t_da.shape
    ).copy()
    pv_da = xr.DataArray(pv_vals, dims=t_da.dims, coords=t_da.coords, name="pv")
    cor_da = xr.DataArray(
        np.full(ps_da.shape, 1.0e-4, dtype=np.float64),
        dims=ps_da.dims,
        coords=ps_da.coords,
    )
    pv_trop = diagnose_tropopause(
        t_da,
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
        method="pv",
        potential_vorticity=pv_da,
        coriolis=cor_da,
        pv_threshold=2.0e-6,
    )
    assert pv_trop.attrs["vertical_native_path"] == "PPLTP"
    assert {"pressure", "temperature", "geopotential", "height"} <= set(
        pv_trop.data_vars
    )
    assert np.all(np.isfinite(pv_trop["pressure"].values))
    assert np.all(np.isfinite(pv_trop["temperature"].values))
    assert np.all(np.isfinite(pv_trop["geopotential"].values))
    assert np.all(np.isfinite(pv_trop["height"].values))
    np.testing.assert_allclose(
        pv_trop["geopotential"].values, pv_trop["height"].values * _RG, rtol=1e-12
    )

    # float32 parity
    wmo_f32 = diagnose_tropopause(
        t_da.astype(np.float32),
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
        method="wmo",
    )
    assert wmo_f32["pressure"].dtype == np.float32
    assert wmo_f32["temperature"].dtype == np.float32
    assert wmo_f32["geopotential"].dtype == np.float32
    assert wmo_f32["height"].dtype == np.float32
    np.testing.assert_allclose(
        wmo_f32["pressure"].values, wmo["pressure"].values, atol=5.0
    )
    np.testing.assert_allclose(
        wmo_f32["temperature"].values, wmo["temperature"].values, atol=1e-2
    )
    np.testing.assert_allclose(
        wmo_f32["geopotential"].values, wmo["geopotential"].values, rtol=1e-5
    )
    np.testing.assert_allclose(
        wmo_f32["height"].values, wmo["height"].values, rtol=1e-5
    )
    np.testing.assert_array_equal(
        wmo_f32["level_index"].values, wmo["level_index"].values
    )


# ---------------------------------------------------------------------------
# 3. PPVVEL (`pp_obs/ppvvel.F90`) + Hydrostatic `omega <-> w`
# ---------------------------------------------------------------------------


def test_ppvvel_interpolation_and_omega_w_roundtrip():
    nlev = 16
    ak, bk = _ifs_like_ab(nlev)
    ps_vals = np.array([[101325.0, 94000.0], [99000.0, 88000.0]], dtype=np.float64)
    pf = _full_pressures(ak, bk, ps_vals)

    slope = -2.0e-5
    omega_vals = slope * pf
    t_vals = 215.0 + 75.0 * (pf / ps_vals[None, ...])
    q_vals = 0.012 * (pf / ps_vals[None, ...]) ** 3
    coords = {"hybrid": np.arange(1, nlev + 1), "y": [0, 1], "x": [0, 1]}
    w_da = xr.DataArray(
        omega_vals, dims=("hybrid", "y", "x"), coords=coords, name="omega"
    )
    t_da = xr.DataArray(t_vals, dims=("hybrid", "y", "x"), coords=coords, name="t")
    q_da = xr.DataArray(q_vals, dims=("hybrid", "y", "x"), coords=coords, name="q")
    ps_da = xr.DataArray(
        ps_vals, dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]}, name="sp"
    )

    levels = [25000.0, 50000.0, 80000.0, 105000.0]
    om_pl = diagnose_vertical_velocity(
        w_da,
        levels=levels,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
    )
    assert om_pl.attrs["vertical_native_path"] == "PPVVEL"
    assert om_pl.dims == ("pressure", "y", "x")
    # Exact linear-in-P interior recovery and constant below lowest full level
    np.testing.assert_allclose(
        om_pl.sel(pressure=25000.0).values, slope * 25000.0, atol=1e-12
    )
    np.testing.assert_allclose(
        om_pl.sel(pressure=50000.0).values, slope * 50000.0, atol=1e-12
    )
    np.testing.assert_allclose(
        om_pl.sel(pressure=105000.0).values, omega_vals[-1], atol=1e-12
    )

    # omega_over_p=True scaling equivalence
    oop_da = xr.DataArray(
        np.full_like(omega_vals, slope), dims=w_da.dims, coords=coords
    )
    om_oop = diagnose_vertical_velocity(
        oop_da,
        levels=levels,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        omega_over_p=True,
    )
    np.testing.assert_allclose(om_oop.values, om_pl.values, atol=1e-12)

    # Combined PPVVEL + hydrostatic omega -> w on target pressure levels
    w_pl = diagnose_vertical_velocity(
        w_da,
        levels=levels,
        temperature=t_da,
        specific_humidity=q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        output="w",
    )
    assert w_pl.attrs["units"] == "m s**-1"
    assert np.all(w_pl.values > 0.0)  # omega < 0 => upward motion w > 0

    # In-place hydrostatic omega -> w -> omega exact round-trip on hybrid levels & chunks
    w_hyb = diagnose_vertical_velocity(
        w_da,
        temperature=t_da,
        specific_humidity=q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        output="w",
        chunks={"y": 1},
    )
    om_rt = diagnose_vertical_velocity(
        w_hyb,
        temperature=t_da,
        specific_humidity=q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        input_kind="w",
        output="omega",
    )
    np.testing.assert_allclose(om_rt.values, w_da.values, atol=1e-12)

    # float32 preservation
    w_f32 = diagnose_vertical_velocity(
        w_da.astype(np.float32),
        temperature=t_da.astype(np.float32),
        specific_humidity=q_da.astype(np.float32),
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        output="w",
    )
    assert w_f32.dtype == np.float32
    np.testing.assert_allclose(w_f32.values, w_hyb.values, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. PPTHPW (`pp_obs/ppthpw.F90`, CY49R1) — Wet-Bulb Potential Temperature
# ---------------------------------------------------------------------------


def test_ppthpw_wet_bulb_potential_temperature():
    # 1. Saturated air at 1000 hPa: theta_w == T exactly
    t_sat = np.array([255.0, 273.16, 288.0, 300.0], dtype=np.float64)[:, None]
    p_1000 = np.full(4, 1000.0, dtype=np.float64)  # hPa -> 100000 Pa
    q_sat = _foqs_water(t_sat, _RATM)
    t_da = xr.DataArray(
        t_sat, dims=("isobaricInhPa", "x"), coords={"isobaricInhPa": p_1000, "x": [0]}
    )
    q_da = xr.DataArray(
        q_sat, dims=("isobaricInhPa", "x"), coords={"isobaricInhPa": p_1000, "x": [0]}
    )

    thw_sat = diagnose_wet_bulb_potential_temperature(t_da, q_da, lneige=False)
    assert thw_sat.attrs["vertical_native_path"] == "PPTHPW"
    assert thw_sat.attrs["units"] == "K"
    np.testing.assert_allclose(thw_sat.values, t_sat, atol=1e-6)

    # 2. Hybrid levels + chunking + ql/qi + theta_w < theta_e + float32
    ak, bk, pf, t_hyb, q_hyb, ps_hyb, _ = _make_icao_hybrid_dataset(nlev=24, ny=2, nx=3)
    thw = diagnose_wet_bulb_potential_temperature(
        t_hyb, q_hyb, surface_pressure=ps_hyb, hybrid_coefficients=(ak, bk)
    )
    thw_chunked = diagnose_wet_bulb_potential_temperature(
        t_hyb,
        q_hyb,
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        chunks={"lat": 1},
    )
    _assert_identical_ignoring_history(thw, thw_chunked)

    # Explicit 3-D pressure matches hybrid bit-for-bit
    p_da = xr.DataArray(pf, dims=t_hyb.dims, coords=t_hyb.coords)
    thw_p3d = diagnose_wet_bulb_potential_temperature(t_hyb, q_hyb, pressure=p_da)
    np.testing.assert_array_equal(thw.values, thw_p3d.values)

    # With non-zero cloud condensate (ql, qi)
    ql = xr.full_like(q_hyb, 5e-4)
    qi = xr.full_like(q_hyb, 2e-4)
    thw_cld = diagnose_wet_bulb_potential_temperature(
        t_hyb,
        q_hyb,
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        ql=ql,
        qi=qi,
    )
    assert np.all(np.isfinite(thw_cld.values))
    assert np.max(np.abs(thw_cld.values - thw.values)) > 1e-2

    # float32 parity
    thw_f32 = diagnose_wet_bulb_potential_temperature(
        t_hyb.astype(np.float32),
        q_hyb.astype(np.float32),
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
    )
    assert thw_f32.dtype == np.float32
    np.testing.assert_allclose(thw_f32.values, thw.values, atol=1e-3)


# ---------------------------------------------------------------------------
# 5. FPCINCAPE & FPCICA (`fullpos/fpcincape.F90`, `fullpos/fpcica.F90`, CY49R1)
# ---------------------------------------------------------------------------


def test_cape_cin_all_parcel_modes_entrainment_and_chunks():
    ak, bk, pf, t_da, q_da, ps_da = _make_convective_sounding(nlev=50)

    # Stable isothermal profile -> CAPE == 0, LFC == -1, EL == -1
    t_stab = xr.full_like(t_da, 260.0)
    q_stab = xr.full_like(q_da, 1e-4)
    res_stab = diagnose_cape_cin(
        t_stab,
        q_stab,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="surface",
        gmiscinv=-999.0,
    )
    np.testing.assert_array_equal(res_stab["cape"].values, 0.0)
    np.testing.assert_array_equal(res_stab["cin"].values, -999.0)
    assert np.all(res_stab["lcl_level"].values >= 1)
    np.testing.assert_array_equal(res_stab["lfc_level"].values, -1)
    np.testing.assert_array_equal(res_stab["el_level"].values, -1)
    assert np.all(np.isfinite(res_stab["lcl_pressure"].values))
    assert np.all(np.isnan(res_stab["lfc_pressure"].values))
    assert np.all(np.isnan(res_stab["el_pressure"].values))

    # Unstable SBCAPE, MUCAPE, MLCAPE, MUMLCAPE, CLS, MU+CLS
    res_sb = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="surface",
    )
    res_mu = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="most_unstable",
    )
    res_ml = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="mixed_layer",
    )
    res_muml = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="most_unstable_mixed_layer",
    )
    assert np.all(res_sb["cape"].values > 1500.0)
    assert np.all(res_sb["cin"].values <= 0.0)
    assert np.all(res_sb["lcl_level"].values >= 1)
    assert np.all(res_sb["lfc_level"].values >= 1)
    assert np.all(res_sb["el_level"].values >= 1)
    assert np.all(res_sb["lcl_level"].values >= res_sb["lfc_level"].values)
    assert np.all(res_sb["lfc_level"].values > res_sb["el_level"].values)
    assert np.all(res_sb["lcl_pressure"].values >= res_sb["lfc_pressure"].values)
    assert np.all(res_sb["lfc_pressure"].values > res_sb["el_pressure"].values)
    assert np.all(res_mu["cape"].values + 1e-6 >= res_sb["cape"].values)
    assert "mlcape" in res_ml and "mlcape" in res_muml
    np.testing.assert_allclose(
        res_ml["mlcape"].values, res_ml["cape"].values, atol=1e-9
    )
    assert np.all(res_muml["cape"].values + 1e-6 >= res_ml["cape"].values)

    # CLS & MU+CLS modes
    t2m = xr.full_like(ps_da, 303.0)
    rh2m = xr.full_like(ps_da, 0.75)
    res_cls = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="cls",
        t_cls=t2m,
        p_cls=ps_da,
        rh_cls=rh2m,
    )
    assert "tcvs" in res_cls
    assert np.all(res_cls["cape"].values > 1500.0)
    assert np.all(res_cls["tcvs"].values > 280.0)

    # Entrainment reduces CAPE
    res_ent = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="surface",
        entrainment=2.0e-4,
    )
    assert np.all(res_ent["cape"].values < res_sb["cape"].values * 0.85)

    # Chunking determinism & float32 parity
    res_mu_ch = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="most_unstable",
        chunks={"y": 1, "x": 1},
    )
    _assert_identical_ignoring_history(res_mu, res_mu_ch)

    res_f32 = diagnose_cape_cin(
        t_da.astype(np.float32),
        q_da.astype(np.float32),
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="most_unstable",
    )
    assert res_f32["cape"].dtype == np.float32
    np.testing.assert_allclose(res_f32["cape"].values, res_mu["cape"].values, atol=5.0)
    np.testing.assert_allclose(res_f32["cin"].values, res_mu["cin"].values, atol=5.0)
    np.testing.assert_allclose(
        res_f32["lcl_pressure"].values, res_mu["lcl_pressure"].values, rtol=1e-4
    )
    np.testing.assert_allclose(
        res_f32["lfc_pressure"].values, res_mu["lfc_pressure"].values, rtol=1e-4
    )
    np.testing.assert_allclose(
        res_f32["el_pressure"].values, res_mu["el_pressure"].values, rtol=1e-4
    )
    np.testing.assert_array_equal(
        res_f32["lcl_level"].values, res_mu["lcl_level"].values
    )
    np.testing.assert_array_equal(
        res_f32["lfc_level"].values, res_mu["lfc_level"].values
    )
    np.testing.assert_array_equal(res_f32["el_level"].values, res_mu["el_level"].values)


# ---------------------------------------------------------------------------
# 6. FPSTRMM & FPSRH (`fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90`) + Bunkers
# ---------------------------------------------------------------------------


def test_srh_analytic_spiral_fpstrmm_bunkers_and_depths():
    # Analytic CW quarter-circle spiral: exact SRH(0..3 km, storm=(0,0)) = (pi/2) * V^2
    nlev = 120
    h_top = 3000.0
    v_mag = 20.0
    z_agl = np.linspace(8000.0, 0.0, nlev, dtype=np.float64)
    orog_vals = np.array([[250.0 * _RG, 500.0 * _RG]], dtype=np.float64)
    geop_vals = orog_vals[None, :, :] + (z_agl * _RG)[:, None, None]
    theta = (0.5 * np.pi) * (z_agl / h_top)
    u_vals = np.broadcast_to(
        (v_mag * np.sin(theta))[:, None, None], geop_vals.shape
    ).copy()
    v_vals = np.broadcast_to(
        (v_mag * np.cos(theta))[:, None, None], geop_vals.shape
    ).copy()

    coords = {"level": np.arange(1, nlev + 1), "y": [0], "x": [0, 1]}
    u_da = xr.DataArray(u_vals, dims=("level", "y", "x"), coords=coords, name="u")
    v_da = xr.DataArray(v_vals, dims=("level", "y", "x"), coords=coords, name="v")
    z_da = xr.DataArray(geop_vals, dims=("level", "y", "x"), coords=coords, name="z")
    orog_da = xr.DataArray(
        orog_vals, dims=("y", "x"), coords={"y": [0], "x": [0, 1]}, name="orog"
    )

    res_zero = diagnose_srh(
        u_da,
        v_da,
        orography_geopotential=orog_da,
        geopotential=z_da,
        top_height=h_top,
        storm_u=0.0,
        storm_v=0.0,
    )
    analytic = 0.5 * np.pi * v_mag * v_mag
    np.testing.assert_allclose(res_zero["srh"].values, analytic, atol=12.0)
    np.testing.assert_array_equal(res_zero["storm_u"].values, 0.0)
    np.testing.assert_array_equal(res_zero["storm_v"].values, 0.0)

    # Bunkers right vs left mover (|c_right - c_left| == 15 m/s, right > left on CW veering)
    res_br = diagnose_srh(
        u_da,
        v_da,
        orography_geopotential=orog_da,
        geopotential=z_da,
        top_height=3000.0,
        storm_motion="bunkers_right",
    )
    res_bl = diagnose_srh(
        u_da,
        v_da,
        orography_geopotential=orog_da,
        geopotential=z_da,
        top_height=3000.0,
        storm_motion="bunkers_left",
    )
    sep = np.hypot(
        res_br["storm_u"].values - res_bl["storm_u"].values,
        res_br["storm_v"].values - res_bl["storm_v"].values,
    )
    np.testing.assert_allclose(sep, 15.0, atol=1e-9)
    assert np.all(res_br["srh"].values > res_bl["srh"].values)

    # Hybrid model-level path: default FPSTRMM + 0-1 km vs 0-3 km + chunks + float32
    ak, bk, pf, t_hyb, q_hyb, ps_hyb, orog_hyb = _make_icao_hybrid_dataset(
        nlev=40, ny=2, nx=3
    )
    z_approx = 8000.0 * np.log(ps_hyb.values[None, ...] / pf)
    th_h = 0.5 * np.pi * np.minimum(z_approx / 3000.0, 1.5)
    u_hyb = xr.DataArray(
        18.0 * np.sin(th_h), dims=t_hyb.dims, coords=t_hyb.coords, name="u"
    )
    v_hyb = xr.DataArray(
        18.0 * np.cos(th_h), dims=t_hyb.dims, coords=t_hyb.coords, name="v"
    )

    srh_fp = diagnose_srh(
        u_hyb,
        v_hyb,
        orography_geopotential=orog_hyb,
        temperature=t_hyb,
        specific_humidity=q_hyb,
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        top_height=3000.0,
    )
    assert srh_fp.attrs["vertical_native_path"] == "FPSTRMM/FPSRH"
    assert np.all(np.isfinite(srh_fp["srh"].values))
    assert np.all(np.isfinite(srh_fp["storm_u"].values))
    assert np.all(np.isfinite(srh_fp["storm_v"].values))
    assert np.all(np.hypot(srh_fp["storm_u"].values, srh_fp["storm_v"].values) > 0.0)

    srh_fp_ch = diagnose_srh(
        u_hyb,
        v_hyb,
        orography_geopotential=orog_hyb,
        temperature=t_hyb,
        specific_humidity=q_hyb,
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        top_height=3000.0,
        chunks={"lat": 1, "lon": 2},
    )
    _assert_identical_ignoring_history(srh_fp, srh_fp_ch)

    srh_1km = diagnose_srh(
        u_hyb,
        v_hyb,
        orography_geopotential=orog_hyb,
        temperature=t_hyb,
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        top_height=1000.0,
        storm_u=0.0,
        storm_v=0.0,
    )
    srh_3km = diagnose_srh(
        u_hyb,
        v_hyb,
        orography_geopotential=orog_hyb,
        temperature=t_hyb,
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        top_height=3000.0,
        storm_u=0.0,
        storm_v=0.0,
    )
    assert np.all(srh_3km["srh"].values > srh_1km["srh"].values)
    assert np.all(srh_1km["srh"].values > 0.0)
    np.testing.assert_array_equal(srh_1km["storm_u"].values, 0.0)
    np.testing.assert_array_equal(srh_1km["storm_v"].values, 0.0)
    np.testing.assert_array_equal(srh_3km["storm_u"].values, 0.0)
    np.testing.assert_array_equal(srh_3km["storm_v"].values, 0.0)

    srh_f32 = diagnose_srh(
        u_hyb.astype(np.float32),
        v_hyb.astype(np.float32),
        orography_geopotential=orog_hyb,
        temperature=t_hyb.astype(np.float32),
        specific_humidity=q_hyb.astype(np.float32),
        surface_pressure=ps_hyb,
        hybrid_coefficients=(ak, bk),
        top_height=3000.0,
    )
    assert srh_f32["srh"].dtype == np.float32
    assert srh_f32["storm_u"].dtype == np.float32
    assert srh_f32["storm_v"].dtype == np.float32
    np.testing.assert_allclose(srh_f32["srh"].values, srh_fp["srh"].values, atol=1e-2)
    np.testing.assert_allclose(
        srh_f32["storm_u"].values, srh_fp["storm_u"].values, atol=1e-4
    )
    np.testing.assert_allclose(
        srh_f32["storm_v"].values, srh_fp["storm_v"].values, atol=1e-4
    )


# ---------------------------------------------------------------------------
# 7. Direct PyO3 F-Contiguous & Zero-Copy Safety Across All 8 New Bindings
# ---------------------------------------------------------------------------


def test_direct_pyo3_vertical_diagnostics_fortran_order_safety():
    """Every vertical-diagnostics PyO3 binding must safely handle non-C-contiguous (Fortran-order) arrays."""
    ncol, nlev = 5, 16
    ak, bk = _ifs_like_ab(nlev)
    ps = np.linspace(92000.0, 101325.0, ncol, dtype=np.float64)
    orog = np.linspace(0.0, 4000.0, ncol, dtype=np.float64)
    pf = _full_pressures(ak, bk, ps).T  # (ncol, nlev)
    t_c = np.ascontiguousarray(215.0 + 80.0 * (pf / ps[:, None]))
    q_c = np.ascontiguousarray(1e-5 + 0.015 * (pf / ps[:, None]) ** 3)
    u_c = np.ascontiguousarray(20.0 * (1.0 - pf / ps[:, None]))
    v_c = np.ascontiguousarray(10.0 * (pf / ps[:, None]))
    om_c = np.ascontiguousarray(-0.3 * (pf / ps[:, None]))

    t_f = np.asfortranarray(t_c)
    q_f = np.asfortranarray(q_c)
    u_f = np.asfortranarray(u_c)
    v_f = np.asfortranarray(v_c)
    om_f = np.asfortranarray(om_c)
    pf_f = np.asfortranarray(pf)
    assert not t_f.flags["C_CONTIGUOUS"]

    # 1. seapre_level_search
    idx_c = rs.seapre_level_search(
        np.array([25000.0, 70000.0]), pf[0], None, None, None
    )
    idx_f = rs.seapre_level_search(
        np.array([25000.0, 70000.0])[::1], pf_f[0], None, None, None
    )
    np.testing.assert_array_equal(idx_c, idx_f)

    # 2. diagnose_tropopause_pressure
    tr_c = rs.diagnose_tropopause_pressure(t_c, None, ak, bk, ps, q_c, orog, None, 2)
    tr_f = rs.diagnose_tropopause_pressure(t_f, None, ak, bk, ps, q_f, orog, None, 2)
    for a, b in zip(tr_c, tr_f, strict=False):
        np.testing.assert_array_equal(a, b)

    # 3 & 4. pressure_ppvvel & column_pressure_ppvvel
    lvls = np.array([30000.0, 60000.0, 85000.0], dtype=np.float64)
    tgt_c = np.broadcast_to(lvls[None, :], (ncol, 3)).copy()
    tgt_f = np.asfortranarray(tgt_c)
    np.testing.assert_array_equal(
        rs.pressure_ppvvel(om_c, ak, bk, ps, lvls, False),
        rs.pressure_ppvvel(om_f, ak, bk, ps, lvls, False),
    )
    np.testing.assert_array_equal(
        rs.column_pressure_ppvvel(om_c, ak, bk, ps, tgt_c, False),
        rs.column_pressure_ppvvel(om_f, ak, bk, ps, tgt_f, False),
    )

    # 5. convert_vertical_velocity
    np.testing.assert_array_equal(
        rs.convert_vertical_velocity(om_c, t_c, q_c, pf, None, None, None, True),
        rs.convert_vertical_velocity(om_f, t_f, q_f, pf_f, None, None, None, True),
    )

    # 6. diagnose_wet_bulb_potential_temperature
    np.testing.assert_array_equal(
        rs.diagnose_wet_bulb_potential_temperature(
            t_c, q_c, pf, None, None, None, None, None, True, 5
        ),
        rs.diagnose_wet_bulb_potential_temperature(
            t_f, q_f, pf_f, None, None, None, None, None, True, 5
        ),
    )

    # 7. diagnose_cape_cin
    cp_c = rs.diagnose_cape_cin(t_c, q_c, None, ak, bk, ps)
    cp_f = rs.diagnose_cape_cin(t_f, q_f, None, ak, bk, ps)
    for a, b in zip(cp_c, cp_f, strict=False):
        np.testing.assert_array_equal(a, b, strict=False)

    # 8. diagnose_srh
    sr_c = rs.diagnose_srh(u_c, v_c, orog, t_c, q_c, ak, bk, ps)
    sr_f = rs.diagnose_srh(u_f, v_f, orog, t_f, q_f, ak, bk, ps)
    for a, b in zip(sr_c, sr_f, strict=False):
        np.testing.assert_array_equal(a, b)


def test_diagnose_wet_bulb_potential_temperature_transposed_3d_pressure() -> None:
    """Transposed 3-D pressure DataArrays align by dimension name and match canonical output."""
    levels = np.array([20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    lat = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    lon = np.array([10.0, 20.0], dtype=np.float64)

    p_3d = np.broadcast_to(levels[:, None, None], (4, 3, 2)).copy()
    p_3d += np.linspace(0.0, 500.0, 6, dtype=np.float64).reshape(1, 3, 2)
    t_3d = 215.0 + 75.0 * (p_3d / 100000.0)
    q_3d = 1e-4 + 0.012 * (p_3d / 100000.0) ** 2

    coords = {"level": np.arange(4), "lat": lat, "lon": lon}
    t_da = xr.DataArray(t_3d, dims=("level", "lat", "lon"), coords=coords)
    q_da = xr.DataArray(q_3d, dims=("level", "lat", "lon"), coords=coords)
    p_da = xr.DataArray(p_3d, dims=("level", "lat", "lon"), coords=coords)
    p_transposed = p_da.transpose("lat", "lon", "level")

    expected = diagnose_wet_bulb_potential_temperature(t_da, q_da, pressure=p_da)
    actual = diagnose_wet_bulb_potential_temperature(t_da, q_da, pressure=p_transposed)

    assert actual.dims == expected.dims
    np.testing.assert_allclose(actual.values, expected.values, rtol=0.0, atol=1e-12)


def test_resolve_vertical_axis_and_tropopause_with_lat_lon_z() -> None:
    """Inputs with (lat, lon, z) resolve 'z' as the vertical axis instead of axis 0."""
    from fullpos._vertical.thermodynamics import _resolve_vertical_axis_and_pressure

    p_levels = np.array(
        [
            5000.0,
            10000.0,
            15000.0,
            20000.0,
            25000.0,
            30000.0,
            40000.0,
            50000.0,
            70000.0,
            85000.0,
            100000.0,
        ],
        dtype=np.float64,
    )
    t_profile = np.array(
        [216.0, 214.0, 215.0, 218.0, 224.0, 232.0, 246.0, 258.0, 275.0, 286.0, 296.0],
        dtype=np.float64,
    )
    lat = np.array([-20.0, 0.0, 20.0], dtype=np.float64)
    lon = np.array([0.0, 45.0], dtype=np.float64)

    t_z_first = xr.DataArray(
        np.broadcast_to(t_profile[:, None, None], (len(p_levels), 3, 2)).copy(),
        dims=("z", "lat", "lon"),
        coords={"z": np.arange(len(p_levels)), "lat": lat, "lon": lon},
    )
    p_z_first = xr.DataArray(
        np.broadcast_to(p_levels[:, None, None], (len(p_levels), 3, 2)).copy(),
        dims=("z", "lat", "lon"),
        coords={"z": np.arange(len(p_levels)), "lat": lat, "lon": lon},
    )
    t_lat_lon_z = t_z_first.transpose("lat", "lon", "z")
    p_lat_lon_z = p_z_first.transpose("lat", "lon", "z")

    mode, vert_dim, p_resolved, *_ = _resolve_vertical_axis_and_pressure(
        t_lat_lon_z,
        pressure=p_z_first,
        surface_pressure=None,
        hybrid_coefficients=None,
        chunks=None,
        fn_name="diagnose_tropopause",
    )
    assert mode == "pressure_nd"
    assert vert_dim == "z"
    assert p_resolved.dims == ("lat", "lon", "z")
    np.testing.assert_allclose(
        p_resolved.values, p_lat_lon_z.values, rtol=0.0, atol=0.0
    )

    trop_expected = diagnose_tropopause(t_z_first, pressure=p_z_first, method="wmo")
    trop_actual = diagnose_tropopause(t_lat_lon_z, pressure=p_lat_lon_z, method="wmo")

    assert trop_actual["pressure"].dims == ("lat", "lon")
    np.testing.assert_allclose(
        trop_actual["pressure"].values,
        trop_expected["pressure"].values,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        trop_actual["temperature"].values,
        trop_expected["temperature"].values,
        rtol=0.0,
        atol=1e-12,
    )


def test_pressure_dataarray_reversed_and_mismatched_level_coords() -> None:
    """Reversed 1-D/3-D pressure coordinates reindex lazily; mismatched labels raise ValueError."""
    from fullpos._vertical.thermodynamics import _resolve_vertical_axis_and_pressure
    from fullpos._xarray_compat import is_dask_array

    levels = np.array([20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    lat = np.array([-15.0, 15.0], dtype=np.float64)
    lon = np.array([0.0, 30.0], dtype=np.float64)

    p_3d = np.broadcast_to(levels[:, None, None], (4, 2, 2)).copy()
    t_3d = 220.0 + 70.0 * (p_3d / 100000.0)
    q_3d = 2e-4 + 0.01 * (p_3d / 100000.0) ** 2

    coords = {"level": np.array([1, 2, 3, 4]), "lat": lat, "lon": lon}
    t_da = xr.DataArray(t_3d, dims=("level", "lat", "lon"), coords=coords)
    q_da = xr.DataArray(q_3d, dims=("level", "lat", "lon"), coords=coords)
    p_3d_da = xr.DataArray(p_3d, dims=("level", "lat", "lon"), coords=coords)
    p_1d_da = xr.DataArray(levels, dims=("level",), coords={"level": coords["level"]})

    expected = diagnose_wet_bulb_potential_temperature(t_da, q_da, pressure=p_3d_da)

    p_3d_reversed = p_3d_da.isel(level=slice(None, None, -1))
    actual_3d = diagnose_wet_bulb_potential_temperature(
        t_da, q_da, pressure=p_3d_reversed
    )
    np.testing.assert_allclose(actual_3d.values, expected.values, rtol=0.0, atol=1e-12)

    p_1d_reversed = p_1d_da.isel(level=slice(None, None, -1))
    actual_1d = diagnose_wet_bulb_potential_temperature(
        t_da, q_da, pressure=p_1d_reversed
    )
    np.testing.assert_allclose(actual_1d.values, expected.values, rtol=0.0, atol=1e-12)

    p_3d_mismatched = p_3d_da.assign_coords(level=np.array([1, 2, 3, 99]))
    with pytest.raises(ValueError, match="pressure coordinate 'level'"):
        diagnose_wet_bulb_potential_temperature(t_da, q_da, pressure=p_3d_mismatched)

    p_1d_mismatched = p_1d_da.assign_coords(level=np.array([1, 2, 3, 99]))
    with pytest.raises(ValueError, match="pressure coordinate 'level'"):
        diagnose_wet_bulb_potential_temperature(t_da, q_da, pressure=p_1d_mismatched)

    dask_array = pytest.importorskip("dask.array")
    p_lazy_reordered = xr.DataArray(
        dask_array.from_array(
            p_3d_reversed.transpose("lat", "lon", "level").values, chunks=(1, 2, 2)
        ),
        dims=("lat", "lon", "level"),
        coords=p_3d_reversed.transpose("lat", "lon", "level").coords,
    )
    mode, vert_dim, p_resolved, *_ = _resolve_vertical_axis_and_pressure(
        t_da,
        pressure=p_lazy_reordered,
        surface_pressure=None,
        hybrid_coefficients=None,
        chunks=None,
        fn_name="diagnose_wet_bulb_potential_temperature",
    )
    assert mode == "pressure_nd"
    assert vert_dim == "level"
    assert p_resolved.dims == ("level", "lat", "lon")
    assert is_dask_array(p_resolved.data)
    np.testing.assert_allclose(
        p_resolved.compute().values, p_3d_da.values, rtol=0.0, atol=0.0
    )


def test_resolve_vertical_axis_ambiguous_and_unambiguous_custom_dims() -> None:
    """Ambiguous custom dims raise ValueError; unique non-horizontal and 1-D dims resolve safely."""
    from fullpos._vertical.thermodynamics import _resolve_vertical_axis_and_pressure

    p_vals = np.linspace(20000.0, 100000.0, 4, dtype=np.float64)

    ambiguous_ref = xr.DataArray(
        np.full((2, 3, 4), 260.0, dtype=np.float64), dims=("foo", "bar", "baz")
    )
    ambiguous_p = xr.DataArray(
        np.broadcast_to(p_vals[None, None, :], (2, 3, 4)).copy(),
        dims=("foo", "bar", "baz"),
    )
    with pytest.raises(ValueError, match="cannot infer vertical dimension"):
        _resolve_vertical_axis_and_pressure(
            ambiguous_ref,
            pressure=ambiguous_p,
            surface_pressure=None,
            hybrid_coefficients=None,
            chunks=None,
            fn_name="diagnose_tropopause",
        )
    with pytest.raises(ValueError, match="cannot infer vertical dimension"):
        _resolve_vertical_axis_and_pressure(
            ambiguous_ref,
            pressure=p_vals,
            surface_pressure=None,
            hybrid_coefficients=None,
            chunks=None,
            fn_name="diagnose_tropopause",
        )

    multi_vert_ref = xr.DataArray(
        np.full((2, 3, 4), 260.0, dtype=np.float64), dims=("z", "depth", "lat")
    )
    multi_vert_p = xr.DataArray(
        np.broadcast_to(p_vals[None, None, :], (2, 3, 4)).copy(),
        dims=("z", "depth", "lat"),
    )
    with pytest.raises(ValueError, match="ambiguous vertical dimension"):
        _resolve_vertical_axis_and_pressure(
            multi_vert_ref,
            pressure=multi_vert_p,
            surface_pressure=None,
            hybrid_coefficients=None,
            chunks=None,
            fn_name="diagnose_tropopause",
        )

    unique_custom_ref = xr.DataArray(
        np.full((2, 3, 4), 260.0, dtype=np.float64), dims=("lat", "lon", "custom_v")
    )
    unique_custom_p = xr.DataArray(
        np.broadcast_to(p_vals[None, None, :], (2, 3, 4)).copy(),
        dims=("lat", "lon", "custom_v"),
    )
    mode, vert_dim, *_ = _resolve_vertical_axis_and_pressure(
        unique_custom_ref,
        pressure=unique_custom_p,
        surface_pressure=None,
        hybrid_coefficients=None,
        chunks=None,
        fn_name="diagnose_tropopause",
    )
    assert mode == "pressure_nd"
    assert vert_dim == "custom_v"

    sole_1d_ref = xr.DataArray(
        np.full((4,), 260.0, dtype=np.float64), dims=("custom_only",)
    )
    sole_1d_p = xr.DataArray(p_vals, dims=("custom_only",))
    mode_1d, vert_dim_1d, *_ = _resolve_vertical_axis_and_pressure(
        sole_1d_ref,
        pressure=sole_1d_p,
        surface_pressure=None,
        hybrid_coefficients=None,
        chunks=None,
        fn_name="diagnose_tropopause",
    )
    assert mode_1d == "pressure_nd"
    assert vert_dim_1d == "custom_only"

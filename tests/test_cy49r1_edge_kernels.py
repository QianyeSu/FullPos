"""Tests for OpenIFS CY49R1 diagnostic edge kernels (FPSATURCAP, PP2DINT, GPEPT, GPIET, CTVTOT, FPMODPREC, MUCAPE)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    cap_saturation_humidity,
    ctvtot,
    diagnose_cape_cin,
    gpept,
    gpiet,
    modify_precipitation_field,
    pressure_pp2dint,
)


def _synthetic_hybrid_grid(nlev: int = 12):
    # Smooth hybrid coordinate from 100 Pa (top) to surface (bk=1)
    half_idx = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = half_idx**2
    ak = (1.0 - bk) * (100.0 + 25_000.0 * half_idx * (1.0 - half_idx))
    ak[0] = 100.0
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _full_pressures(ak: np.ndarray, bk: np.ndarray, ps: np.ndarray) -> np.ndarray:
    ph = ak[None, :] + bk[None, :] * ps[:, None]
    return 0.5 * (ph[:, :-1] + ph[:, 1:])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cap_saturation_humidity_pressure_and_hybrid(dtype):
    ak, bk = _synthetic_hybrid_grid(10)
    ncol = 8
    ps = np.linspace(98_000.0, 102_000.0, ncol, dtype=np.float64)
    p_full = _full_pressures(ak, bk, ps)
    t = np.linspace(215.0, 295.0, 10, dtype=dtype)[None, :] * np.ones(
        (ncol, 1), dtype=dtype
    )
    # Supersaturated at upper/mid levels, subsaturated near surface
    q = np.full((ncol, 10), 0.05, dtype=dtype)
    q[:, -1] = dtype(1.0e-4)

    q_cap_p = cap_saturation_humidity(t, q, pressure=p_full)
    q_cap_h = cap_saturation_humidity(
        t, q, hybrid_coefficients=(ak, bk), surface_pressure=ps
    )

    assert q_cap_p.dtype == dtype
    assert q_cap_h.dtype == dtype
    assert q_cap_p.shape == (ncol, 10)
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5
    np.testing.assert_allclose(q_cap_p, q_cap_h, rtol=tol, atol=tol)
    assert np.all(q_cap_p <= q + 1.0e-12)
    # Subsaturated surface point stays untouched
    np.testing.assert_allclose(q_cap_p[:, -1], q[:, -1], rtol=tol, atol=tol)
    # Cold upper level must be strongly capped below 0.05
    assert float(np.max(q_cap_p[:, 0])) < 1.0e-3

    # 1D pressure broadcast + xarray.DataArray path
    t_da = xr.DataArray(
        t, dims=("values", "isobaricInPa"), coords={"isobaricInPa": p_full[0]}
    )
    q_da = xr.DataArray(
        q, dims=("values", "isobaricInPa"), coords={"isobaricInPa": p_full[0]}
    )
    q_da_out = cap_saturation_humidity(t_da, q_da)
    assert isinstance(q_da_out, xr.DataArray)
    assert q_da_out.dtype == dtype
    np.testing.assert_allclose(q_da_out.values[0], q_cap_p[0], rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_pressure_pp2dint_linear_and_log_pressure(dtype):
    ak, bk = _synthetic_hybrid_grid(12)
    ncol = 6
    ps = np.linspace(95_000.0, 101_500.0, ncol, dtype=np.float64)
    p_full = _full_pressures(ak, bk, ps)

    # Exact linear-in-P field
    field_lin = (200.0 + 0.001 * p_full).astype(dtype)
    levels = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)
    out_lin = pressure_pp2dint(
        field_lin,
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        log_pressure=False,
    )
    assert out_lin.dtype == dtype
    assert out_lin.shape == (ncol, 3)
    expected_lin = np.broadcast_to(
        (200.0 + 0.001 * levels[None, :]).astype(dtype), (ncol, levels.size)
    )
    tol = 1.0e-11 if dtype == np.float64 else 1.0e-4
    np.testing.assert_allclose(out_lin, expected_lin, rtol=tol, atol=tol)

    # Exact linear-in-ln(P) field with per-column target pressures
    field_log = (10.0 + 5.0 * np.log(p_full)).astype(dtype)
    col_targets = np.stack(
        [p_full[:, 3], 0.5 * (p_full[:, 5] + p_full[:, 6]), p_full[:, 9]], axis=-1
    )
    out_log = pressure_pp2dint(
        field_log,
        target_pressures=col_targets,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        log_pressure=True,
    )
    assert out_log.dtype == dtype
    expected_log = (10.0 + 5.0 * np.log(col_targets)).astype(dtype)
    np.testing.assert_allclose(out_log, expected_log, rtol=tol, atol=tol)

    # xarray.DataArray path on hybrid dimension
    pv = np.concatenate([ak, bk])
    da = xr.DataArray(
        field_lin.T,
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 13)},
        attrs={"GRIB_pv": pv},
    )
    sp_da = xr.DataArray(ps, dims=("values",))
    out_da = pressure_pp2dint(
        da, levels=levels, surface_pressure=sp_da, log_pressure=False
    )
    assert isinstance(out_da, xr.DataArray)
    assert out_da.dims == ("isobaricInPa", "values")
    assert out_da.dtype == dtype
    np.testing.assert_allclose(out_da.values.T, expected_lin, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gpept_gpiet_and_ctvtot_parity_and_roundtrip(dtype):
    ak, bk = _synthetic_hybrid_grid(10)
    ncol = 6
    ps = np.linspace(97_000.0, 102_000.0, ncol, dtype=np.float64)
    p_full = _full_pressures(ak, bk, ps)
    t = np.linspace(220.0, 298.0, 10, dtype=dtype)[None, :] * np.ones(
        (ncol, 1), dtype=dtype
    )
    q = np.linspace(1.0e-5, 0.014, 10, dtype=dtype)[None, :] * np.ones(
        (ncol, 1), dtype=dtype
    )

    tol = 1.0e-11 if dtype == np.float64 else 1.0e-4

    # GPEPT: pressure vs hybrid
    ept_p = gpept(t, pressure=p_full, lneige=True)
    ept_h = gpept(t, hybrid_coefficients=(ak, bk), surface_pressure=ps, lneige=True)
    assert ept_p.dtype == dtype and ept_h.dtype == dtype
    np.testing.assert_allclose(ept_p, ept_h, rtol=tol, atol=tol)
    # Equivalent potential temperature exceeds dry potential temperature / temperature at warm moist levels
    assert np.all(ept_p[:, -1] > t[:, -1])

    # GPIET: pressure vs hybrid
    iet_p = gpiet(t, q, pressure=p_full, lneige=True)
    iet_h = gpiet(t, q, hybrid_coefficients=(ak, bk), surface_pressure=ps, lneige=True)
    assert iet_p.dtype == dtype and iet_h.dtype == dtype
    np.testing.assert_allclose(iet_p, iet_h, rtol=tol, atol=tol)
    assert np.all(iet_p >= t)

    # CTVTOT: exact forward/inverse round-trip + q=0 identity + 3D shape preservation
    t3 = np.stack([t, t + dtype(1.5)], axis=0)
    q3 = np.stack([q, np.zeros_like(q)], axis=0)
    tv = ctvtot(t3, q3, to_virtual=True)
    t_back = ctvtot(tv, q3, to_virtual=False)
    assert tv.dtype == dtype and t_back.dtype == dtype
    assert tv.shape == t3.shape
    rtol = 1.0e-13 if dtype == np.float64 else 1.0e-6
    np.testing.assert_allclose(t_back, t3, rtol=rtol, atol=rtol)
    # Zero humidity -> bit-exact identity
    np.testing.assert_array_equal(tv[1], t3[1])

    # xarray.DataArray paths for gpept, gpiet, and ctvtot
    pv = np.concatenate([ak, bk])
    t_da = xr.DataArray(
        t.T,
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 11)},
        attrs={"GRIB_pv": pv},
    )
    q_da = xr.DataArray(
        q.T,
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 11)},
        attrs={"GRIB_pv": pv},
    )
    ps_da = xr.DataArray(ps, dims=("values",))
    theta_da = xr.DataArray(
        (t.astype(np.float64) * (100_000.0 / p_full) ** (2.0 / 7.0)).astype(dtype).T,
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 11)},
    )
    cp_da = xr.DataArray(
        np.full(t.T.shape, 1004.7088578330675, dtype=dtype),
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 11)},
    )
    ept_da = gpept(t_da, theta=theta_da, surface_pressure=ps_da, lneige=True)
    iet_da = gpiet(t_da, q_da, surface_pressure=ps_da, lneige=True)
    iet_cp_da = gpiet(t_da, q_da, cp=cp_da, surface_pressure=ps_da, lneige=True)
    tv_da = ctvtot(t_da, q_da, to_virtual=True)
    assert isinstance(ept_da, xr.DataArray) and ept_da.dtype == dtype
    assert isinstance(iet_da, xr.DataArray) and iet_da.dtype == dtype
    assert isinstance(iet_cp_da, xr.DataArray) and iet_cp_da.dtype == dtype
    assert isinstance(tv_da, xr.DataArray) and tv_da.dtype == dtype
    np.testing.assert_allclose(ept_da.values.T, ept_h, rtol=tol, atol=tol)
    np.testing.assert_allclose(iet_da.values.T, iet_h, rtol=tol, atol=tol)
    np.testing.assert_allclose(tv_da.values.T, tv[0], rtol=rtol, atol=rtol)
    assert np.all(iet_cp_da.values >= t_da.values)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_modify_precipitation_field_fpmodprec_regular_and_reduced(dtype):
    # 4x4 regular grid with isolated wet cell at (1, 2) = 4.0 and zero elsewhere
    precip = np.zeros((4, 4), dtype=dtype)
    precip[1, 2] = dtype(4.0)
    out = modify_precipitation_field(precip)
    assert out.dtype == dtype
    assert out.shape == (4, 4)
    # Wet cell unchanged
    assert out[1, 2] == dtype(4.0)
    # 4-connected dry neighbors become -max(N, S, W, E) = -4.0
    for r, c in [(0, 2), (2, 2), (1, 1), (1, 3)]:
        assert out[r, c] == dtype(-4.0)
    # Non-adjacent dry cells stay 0.0
    assert out[3, 0] == dtype(0.0)

    # Batched 3D + xarray DataArray
    da = xr.DataArray(
        np.stack([precip, precip * dtype(2.0)], axis=0),
        dims=("time", "latitude", "longitude"),
    )
    da_out = modify_precipitation_field(da)
    assert isinstance(da_out, xr.DataArray)
    assert da_out.dtype == dtype
    assert da_out.values[1, 0, 2] == dtype(-8.0)

    # Reduced octahedral O4 grid
    o4 = fullpos.grids.parse_grid("O4")
    p_red = np.zeros(o4.size, dtype=dtype)
    p_red[0] = dtype(3.0)
    out_red = modify_precipitation_field(p_red, source_grid="O4")
    assert out_red.dtype == dtype
    assert out_red[0] == dtype(3.0)
    assert out_red[1] == dtype(-3.0)
    assert out_red[o4.pl[0] - 1] == dtype(-3.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cape_cin_accelerated_path_smoke(dtype):
    ak, bk = _synthetic_hybrid_grid(20)
    ncol = 4
    ps = np.full(ncol, 101_325.0, dtype=np.float64)
    p_full = _full_pressures(ak, bk, ps)
    # Convectively unstable profile: warm moist boundary layer, cool aloft
    t = (210.0 + 95.0 * (p_full / 101_325.0) ** 0.35).astype(dtype)
    q = (0.018 * (p_full / 101_325.0) ** 3.0).astype(dtype)
    pv = np.concatenate([ak, bk])
    t_da = xr.DataArray(
        t.T,
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 21)},
        attrs={"GRIB_pv": pv},
    )
    q_da = xr.DataArray(
        q.T,
        dims=("hybrid", "values"),
        coords={"hybrid": np.arange(1, 21)},
        attrs={"GRIB_pv": pv},
    )
    ps_da = xr.DataArray(ps, dims=("values",))

    for parcel in ("sb", "mu"):
        ds = diagnose_cape_cin(t_da, q_da, surface_pressure=ps_da, parcel=parcel)
        assert "cape" in ds and "cin" in ds
        assert np.all(np.isfinite(ds["cape"].values))
        assert np.all(ds["cape"].values >= 0.0)

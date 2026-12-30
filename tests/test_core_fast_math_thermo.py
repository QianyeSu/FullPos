"""Regression tests for core fast_math domain clamping and thermo NaN propagation."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import _fullpos_rs as rs
from fullpos.vertical import diagnose_cape_cin, diagnose_relative_humidity

_RTT = 273.16
_ES_TRIPLE = 611.21
_RD = 287.0596736665907
_RV = 461.5249933083879
_RETV = _RV / _RD - 1.0


def _openifs_es(t: np.ndarray, *, water_only: bool) -> np.ndarray:
    t_safe = np.where(np.isnan(t), np.nan, np.maximum(t, 32.19 + 1.0))
    ew = _ES_TRIPLE * np.exp(17.502 * (t_safe - _RTT) / (t_safe - 32.19))
    if water_only:
        return ew
    ei = _ES_TRIPLE * np.exp(22.587 * (t_safe - _RTT) / (t_safe + 0.7))
    x = np.clip((t_safe - (_RTT - 23.0)) / 23.0, 0.0, 1.0)
    alpha = np.where(np.isnan(t_safe), np.nan, np.minimum(x * x, 1.0))
    return alpha * ew + (1.0 - alpha) * ei


def _openifs_rh(
    t: np.ndarray,
    q: np.ndarray,
    p: np.ndarray,
    *,
    water_only: bool,
    clip: bool = True,
) -> np.ndarray:
    es = _openifs_es(t, water_only=water_only)
    rh = (p * q * (_RETV + 1.0)) / ((1.0 + _RETV * q) * es)
    if clip:
        rh = np.clip(rh, 0.0, 1.0)
    return rh


def _ifs_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**3
    ak = 100_000.0 * (eta - bk)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


@pytest.mark.parametrize("water_only", [False, True])
@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagnose_relative_humidity_nan_propagation_and_parity(
    water_only: bool, clip: bool, dtype: type[np.floating]
) -> None:
    t = np.array([[np.nan, 288.15, 260.0, 240.0]], dtype=dtype)
    q = np.array([[0.005, 0.005, 0.001, 0.0002]], dtype=dtype)
    p = np.array([100_000.0, 100_000.0, 70_000.0, 40_000.0], dtype=np.float64)

    rh = rs.diagnose_relative_humidity(
        t, q, pressure=p, water_only=water_only, clip=clip
    )
    assert np.isnan(rh[0, 0]), f"Expected NaN for T=NaN, got {rh[0, 0]}"

    # q=NaN and p=NaN must also propagate NaN strictly
    q_nan = np.array([[0.005, np.nan, 0.001, 0.0002]], dtype=dtype)
    rh_qnan = rs.diagnose_relative_humidity(
        np.array([[288.15, 288.15, 260.0, 240.0]], dtype=dtype),
        q_nan,
        pressure=p,
        water_only=water_only,
        clip=clip,
    )
    assert np.isnan(rh_qnan[0, 1])

    p_nan = np.array([100_000.0, 100_000.0, np.nan, 40_000.0], dtype=np.float64)
    with pytest.raises(ValueError, match="pressure must be positive and finite"):
        rs.diagnose_relative_humidity(
            np.array([[288.15, 288.15, 260.0, 240.0]], dtype=dtype),
            q,
            pressure=p_nan,
            water_only=water_only,
            clip=clip,
        )

    expected = _openifs_rh(
        t.astype(np.float64),
        q.astype(np.float64),
        p[None, :],
        water_only=water_only,
        clip=clip,
    )
    if dtype is np.float64:
        np.testing.assert_allclose(rh, expected, rtol=1e-11, atol=1e-12, equal_nan=True)
    else:
        np.testing.assert_allclose(
            rh, expected.astype(np.float32), rtol=1e-6, atol=1e-6, equal_nan=True
        )


def test_diagnose_relative_humidity_high_level_xarray_nan() -> None:
    p = np.array([100_000.0, 85_000.0, 50_000.0], dtype=np.float64)
    t_da = xr.DataArray(
        np.array([[np.nan, 288.15], [275.0, 260.0], [245.0, np.nan]], dtype=np.float64),
        dims=("pressure", "col"),
        coords={"pressure": p, "col": [0, 1]},
    )
    q_da = xr.DataArray(
        np.array([[0.005, 0.008], [0.003, 0.002], [0.0004, 0.0004]], dtype=np.float64),
        dims=("pressure", "col"),
        coords={"pressure": p, "col": [0, 1]},
    )
    rh_da = diagnose_relative_humidity(t_da, q_da, pressure=t_da["pressure"])
    assert np.isnan(rh_da.values[0, 0])
    assert np.isnan(rh_da.values[2, 1])

    expected = _openifs_rh(
        t_da.values, q_da.values, p[:, None], water_only=False, clip=True
    )
    np.testing.assert_allclose(
        rh_da.values, expected, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_fpcincape_cold_and_nan_lanes_no_bit_overflow() -> None:
    # Build a 24-level profile so FPCINCAPE (KCAPETYPE=2, LDMUL=True, pentra=0)
    # executes the 4-lane lockstep SIMD ascent (`fpcincape_col_4`) across launch levels.
    nlev = 24
    ak, bk = _ifs_ab(nlev)
    ps = np.array([101_325.0, 101_325.0, 101_325.0], dtype=np.float64)

    p_half = ak[:, None] + bk[:, None] * ps[None, :]
    p_half[-1] = ps
    pf = (0.5 * (p_half[:-1] + p_half[1:])).T  # (ncol, nlev)
    z_approx = 8000.0 * np.log(101_325.0 / pf)

    # Column 0: standard unstable convective sounding
    t_conv = np.where(
        pf[0] >= 20_000.0, np.maximum(302.0 - 0.0075 * z_approx[0], 210.0), 210.0
    )
    q_conv = np.where(
        pf[0] >= 85_000.0,
        0.0185,
        np.where(
            pf[0] >= 50_000.0, 0.002 + 0.012 * (pf[0] - 50_000.0) / 35_000.0, 2.0e-4
        ),
    )

    # Column 1: extreme sub-10 K cold temperatures (triggers fast_exp_f64x4(|arg| > 700) path)
    t_cold = np.full(nlev, 5.0, dtype=np.float64)
    q_cold = np.full(nlev, 1.0e-5, dtype=np.float64)

    # Column 2: NaN temperatures in launch/ascent levels
    t_nan = t_conv.copy()
    t_nan[12] = np.nan
    t_nan[-2] = np.nan
    q_nan = q_conv.copy()

    t_2d = np.vstack([t_conv, t_cold, t_nan])
    q_2d = np.vstack([q_conv, q_cold, q_nan])

    bounds = {"t_min": 1.0}
    res_base = rs.diagnose_cape_cin(
        t_conv[None, :],
        q_conv[None, :],
        None,
        ak,
        bk,
        ps[:1],
        cape_type=2,
        ldmul=True,
        pentra=0.0,
        bounds=bounds,
    )
    res_all = rs.diagnose_cape_cin(
        t_2d,
        q_2d,
        None,
        ak,
        bk,
        ps,
        cape_type=2,
        ldmul=True,
        pentra=0.0,
        bounds=bounds,
    )

    # Float outputs in tuple: cape(0), cin(1), lcl_p(2), lfc_p(3), el_p(4), tcvs(8), mlcape(9)
    for idx in (0, 1, 2, 3, 4, 8, 9):
        arr = np.asarray(res_all[idx], dtype=np.float64)
        finite_vals = arr[np.isfinite(arr)]
        assert np.all(np.abs(finite_vals) < 1.0e10), (
            f"Astronomical garbage detected in output[{idx}]: {arr}"
        )

    cape = res_all[0]
    cin = res_all[1]
    # Healthy column 0 must match standalone baseline exactly
    np.testing.assert_allclose(cape[0], res_base[0][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cin[0], res_base[1][0], rtol=1e-12, atol=1e-12)
    # Cold T < 10 K column 1 must remain finite with zero CAPE and non-positive CIN
    assert np.isfinite(cape[1]) and cape[1] == 0.0
    assert np.isfinite(cin[1]) and cin[1] <= 0.0

    # Also verify xarray high-level diagnose_cape_cin with cold T < 10 K
    coords = {"hybrid": np.arange(1, nlev + 1), "col": [0, 1, 2]}
    t_da = xr.DataArray(t_2d.T, dims=("hybrid", "col"), coords=coords)
    q_da = xr.DataArray(q_2d.T, dims=("hybrid", "col"), coords=coords)
    ps_da = xr.DataArray(ps, dims=("col",), coords={"col": [0, 1, 2]})
    xr_res = diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        parcel="most_unstable",
        bounds=bounds,
    )
    assert np.isfinite(xr_res["cape"].values[0]) and xr_res["cape"].values[0] > 1000.0
    assert xr_res["cape"].values[1] == 0.0
    for var in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure"):
        vals = xr_res[var].values
        finite_vals = vals[np.isfinite(vals)]
        assert np.all(np.abs(finite_vals) < 1.0e10)

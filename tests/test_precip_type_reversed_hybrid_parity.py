"""Precipitation-type hybrid-coordinate ordering and streaming parity.

Reversed (bottom-up) ``(ak, bk)`` must be rejected identically by the monolithic and
streaming paths; valid top-down inputs must agree across ``auto_stream`` modes.
"""

from __future__ import annotations

import numpy as np
import pytest

from fullpos._vertical.weather import diagnose_precipitation_type

NLEV = 6
NY, NX = 4, 5
MODES = (False, True, None)
DTYPES = (np.float32, np.float64)
TOL = {
    np.float64: {"rtol": 1e-11, "atol": 1e-12},
    np.float32: {"rtol": 1e-5, "atol": 1e-6},
}


def _coefficients(dtype):
    bk = np.linspace(0.0, 1.0, NLEV + 1)
    ak = 2000.0 * (1.0 - bk)
    ak[0] = 0.0
    return ak.astype(dtype), bk.astype(dtype)


def _fields(dtype):
    rng = np.random.default_rng(7)
    t = 268.0 + 6.0 * rng.standard_normal((NLEV, NY, NX))
    t[0] = 280.0
    q = 1e-3 * (1.0 + rng.random((NLEV, NY, NX)))
    ps = 100000.0 + 500.0 * rng.standard_normal((NY, NX))
    precip = np.ones((NY, NX))
    t_sfc = 271.0 + 3.0 * rng.standard_normal((NY, NX))
    return tuple(
        np.ascontiguousarray(a, dtype=dtype) for a in (t, q, ps, precip, t_sfc)
    )


def _call(kind, dtype, ak, bk, auto_stream):
    t, _q, ps, precip, t_sfc = _fields(dtype)
    kw = dict(ak=ak, bk=bk, auto_stream=auto_stream)
    if kind == "numpy":
        return diagnose_precipitation_type(
            t, surface_pressure=ps, precip=precip, t_sfc=t_sfc, axis=0, **kw
        )
    xr = pytest.importorskip("xarray")
    t_da = xr.DataArray(t, dims=("level", "y", "x"))
    return diagnose_precipitation_type(
        t_da,
        surface_pressure=xr.DataArray(ps, dims=("y", "x")),
        precip=xr.DataArray(precip, dims=("y", "x")),
        t_sfc=xr.DataArray(t_sfc, dims=("y", "x")),
        dim="level",
        **kw,
    )


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("auto_stream", MODES)
def test_reversed_hybrid_raises(kind, dtype, auto_stream):
    ak, bk = _coefficients(dtype)
    with pytest.raises(ValueError, match="strictly ascending"):
        _call(kind, dtype, ak[::-1].copy(), bk[::-1].copy(), auto_stream)


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_reversed_bk_only_raises_in_all_modes(kind, dtype):
    ak, bk = _coefficients(dtype)
    ak = np.zeros_like(ak)
    for mode in MODES:
        with pytest.raises(ValueError, match="strictly ascending"):
            _call(kind, dtype, ak, bk[::-1].copy(), mode)


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_valid_hybrid_parity(kind, dtype):
    ak, bk = _coefficients(dtype)
    ref = np.asarray(_call(kind, dtype, ak, bk, False))
    for mode in (True, None):
        got = np.asarray(_call(kind, dtype, ak, bk, mode))
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, equal_nan=True, **TOL[dtype])
        np.testing.assert_array_equal(got, ref)

"""Precipitation-type hybrid-coordinate ordering and dual-path streaming parity.

Both monolithic (``auto_stream=False``/``None``) and streaming (``auto_stream=True``)
paths natively support reversed (bottom-up) ``(ak, bk)`` and match ascending monolithic
output identically, while all paths reject non-monotonic profiles.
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


def _fields(dtype, reverse_levels: bool = False):
    rng = np.random.default_rng(7)
    t = 268.0 + 6.0 * rng.standard_normal((NLEV, NY, NX))
    t[0] = 280.0
    q = 1e-3 * (1.0 + rng.random((NLEV, NY, NX)))
    if reverse_levels:
        t = t[::-1].copy()
        q = q[::-1].copy()
    ps = 100000.0 + 500.0 * rng.standard_normal((NY, NX))
    precip = np.ones((NY, NX))
    t_sfc = 271.0 + 3.0 * rng.standard_normal((NY, NX))
    return tuple(
        np.ascontiguousarray(a, dtype=dtype) for a in (t, q, ps, precip, t_sfc)
    )


def _call(
    kind, dtype, ak, bk, auto_stream, *, reverse_levels: bool = False, chunks=None
):
    t, _q, ps, precip, t_sfc = _fields(dtype, reverse_levels=reverse_levels)
    kw = dict(ak=ak, bk=bk, auto_stream=auto_stream)
    if chunks is not None:
        kw["chunks"] = chunks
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
def test_reversed_hybrid_matches_ascending_across_all_modes(kind, dtype, auto_stream):
    ak, bk = _coefficients(dtype)
    ref = np.asarray(_call(kind, dtype, ak, bk, False))
    chunk_arg = (
        (2 if kind == "numpy" else {"level": 2}) if auto_stream is True else None
    )
    got = np.asarray(
        _call(
            kind,
            dtype,
            ak[::-1].copy(),
            bk[::-1].copy(),
            auto_stream,
            reverse_levels=True,
            chunks=chunk_arg,
        )
    )
    assert got.shape == ref.shape
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("auto_stream", MODES)
def test_reversed_bk_only_matches_ascending_and_rejects_non_monotonic(
    kind, dtype, auto_stream
):
    ak, bk = _coefficients(dtype)
    ak = np.zeros_like(ak)
    ref = np.asarray(_call(kind, dtype, ak, bk, False))
    chunk_arg = (
        (2 if kind == "numpy" else {"level": 2}) if auto_stream is True else None
    )
    got = np.asarray(
        _call(
            kind,
            dtype,
            ak,
            bk[::-1].copy(),
            auto_stream,
            reverse_levels=True,
            chunks=chunk_arg,
        )
    )
    np.testing.assert_array_equal(got, ref)

    bk_nonmono = bk.copy()
    bk_nonmono[2], bk_nonmono[3] = bk_nonmono[3], bk_nonmono[2]
    with pytest.raises(ValueError, match="monotonic"):
        _call(kind, dtype, ak, bk_nonmono, auto_stream, chunks=chunk_arg)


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
